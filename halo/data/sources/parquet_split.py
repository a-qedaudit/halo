"""A bounded local Parquet split with a batch reader and ordinary Dataset access."""

import mmap
import shutil
import tempfile
from dataclasses import dataclass
from functools import cached_property

import pyarrow as pa
import pyarrow.parquet as pq
import xxhash
from datasets import BuilderConfig, Dataset, DatasetInfo, Features, Split, Value
from datasets.fingerprint import get_temporary_cache_files_directory
from datasets.table import table_cast

from halo.data.pipeline.arrow_batches import dataset_from_tables
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
from halo.hardware import available_process_ram_bytes


@dataclass(frozen=True)
class ParquetSnapshot:
    data: pa.Buffer
    schema: pa.Schema
    rows: int

    def __deepcopy__(self, memo):
        # Dataset.with_format and other transforms deepcopy their input.
        return self


def _snapshot_parquet(file: pa.NativeFile, memory_budget: int) -> pa.Buffer:
    """Capture input bytes, spilling a large compressed file to an anonymous scratch mapping."""
    file.seek(0)
    if file.size() <= memory_budget:
        return pa.py_buffer(memoryview(file.read_buffer()).toreadonly())
    with tempfile.TemporaryFile(dir=get_temporary_cache_files_directory()) as scratch:
        shutil.copyfileobj(file, scratch, length=1 << 20)
        scratch.flush()
        return pa.py_buffer(mmap.mmap(scratch.fileno(), 0, access=mmap.ACCESS_READ))


def supports_plain_text(features: Features, text_field: str | None) -> bool:
    # When a map replaces a token column, HF can reuse its source dtype instead of the encoder's default.
    if "input_ids" in features or "attention_mask" in features:
        return False
    candidates = features.values() if text_field is None else (features.get(text_field),)
    return any(type(field) is Value and field.dtype in ("string", "large_string") for field in candidates)


def read_parquet_split(path: str, text_field: str | None = None):
    """Snapshot a plain local Parquet split. Rich HF features and empty inputs use the ordinary loader."""
    with pa.OSFile(path, "rb") as file:
        features = Features.from_arrow_schema(pq.read_schema(file))
        if (
            not all(type(feature) is Value for feature in features.values())
            or not supports_plain_text(features, text_field)
            or set(features).intersection(VLM_IMAGE_COLUMNS)
        ):
            return None
        snapshot = _snapshot_parquet(file, min(1 << 30, available_process_ram_bytes() // 16))
    with pq.ParquetFile(pa.BufferReader(snapshot)) as parquet:
        rows = parquet.metadata.num_rows
        if not rows:
            return None
        features = Features.from_arrow_schema(parquet.schema_arrow)
    if text_field in features:
        features = Features({text_field: features[text_field]})
    builder = BuilderConfig()
    info = DatasetInfo(
        builder_name="parquet",
        dataset_name="parquet",
        config_name=builder.name,
        version=builder.version,
        splits={"train": {"name": "train", "dataset_name": "parquet", "num_examples": rows}},
        download_size=snapshot.size,
    )
    return ParquetSplit(snapshot, features.arrow_schema, rows, info)


class ParquetSplit(Dataset):
    """Keep the compressed input snapshot alive. Random access materializes the usual Arrow table."""

    def __init__(self, source: pa.Buffer, schema: pa.Schema, rows: int, info):
        # Dataset initializes its format, indexes and features from the schema. Its regular transforms
        # can request the complete table through _data, just as a caller can through the data property.
        self.snapshot = ParquetSnapshot(source, schema, rows)
        digest = xxhash.xxh64(source)
        digest.update(schema.serialize())
        super().__init__(schema.empty_table(), split=Split.TRAIN, info=info, fingerprint=digest.hexdigest())
        del self._data

    def __del__(self):
        # Dataset also calls its destructor on context exit. Looking up _data here would decode
        # a split that the caller only streamed.
        for name in ("_data", "_indices", "snapshot"):
            vars(self).pop(name, None)

    @property
    def deferred(self):
        return "_data" not in vars(self)

    @property
    def cache_files(self):
        return [] if self.deferred and self._indices is None else super().cache_files

    @property
    def num_rows(self):
        if self.deferred and self._indices is None:
            return self.snapshot.rows
        return super().num_rows

    @property
    def column_names(self):
        return self.snapshot.schema.names if self.deferred else super().column_names

    @property
    def info(self):
        # DatasetInfo describes the decoded Arrow size, including validity and offset buffers.
        if self.deferred and self._info.dataset_size is None:
            _ = self.data
        return self._info

    @property
    def dataset_size(self):
        return self.info.dataset_size

    @property
    def size_in_bytes(self):
        return self.info.size_in_bytes

    def iter_tables(self, batch_rows=1024):
        size = 0
        with pq.ParquetFile(pa.BufferReader(self.snapshot.data)) as parquet:
            schema = self.snapshot.schema
            for batch in parquet.iter_batches(batch_size=batch_rows, columns=schema.names, use_threads=False):
                table = table_cast(pa.Table.from_batches([batch]), schema)
                size += table.nbytes
                yield table
        self._info.dataset_size = self._info.splits["train"].num_bytes = size
        self._info.size_in_bytes = self._info.download_size + size

    def __getstate__(self):
        # Map workers reading the materialized table do not need another copy of its compressed input.
        state = vars(self).copy()
        if not self.deferred:
            state.pop("snapshot", None)
        return state

    @cached_property
    def _data(self):
        return dataset_from_tables(
            self.iter_tables(),
            directory=get_temporary_cache_files_directory(),
            fingerprint=self._fingerprint,
            split=self.split,
        ).data
