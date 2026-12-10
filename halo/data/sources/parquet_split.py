"""A bounded local Parquet split with a batch reader and ordinary Dataset access."""

import glob
import os
import shutil
import tempfile
from dataclasses import dataclass
from functools import cached_property

import pyarrow as pa
import pyarrow.parquet as pq
import xxhash
from datasets import BuilderConfig, Dataset, DatasetInfo, Features, Split, Value
from datasets.data_files import resolve_pattern
from datasets.fingerprint import get_temporary_cache_files_directory
from datasets.table import table_cast

from halo.data.pipeline.arrow_batches import dataset_from_tables
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
from halo.hardware import available_process_ram_bytes

_TARGET_BATCH_BYTES = 32 << 20
_MAX_BATCH_ROWS = 16384


@dataclass(frozen=True)
class ParquetSnapshot:
    files: tuple[pa.Buffer, ...]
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
    with tempfile.NamedTemporaryFile(dir=get_temporary_cache_files_directory()) as scratch:
        shutil.copyfileobj(file, scratch, length=1 << 20)
        scratch.flush()
        # Arrow retains the mapping without keeping a descriptor open for every shard.
        with pa.memory_map(scratch.name, "r") as mapped:
            return mapped.read_buffer()


def _batch_rows(parquet, columns, limit):
    # Wide rows need smaller batches. Estimate their size from the projected column chunks.
    indices = [parquet.schema.names.index(name) for name in columns]
    for index in range(parquet.num_row_groups):
        group = parquet.metadata.row_group(index)
        size = sum(group.column(i).total_uncompressed_size for i in indices)
        if size and group.num_rows:
            limit = min(limit, max(1, _TARGET_BATCH_BYTES * group.num_rows // size))
    return limit


def supports_plain_text(features: Features, text_field: str | None) -> bool:
    # When a map replaces a token column, HF can reuse its source dtype instead of the encoder's default.
    if "input_ids" in features or "attention_mask" in features:
        return False
    candidates = features.values() if text_field is None else (features.get(text_field),)
    return any(type(field) is Value and field.dtype in ("string", "large_string") for field in candidates)


def read_parquet_split(source: str | list[str], text_field: str | None = None, *, dataset_name: str = "parquet"):
    """Snapshot a plain local Parquet split. Rich HF features and empty inputs use the ordinary loader."""
    if isinstance(source, str):
        paths = sorted(resolve_pattern(source, base_path=os.getcwd())) if glob.has_magic(source) else [source]
    else:
        paths = source
    files = []
    rows = 0
    budget = min(1 << 30, available_process_ram_bytes() // 16)
    features = None
    for filename in paths:
        with pa.OSFile(filename, "rb") as file:
            with pq.ParquetFile(file) as parquet:
                if not parquet.num_row_groups or not parquet.metadata.row_group(0).num_rows:
                    return None
                current = Features.from_arrow_schema(parquet.schema_arrow)
                if features is None:
                    if (
                        not all(type(feature) is Value for feature in current.values())
                        or not supports_plain_text(current, text_field)
                        or set(current).intersection(VLM_IMAGE_COLUMNS)
                    ):
                        return None
                    features = current
                elif features != current:
                    # The HF builder owns casts between different source schemas.
                    return None
                rows += parquet.metadata.num_rows
            snapshot = _snapshot_parquet(file, budget)
            if snapshot.size <= budget:
                budget -= snapshot.size
            files.append(snapshot)
    if features is None:
        return None
    if text_field in features:
        features = Features({text_field: features[text_field]})
    builder = BuilderConfig()
    info = DatasetInfo(
        builder_name="parquet",
        dataset_name=dataset_name,
        config_name=builder.name,
        version=builder.version,
        splits={"train": {"name": "train", "dataset_name": dataset_name, "num_examples": rows}},
        download_size=sum(file.size for file in files),
    )
    return ParquetSplit(ParquetSnapshot(tuple(files), features.arrow_schema, rows), info)


class ParquetSplit(Dataset):
    """Keep the compressed input snapshot alive. Random access materializes the usual Arrow table."""

    def __init__(self, snapshot: ParquetSnapshot, info):
        # Dataset initializes its format, indexes and features from the schema. Its regular transforms
        # can request the complete table through _data, just as a caller can through the data property.
        self.snapshot = snapshot
        schema = snapshot.schema
        digest = xxhash.xxh64()
        for source in snapshot.files:
            if len(snapshot.files) > 1:
                digest.update(source.size.to_bytes(8, "little"))
            digest.update(source)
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
        info = super().info
        if self.deferred and info.dataset_size is None:
            _ = self.data
        return info

    @property
    def dataset_size(self):
        return self.info.dataset_size

    @property
    def size_in_bytes(self):
        return self.info.size_in_bytes

    def iter_tables(self, batch_rows=_MAX_BATCH_ROWS):
        size = 0
        schema = self.snapshot.schema
        for source in self.snapshot.files:
            with pq.ParquetFile(pa.BufferReader(source)) as parquet:
                rows = _batch_rows(parquet, schema.names, batch_rows)
                for batch in parquet.iter_batches(batch_size=rows, columns=schema.names, use_threads=False):
                    if batch.schema == schema:
                        table = pa.Table.from_batches([batch], schema=schema)
                    else:
                        table = table_cast(pa.Table.from_batches([batch]), schema)
                    size += table.nbytes
                    yield table
        info = super().info
        info.dataset_size = info.splits["train"].num_bytes = size
        info.size_in_bytes = info.download_size + size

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
