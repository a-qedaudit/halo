"""A bounded local Parquet split with a batch reader and ordinary Dataset access."""

import glob
import os
import shutil
import tempfile
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cached_property

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import xxhash
from datasets import BuilderConfig, Dataset, DatasetInfo, Features, Split, Value
from datasets.data_files import resolve_pattern
from datasets.fingerprint import get_temporary_cache_files_directory
from datasets.table import table_cast

from halo.data.pipeline.arrow_batches import dataset_from_tables
from halo.data.sources.parquet_virtual import DEFAULT_GROUP_BYTES, plan_virtual_row_groups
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


def _source_tables(parquet, rows, schema):
    for batch in parquet.iter_batches(batch_size=rows, columns=schema.names, use_threads=False):
        if batch.schema == schema:
            yield pa.Table.from_batches([batch], schema=schema)
        else:
            yield table_cast(pa.Table.from_batches([batch]), schema)


def _parallel_groups(source, metadata, column, workers, pool):
    # Reader state belongs to one decoding thread. Futures are consumed in file order.
    local = threading.local()

    def read(index):
        if metadata.row_group(index).column(0).has_dictionary_page:
            # Repeated dictionary entries may expand far beyond the uncompressed page size.
            with pq.ParquetFile(
                pa.BufferReader(source), metadata=metadata, read_dictionary=[column], pre_buffer=False
            ) as reader:
                return reader.read_row_group(index, columns=[column], use_threads=False)
        if not hasattr(local, "reader"):
            local.reader = pq.ParquetFile(pa.BufferReader(source), metadata=metadata, pre_buffer=False)
        return local.reader.read_row_group(index, columns=[column], use_threads=False)

    executor = nullcontext(pool) if pool is not None else ThreadPoolExecutor(max_workers=workers)
    with executor as pool:
        pending = deque()
        for index in range(metadata.num_row_groups):
            pending.append(pool.submit(read, index))
            if len(pending) > workers:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


def _decoded_tables(table, schema):
    if pa.types.is_dictionary(table.field(0).type):
        for chunk in table.column(0).iterchunks():
            longest = pc.max(pc.binary_length(chunk.dictionary)).as_py() or 0
            rows = max(1, _TARGET_BATCH_BYTES // (longest + 9))
            for start in range(0, len(chunk), rows):
                strings = chunk.slice(start, rows).cast(schema[0].type)
                # Arrow's dictionary cast allocates a validity bitmap even for an all-valid page.
                if not strings.null_count:
                    strings = pa.Array.from_buffers(
                        strings.type, len(strings), [None, *strings.buffers()[1:]], offset=strings.offset
                    )
                yield pa.Table.from_arrays([strings], schema=schema)
    else:
        yield (
            pa.Table.from_arrays(table.columns, schema=schema) if table.schema == schema else table_cast(table, schema)
        )


class _SourceStringBytes:
    """Account for null bitmaps at the original reader's record batch boundaries."""

    def __init__(self, batch_rows):
        self.batch_rows = batch_rows
        self.bytes = 0
        self.pending = 0
        self.has_null = False

    def add(self, chunk, offset_width=0):
        if pa.types.is_dictionary(chunk.type):
            lengths = pc.take(pc.binary_length(chunk.dictionary), chunk.indices)
            self.bytes += len(chunk) * offset_width + (pc.sum(lengths).as_py() or 0)
        else:
            self.bytes += chunk.nbytes
            if chunk.buffers()[0] is not None:
                self.bytes -= (chunk.offset % 8 + len(chunk) + 7) // 8
        if not chunk.null_count and not self.has_null:
            self.pending = (self.pending + len(chunk)) % self.batch_rows
            return
        start = 0
        while start < len(chunk):
            take = min(self.batch_rows - self.pending, len(chunk) - start)
            self.has_null |= chunk.slice(start, take).null_count > 0
            self.pending += take
            start += take
            if self.pending == self.batch_rows:
                if self.has_null:
                    self.bytes += (self.pending + 7) // 8
                self.pending = 0
                self.has_null = False

    def total(self):
        return self.bytes + ((self.pending + 7) // 8 if self.has_null else 0)


def _offset_width(dtype):
    if dtype in (pa.string(), pa.binary()):
        return 4
    if dtype in (pa.large_string(), pa.large_binary()):
        return 8
    return 0


def _bounded_size_columns(parquet, schema, column, budget):
    fixed_width = 0
    for field in schema:
        if field.name == column:
            continue
        if not _offset_width(field.type):
            try:
                fixed_width += (field.type.bit_width + 7) // 8 + 1
            except ValueError:
                return False
            continue
        # Read a variable-width column as dictionary indices. Bound one physical group including the
        # dictionary, its offsets, indices and gathered value lengths, even when every entry is distinct.
        idx = parquet.schema.names.index(field.name)
        leaf = parquet.schema.column(idx)
        if (
            leaf.path != field.name
            or leaf.physical_type != "BYTE_ARRAY"
            or parquet.schema_arrow.field(field.name).type != field.type
        ):
            return False
        for i in range(parquet.num_row_groups):
            group = parquet.metadata.row_group(i)
            chunk = group.column(idx)
            if not set(chunk.encodings) <= {"PLAIN", "RLE", "BIT_PACKED", "PLAIN_DICTIONARY", "RLE_DICTIONARY"}:
                return False
            if chunk.total_uncompressed_size + 32 * (1 + group.num_rows) > budget:
                return False
    return fixed_width * _MAX_BATCH_ROWS <= budget


def _remaining_column_bytes(source, parquet, rows, schema, column):
    fields = [field for field in schema if field.name != column]
    fixed = pa.schema([f for f in fields if not _offset_width(f.type)])
    size = sum(table.nbytes for table in _source_tables(parquet, rows, fixed)) if len(fixed) else 0
    binary = [f for f in fields if _offset_width(f.type)]
    if binary:
        with pq.ParquetFile(
            pa.BufferReader(source), read_dictionary=[f.name for f in binary], pre_buffer=False
        ) as reader:
            for field in binary:
                counted = _SourceStringBytes(rows)
                for i in range(parquet.num_row_groups):
                    chunks = reader.read_row_group(i, columns=[field.name], use_threads=False).column(0)
                    for chunk in chunks.iterchunks():
                        counted.add(chunk, _offset_width(field.type))
                size += counted.total()
    return size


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

    def plan_column(self, column, max_workers, *, target_bytes=DEFAULT_GROUP_BYTES):
        """Return the per-file metadata and reader count that fit this split's memory budget."""
        available = available_process_ram_bytes()
        size_budget = min(_TARGET_BATCH_BYTES, available // 4)
        plans = []
        largest = 0
        for source in self.snapshot.files:
            with pq.ParquetFile(pa.BufferReader(source)) as parquet:
                plan = plan_virtual_row_groups(source, parquet, column, target_bytes=target_bytes)
                if plan is not None and not _bounded_size_columns(parquet, self.snapshot.schema, column, size_budget):
                    plan = None
                plans.append(plan)
                if plan is not None:
                    for index in range(plan.num_row_groups):
                        group = plan.row_group(index)
                        largest = max(largest, group.total_byte_size + 9 * (group.num_rows + 1))
        if largest:
            # Reserve memory for source and output buffers, including the group held by the consumer.
            slots = available // (4 * largest)
            if slots > 2:
                return plans, min(max_workers, slots - 2)
        return None, 0

    def iter_tables(self, batch_rows=_MAX_BATCH_ROWS, *, column=None, plans=None, workers=1, pool=None):
        """Yield source tables, projecting the requested column when a virtual plan is supplied."""
        size = 0
        schema = self.snapshot.schema
        for i, source in enumerate(self.snapshot.files):
            with pq.ParquetFile(pa.BufferReader(source)) as parquet:
                rows = _batch_rows(parquet, schema.names, batch_rows)
                if plans is not None and plans[i] is not None:
                    projected = pa.schema([schema.field(column)], metadata=schema.metadata)
                    counted = _SourceStringBytes(rows)
                    for table in _parallel_groups(source, plans[i], column, workers, pool):
                        for decoded in _decoded_tables(table, projected):
                            for chunk in decoded.column(0).iterchunks():
                                counted.add(chunk)
                            yield decoded
                    size += counted.total()
                    size += _remaining_column_bytes(source, parquet, rows, schema, column)
                    continue
                for table in _source_tables(parquet, rows, schema):
                    size += table.nbytes
                    yield table.select([column]) if plans is not None else table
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
