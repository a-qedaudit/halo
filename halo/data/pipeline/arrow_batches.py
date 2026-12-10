"""Bounded Arrow batch collection for a single-process dataset bake."""

import tempfile
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from pathlib import Path

import pyarrow as pa
import xxhash
from datasets import Dataset, DatasetInfo
from datasets.table import MemoryMappedTable

from halo.hardware import available_process_ram_bytes

_MAX_BUFFER_BYTES = 1 << 30


class _FingerprintSink:
    closed = False

    def __init__(self, split, output=None):
        self.output = output
        self.digest = xxhash.xxh64(str(split).encode())

    def write(self, buffer):
        self.digest.update(buffer)
        if self.output is not None:
            self.output.write(buffer)
        return len(buffer)


@contextmanager
def fingerprint_stream(schema: pa.Schema, split, output=None):
    """Yield an IPC writer and its digest. Closing the writer includes the end marker in the hash."""
    sink = _FingerprintSink(split, output)
    with pa.ipc.new_stream(sink, schema) as writer:
        yield writer, sink.digest


def table_fingerprint(table: pa.Table, split) -> str:
    """Hash an Arrow IPC stream and split name without copying the entire table into a byte string."""
    with fingerprint_stream(table.schema, split) as (writer, digest):
        writer.write_table(table)
    return digest.hexdigest()


def dataset_from_tables(
    tables: Iterable[pa.Table],
    *,
    directory: str,
    fingerprint: str | None = None,
    split=None,
    info: DatasetInfo | Callable[[], DatasetInfo] | None = None,
) -> Dataset:
    """Collect typed Arrow tables, spilling to a unique file in the caller's scratch directory when memory fills."""
    budget = min(_MAX_BUFFER_BYTES, available_process_ram_bytes() // 4)
    buffered: list[pa.Table] = []
    batches = iter(tables)
    for table in batches:
        # A sliced array can hold a larger parent buffer than its logical byte count.
        budget -= table.get_total_buffer_size()
        if budget >= 0:
            buffered.append(table)
            continue
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".arrow", delete=False) as scratch:
            try:
                sink = _FingerprintSink(split, scratch) if fingerprint is None else scratch
                with pa.ipc.new_stream(sink, table.schema) as writer:
                    if buffered:
                        writer.write_table(pa.concat_tables(buffered))
                        buffered.clear()
                    writer.write_table(table)
                    for remaining in batches:
                        writer.write_table(remaining)
                scratch.flush()
                mapped = MemoryMappedTable.from_file(scratch.name)
                if fingerprint is None:
                    fingerprint = sink.digest.hexdigest()
                return Dataset(mapped, info=info() if callable(info) else info, split=split, fingerprint=fingerprint)
            except BaseException:
                Path(scratch.name).unlink(missing_ok=True)
                raise
    if not buffered:
        raise ValueError("Expected at least one Arrow table to supply the dataset schema.")
    combined = pa.concat_tables(buffered)
    if fingerprint is None:
        fingerprint = table_fingerprint(combined, split)
    return Dataset(combined, info=info() if callable(info) else info, split=split, fingerprint=fingerprint)
