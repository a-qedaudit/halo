"""Write an unsharded packed split into the bake's private staging directory."""

import json
from contextlib import ExitStack
from itertools import chain
from pathlib import Path

import pyarrow as pa
from datasets import Dataset, DatasetInfo, Features, config
from datasets.table import MemoryMappedTable, concat_tables
from datasets.utils.py_utils import convert_file_size_to_int

from halo.data.pipeline.arrow_batches import fingerprint_stream


def _stream_framing(schema):
    # Both the schema and the end marker depend on Arrow's active IPC format.
    stream = pa.BufferOutputStream()
    with pa.ipc.new_stream(stream, schema):
        pass
    frame = stream.getvalue()
    with pa.BufferReader(frame) as reader:
        pa.ipc.read_schema(reader)
        size = reader.tell()
    return frame.slice(0, size), frame.slice(size)


class _ShardPayload:
    """Forward record batch bytes while each shard supplies its own schema and end marker."""

    def __init__(self, schema):
        header, _ = _stream_framing(schema)
        self.header_remaining = header.size
        self.file = None

    def write(self, data):
        # Arrow emits the logical stream's schema lazily, on its first write.
        if self.header_remaining:
            skip = min(len(data), self.header_remaining)
            self.header_remaining -= skip
            data = memoryview(data)[skip:]
        if self.file is not None and len(data):
            self.file.write(data)


def _bounded_tables(table, payload_limit):
    size = sum(pa.ipc.get_record_batch_size(batch) for batch in table.to_batches())
    if size <= payload_limit or len(table) <= 1:
        yield table, size
        return
    middle = len(table) // 2
    yield from _bounded_tables(table.slice(0, middle), payload_limit)
    yield from _bounded_tables(table.slice(middle), payload_limit)


def _write_shards(tables, folder, schema, fingerprint_writer, payload):
    limit = convert_file_size_to_int(config.MAX_SHARD_SIZE)
    if limit <= 0:
        raise ValueError("MAX_SHARD_SIZE must be positive.")
    header, end = _stream_framing(schema)
    payload_limit = limit - header.size - end.size
    paths = []
    file = None
    size = 0
    with ExitStack() as streams:
        for table in tables:
            for index, (piece, piece_bytes) in enumerate(_bounded_tables(table, payload_limit)):
                if file is None or size + piece_bytes > payload_limit:
                    streams.close()
                    path = folder / f"data-{len(paths):05d}.arrow"
                    paths.append(path)
                    file = streams.enter_context(pa.OSFile(str(path), "wb"))
                    file.write(header)
                    streams.callback(file.write, end)
                    size = 0
                if piece is table:
                    payload.file = file
                    try:
                        fingerprint_writer.write_table(table)
                    finally:
                        payload.file = None
                else:
                    # Shard boundaries may split a logical record batch; its original framing is hashed once.
                    if index == 0:
                        fingerprint_writer.write_table(table)
                    for batch in piece.to_batches():
                        file.write(batch.serialize())
                size += piece_bytes
    return [path.rename(folder / f"data-{i:05d}-of-{len(paths):05d}.arrow") for i, path in enumerate(paths)]


class PackedSplitWriter:
    def __init__(self, directory: str):
        self.directory = Path(directory)
        self.written = set()

    def write(self, tables, split_name) -> Dataset:
        first = next(tables)
        folder = self.directory / split_name
        folder.mkdir(parents=True, exist_ok=False)
        features = Features.from_arrow_schema(first.schema)
        payload = _ShardPayload(first.schema)
        with fingerprint_stream(first.schema, None, payload) as (fingerprint_writer, digest):
            paths = _write_shards(chain((first,), tables), folder, features.arrow_schema, fingerprint_writer, payload)
        fingerprint = digest.hexdigest()
        mapped = concat_tables([MemoryMappedTable.from_file(str(path)) for path in paths])
        info = DatasetInfo(features=features)
        info.write_to_directory(folder)
        state = {
            "_data_files": [{"filename": path.name} for path in paths],
            "_fingerprint": fingerprint,
            "_format_columns": None,
            "_format_kwargs": {},
            "_format_type": None,
            "_output_all_columns": False,
            "_split": None,
        }
        (folder / config.DATASET_STATE_JSON_FILENAME).write_text(json.dumps(state), encoding="utf-8")
        self.written.add(split_name)
        return Dataset(mapped, info=info, fingerprint=fingerprint)

    def finish(self, splits):
        for key, dataset in splits.items():
            if key not in self.written:
                dataset.save_to_disk(self.directory / key)
        (self.directory / config.DATASETDICT_JSON_FILENAME).write_text(json.dumps({"splits": list(splits)}))
