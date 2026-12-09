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

# A stream ends with a four-byte continuation marker and a zero message size.
_IPC_END_BYTES = 8


def _bounded_tables(table, payload_limit):
    size = sum(pa.ipc.get_record_batch_size(batch) for batch in table.to_batches())
    if size <= payload_limit or len(table) <= 1:
        yield table, size
        return
    middle = len(table) // 2
    yield from _bounded_tables(table.slice(0, middle), payload_limit)
    yield from _bounded_tables(table.slice(middle), payload_limit)


def _write_shards(tables, folder, schema, fingerprint_writer):
    limit = convert_file_size_to_int(config.MAX_SHARD_SIZE)
    if limit <= 0:
        raise ValueError("MAX_SHARD_SIZE must be positive.")
    payload_limit = limit - schema.serialize().size - _IPC_END_BYTES
    paths = []
    writer = None
    size = 0
    with ExitStack() as streams:
        for table in tables:
            fingerprint_writer.write_table(table)
            for piece, piece_bytes in _bounded_tables(table, payload_limit):
                if writer is None or size + piece_bytes > payload_limit:
                    streams.close()
                    path = folder / f"data-{len(paths):05d}.arrow"
                    paths.append(path)
                    sink = streams.enter_context(pa.OSFile(str(path), "wb"))
                    writer = streams.enter_context(pa.ipc.new_stream(sink, schema))
                    size = 0
                writer.write_table(piece)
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
        with fingerprint_stream(first.schema, None) as (fingerprint_writer, digest):
            paths = _write_shards(chain((first,), tables), folder, features.arrow_schema, fingerprint_writer)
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
