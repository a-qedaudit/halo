"""Packed shards preserve the logical IPC fingerprint across physical file boundaries."""

import json

import pyarrow as pa
import pytest
import xxhash
from datasets import Features, load_from_disk

from halo.data.preprocessed.packed_split import PackedSplitWriter


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("limit", ["1MB", "4KB", "1KB"])
def test_shards_hash_the_unsplit_ipc_stream(tmp_path, monkeypatch, limit, legacy):
    if legacy:
        monkeypatch.setenv("ARROW_PRE_0_15_IPC_FORMAT", "1")
    table = pa.table({"input_ids": [[i] * 96 for i in range(12)], "seq_lengths": [[96]] * 12})
    logical = [table.slice(1, 2), pa.concat_tables([table.slice(5, 4), table.slice(9, 3)])]
    serialized = pa.BufferOutputStream()
    with pa.ipc.new_stream(serialized, table.schema) as reference:
        for batch in logical:
            reference.write_table(batch)
    expected = xxhash.xxh64(b"None")
    expected.update(serialized.getvalue())

    monkeypatch.setattr("datasets.config.MAX_SHARD_SIZE", limit)
    writer = PackedSplitWriter(str(tmp_path))
    written = writer.write(iter(logical), "train")
    writer.finish({"train": written})
    loaded = load_from_disk(tmp_path)["train"]
    state = json.loads((tmp_path / "train" / "state.json").read_text())
    assert written._fingerprint == state["_fingerprint"] == expected.hexdigest()
    assert loaded.data.table.equals(pa.concat_tables(logical))
    assert (len(loaded.cache_files) == 1) == (limit == "1MB")
    for file in loaded.cache_files:
        with pa.ipc.open_stream(file["filename"]) as reader:
            assert reader.schema.equals(Features.from_arrow_schema(table.schema).arrow_schema, check_metadata=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
