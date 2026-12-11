"""Local Parquet discovery, projection and split snapshots."""

import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import ClassLabel, Dataset, Features, Value, load_dataset

from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, load_input_dataset
from halo.data.sources import parquet_split
from halo.data.sources.parquet_split import ParquetSplit


@pytest.mark.parametrize("pattern", ["", "*.parquet", "part-?.parquet"])
def test_multifile_snapshot_matches_hf_order_and_schema(tmp_path, pattern, monkeypatch):
    for shard in ("c", "a", "b"):
        texts = [shard * 3, None, "more " + shard]
        pq.write_table(pa.table({"text": pa.array(texts, type=pa.string())}), tmp_path / f"part-{shard}.parquet")
    pq.write_table(pa.table({"text": ["hidden"]}), tmp_path / ".hidden.parquet")
    pattern_path = tmp_path / pattern
    expected = load_dataset("parquet", data_files=str(tmp_path / (pattern or "*.parquet")), split="train")
    args = PrepareDatasetArguments(input=str(pattern_path), output="unused")
    source = load_input_dataset(args, text_field="text")["train"]
    assert isinstance(source, ParquetSplit)
    assert source.deferred
    (tmp_path / "part-c.parquet").unlink()
    monkeypatch.setattr(parquet_split, "table_cast", lambda *_: pytest.fail("unexpected cast"))
    table = pa.concat_tables(source.iter_tables(batch_rows=2))
    assert source.deferred
    assert table.equals(expected.data.table, check_metadata=True)
    assert len(source) == len(expected)
    assert source.select([4, 0])["text"][:] == expected.select([4, 0])["text"][:]


def test_empty_shard_uses_ordinary_loader(tmp_path):
    for name, texts in (("first", ["one"]), ("last", [])):
        pq.write_table(pa.table({"text": pa.array(texts, type=pa.string())}), tmp_path / f"{name}.parquet")
    assert parquet_split.read_parquet_split(str(tmp_path / "*.parquet")) is None


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="Linux file descriptor inspection")
def test_spilled_snapshots_release_each_file_descriptor(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(parquet_split, "available_process_ram_bytes", lambda: 0)
    monkeypatch.setattr(parquet_split, "get_temporary_cache_files_directory", lambda: str(scratch))
    paths = []
    for i in range(4):
        path = tmp_path / f"{i}.parquet"
        pq.write_table(pa.table({"text": [str(i)]}), path)
        paths.append(str(path))
    source = parquet_split.read_parquet_split(paths)
    for path in paths:
        os.unlink(path)
    assert not list(scratch.iterdir())
    for descriptor in Path("/proc/self/fd").iterdir():
        assert not descriptor.resolve().is_relative_to(scratch)
    assert pa.concat_tables(source.iter_tables())["text"].to_pylist() == ["0", "1", "2", "3"]


def test_multifile_directory_preserves_rich_features_and_test_split(tmp_path):
    features = Features({"text": Value("string"), "label": ClassLabel(names=["left", "right"])})
    for shard in (1, 0):
        dataset = Dataset.from_dict({"text": [str(shard)] * 4, "label": [shard] * 4}, features=features)
        dataset.to_parquet(tmp_path / f"{shard}.parquet")
    args = PrepareDatasetArguments(input=str(tmp_path), output="unused")
    train = load_input_dataset(args, text_field="text")["train"]
    assert not isinstance(train, ParquetSplit)
    assert train["label"][:] == [0] * 4 + [1] * 4
    assert train.features == features
    args.test_size = 0.25
    split = load_input_dataset(args)
    assert (len(split["train"]), len(split["test"])) == (6, 2)


@pytest.mark.parametrize("filename", ["{name}/part.parquet", "{name}-00000.parquet"])
def test_directory_preserves_named_splits(tmp_path, filename):
    for name in ("train", "test"):
        path = tmp_path / filename.format(name=name)
        path.parent.mkdir(exist_ok=True)
        pq.write_table(pa.table({"text": [name]}), path)
    args = PrepareDatasetArguments(input=str(tmp_path), output="unused")
    splits = load_input_dataset(args, text_field="text")
    assert set(splits) == {"train", "test"}
    assert [splits[key]["text"][:] for key in ("train", "test")] == [["train"], ["test"]]


def test_saved_dataset_precedes_parquet_sidecar(tmp_path):
    Dataset.from_dict({"text": ["saved"]}).save_to_disk(tmp_path)
    pq.write_table(pa.table({"text": ["other"]}), tmp_path / "sidecar.parquet")
    args = PrepareDatasetArguments(input=str(tmp_path), output="unused")
    assert load_input_dataset(args)["train"]["text"][:] == ["saved"]


def test_multifile_schema_cast_uses_hf_builder(tmp_path):
    pq.write_table(pa.table({"text": ["one"], "x": pa.array([1], type=pa.int64())}), tmp_path / "1.parquet")
    pq.write_table(pa.table({"text": ["two"], "x": pa.array([2], type=pa.int32())}), tmp_path / "2.parquet")
    args = PrepareDatasetArguments(input=str(tmp_path), output="unused")
    train = load_input_dataset(args, text_field="text")["train"]
    assert not isinstance(train, ParquetSplit)
    assert train["x"][:] == [1, 2]
    assert train.features["x"] == Value("int64")


@pytest.mark.parametrize("kind", [pa.string(), pa.large_string()])
def test_virtual_and_unsplit_shards_keep_order_and_source_info(tmp_path, kind):
    paths = []
    for i in range(3):
        values = [None if j % 19 == 3 else "" if j % 31 == 0 else f"{i} 文 {j}" * 10 for j in range(2300)]
        schema = pa.schema(
            [("extra", pa.int64()), pa.field("text", kind, metadata={b"comment": b"text"})],
            metadata={b"owner": b"file"},
        )
        table = pa.Table.from_arrays([pa.array(range(len(values))), pa.array(values, type=kind)], schema=schema)
        path = tmp_path / f"{i}.parquet"
        pq.write_table(
            table,
            path,
            use_dictionary=True,
            data_page_size=500,
            dictionary_pagesize_limit=200 if i != 1 else 1 << 20,
            write_batch_size=32,
        )
        paths.append(str(path))
    source = parquet_split.read_parquet_split(paths)
    original = pa.concat_tables(source.iter_tables(batch_rows=127))
    size = source.info.dataset_size
    plans, workers = source.plan_column("text", 2, target_bytes=4096)
    assert workers == 2
    assert [p is not None for p in plans] == [True, False, True]
    tables = source.iter_tables(batch_rows=127, column="text", plans=plans, workers=2)
    assert pa.concat_tables(tables).equals(original.select(["text"]), check_metadata=True)
    assert source.info.dataset_size == size
    assert source.deferred


@pytest.mark.parametrize("nullable", [False, True])
@pytest.mark.parametrize("batch_rows", [39, 64, 16384])
def test_virtual_string_sizes_use_original_validity_boundaries(tmp_path, monkeypatch, nullable, batch_rows):
    path = tmp_path / "strings.parquet"
    # The largest case has a 64 MiB Arrow row group with a single 8 KiB dictionary entry.
    first_rows = 8192 if batch_rows == 16384 else 129
    first = pa.array(["x" * 8192] * (first_rows - 1) + [None if nullable else "x" * 8192])
    texts = [None if nullable and i % 43 == 5 else f"{i}/abcdefghijk" * 6 for i in range(2048)]
    with pq.ParquetWriter(
        path,
        pa.schema([("text", pa.string())]),
        dictionary_pagesize_limit=12288,
        data_page_size=8192,
        write_batch_size=32,
    ) as writer:
        writer.write_table(pa.table({"text": first}))
        writer.write_table(pa.table({"text": texts}))

    source = parquet_split.read_parquet_split([str(path)])
    expected = sum(t.nbytes for t in source.iter_tables(batch_rows=batch_rows))
    plans, readers = source.plan_column("text", 2)
    assert plans is not None
    monkeypatch.setattr(parquet_split, "_source_tables", lambda *_: pytest.fail("reread the selected string column"))
    largest = max(t.nbytes for t in source.iter_tables(batch_rows, column="text", plans=plans, workers=readers))
    assert largest <= 32 << 20
    assert source.info.dataset_size == expected
    assert source.info.splits["train"].num_bytes == expected


@pytest.mark.parametrize("kind", [pa.string(), pa.large_string(), pa.binary(), pa.large_binary()])
@pytest.mark.parametrize("dictionary", [False, True])
def test_unselected_binary_column_sizes(tmp_path, monkeypatch, kind, dictionary):
    path = tmp_path / "side-column.parquet"
    encoded = [None if i % 47 == 3 else "s" * (i % 101) for i in range(3109)]
    pq.write_table(
        pa.table({"text": [str(i) * 7 for i in range(len(encoded))], "other": pa.array(encoded, type=kind)}),
        path,
        row_group_size=493,
        write_batch_size=16,
        data_page_size=128,
        use_dictionary=["other"] if dictionary else False,
    )
    split = parquet_split.read_parquet_split([str(path)])
    expected = sum(t.nbytes for t in split.iter_tables(125))
    plans, workers = split.plan_column("text", 2, target_bytes=512)
    assert plans is not None
    monkeypatch.setattr(parquet_split, "_source_tables", lambda *_: pytest.fail("expanded the side column"))
    assert sum(len(t) for t in split.iter_tables(125, column="text", plans=plans, workers=workers)) == len(encoded)
    assert split.info.dataset_size == expected


def test_large_residual_dictionary_counts_indices_without_expanding(tmp_path, monkeypatch):
    path = tmp_path / "repeat.parquet"
    count = 8193
    texts = [str(i) for i in range(count)]
    repeats = pa.DictionaryArray.from_arrays(
        pa.array([0] * (count - 1) + [None], type=pa.int32()), pa.array(["y" * 8192])
    )
    pq.write_table(
        pa.table({"text": texts, "id": repeats}),
        path,
        data_page_size=512,
        write_batch_size=64,
        store_schema=False,
        use_dictionary=["id"],
    )
    source = parquet_split.read_parquet_split([str(path)])
    plans, workers = source.plan_column("text", 2, target_bytes=4096)
    assert plans is not None
    checked = []
    original = parquet_split._SourceStringBytes.add

    def inspect(self, chunk, offset_width=0):
        if offset_width:
            assert pa.types.is_dictionary(chunk.type)
            assert chunk.nbytes < 1 << 20
            checked.append(len(chunk))
        return original(self, chunk, offset_width)

    monkeypatch.setattr(parquet_split._SourceStringBytes, "add", inspect)
    assert sum(len(t) for t in source.iter_tables(column="text", plans=plans, workers=workers)) == count
    assert sum(checked) == count
    assert source.info.dataset_size == sum(map(len, texts)) + (count - 1) * 8192 + 8 * count + (count + 7) // 8


def test_unselected_unsupported_encoding_uses_original_size_accounting(tmp_path):
    path = tmp_path / "delta.parquet"
    pq.write_table(
        pa.table({"text": [str(i) * 5 for i in range(1500)], "other": ["a" * 64] * 1500}),
        path,
        write_batch_size=16,
        data_page_size=128,
        use_dictionary=False,
        column_encoding={"other": "DELTA_BYTE_ARRAY"},
    )
    projected = parquet_split.read_parquet_split([str(path)], text_field="text")
    assert projected.plan_column("text", 2, target_bytes=512)[0] is not None
    split = parquet_split.read_parquet_split([str(path)])
    assert split.plan_column("text", 2, target_bytes=512) == (None, 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
