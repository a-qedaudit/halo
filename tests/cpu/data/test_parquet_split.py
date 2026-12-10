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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
