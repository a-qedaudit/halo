"""Streaming text preparation, packing boundaries, source snapshots and the HF fallback."""

import pickle

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import ClassLabel, Dataset, DatasetDict, Features, Value, load_from_disk
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import arrow_batches, byte_bpe
from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS, coordinated_pack, scratch_dataset_maps
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import arrow_text, prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.parquet_split import ParquetSplit


@pytest.fixture
def tokenizer():
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    backend = Tokenizer(models.BPE(vocab=dict(zip(alphabet, range(len(alphabet)), strict=True)), merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<EOS>")


def _source(tmp_path, values):
    path = tmp_path / "input.parquet"
    table = pa.table({"id": list(range(len(values))), "a.b": pa.array(values, type=pa.string())})
    pq.write_table(table, path, row_group_size=211)
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(path), output=str(tmp_path / "bake"))
    return prepare_dataset_tool.load_input_dataset(args)["train"]


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_streamed_rows_reopen_with_hf_pack_order_and_boundaries(tmp_path, tokenizer, strategy, monkeypatch):
    texts = ["long document", None, "", "é", "<EOS>", "abc"] * (PACK_BATCH_ROWS // 3)
    source = _source(tmp_path, texts)
    config = PreprocessingConfig(
        mode="text",
        model_name_or_path="local",
        text_field="a.b",
        num_proc=2,
        max_length=4,
        pack_sequences=True,
        packing_strategy=strategy,
    )
    assert byte_bpe.ByteBPE.from_tokenizer(tokenizer) is not None
    monkeypatch.setattr("datasets.config.MAX_SHARD_SIZE", "10KB")
    with scratch_dataset_maps(str(tmp_path / "maps")):
        unpacked = tokenize_dataset(source, tokenizer, config)
        assert source.deferred
        docs = [
            tokenizer(text, add_special_tokens=False).input_ids + [tokenizer.eos_token_id] for text in texts if text
        ]
        assert unpacked["input_ids"][:] == docs
        assert unpacked["attention_mask"][:] == [[1] * len(doc) for doc in docs]
        assert unpacked.split == source.split and unpacked.info.builder_name == "parquet"
        source.info.description = unpacked.info.description = "input corpus"
        reference = coordinated_pack(unpacked, config.max_length, strategy, num_proc=1)
        in_memory = tokenize_dataset(source, tokenizer, config, pack=True)
        output = str(tmp_path / "artifact")
        preprocess_dataset(DatasetDict(train=source), tokenizer, config, output, staged_output=True)
        packed = load_from_disk(output)["train"]
        assert packed.data.table.equals(reference.data.table)
        for result in (packed, in_memory):
            assert result.split == reference.split
            assert result.info == reference.info
            assert result.features == reference.features
            assert result.format == reference.format
        assert len(packed.cache_files) > 1
        assert source.deferred


def test_direct_reader_preserves_input_snapshot_and_dataset_access(tmp_path):
    original = ["before", None, "", "日本語"]
    source = _source(tmp_path, original)
    pq.write_table(pa.table({"different": ["after"]}), tmp_path / "input.parquet")
    assert source.deferred
    assert len(source) == 4
    restored = pickle.loads(pickle.dumps(source))
    assert restored.select([3, 0])["a.b"][:] == ["日本語", "before"]
    assert source["a.b"][:] == original


def test_rich_features_and_images_use_the_hf_loader(tmp_path):
    source = tmp_path / "labelled.parquet"
    Dataset.from_dict(
        {"text": ["example"], "label": [1]},
        features=Features({"text": Value("string"), "label": ClassLabel(names=["a", "b"])}),
    ).to_parquet(source)
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(source), output="unused")
    dataset = prepare_dataset_tool.load_input_dataset(args, text_field="text")["train"]
    assert not isinstance(dataset, ParquetSplit)
    assert dataset.features["label"].int2str(1) == "b"
    pq.write_table(pa.table({"text": ["example"], "image": ["image.png"]}), source)
    dataset = prepare_dataset_tool.load_input_dataset(args, text_field="text")["train"]
    assert dataset.column_names == ["text", "image"]


def test_formatted_or_reordered_rows_use_their_dataset_view(tmp_path, tokenizer):
    source = _source(tmp_path, ["first", "second", "third"]).select([2, 0])
    config = PreprocessingConfig(mode="text", text_field="a.b", model_name_or_path="local", num_proc=1)
    with scratch_dataset_maps(str(tmp_path / "maps")):
        ids = tokenize_dataset(source, tokenizer, config)["input_ids"][:]
    assert ids == [
        tokenizer(t, add_special_tokens=False).input_ids + [tokenizer.eos_token_id] for t in ("third", "first")
    ]


@pytest.mark.parametrize("format_options", [{"columns": ["text"]}, {"output_all_columns": True}, {"lazy": True}])
def test_explicit_python_formats_survive_tokenization(tmp_path, tokenizer, format_options):
    source = Dataset.from_dict({"text": ["a", "", "b"]}).with_format(None, **format_options)
    config = PreprocessingConfig(mode="text", model_name_or_path="local", num_proc=1)
    expected = source.map(build_text_row_processor(tokenizer, config.max_length), remove_columns=source.column_names)
    expected = expected.filter(is_valid_example)
    assert arrow_text.encode_text_split(source, tokenizer, config, "train", False) is None
    with scratch_dataset_maps(str(tmp_path / "maps")):
        actual = tokenize_dataset(source, tokenizer, config)
    assert actual.format == expected.format
    assert actual.data.table.equals(expected.data.table)


@pytest.mark.parametrize("column", ["input_ids", "attention_mask"])
def test_existing_token_columns_keep_the_hf_writer_type(tmp_path, tokenizer, column):
    table = pa.table({"text": ["a", "b"], column: pa.array([[99], [42]], type=pa.list_(pa.int64()))})
    path = tmp_path / "wide.parquet"
    pq.write_table(table, path)
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(path), output=str(tmp_path / "artifact"))
    source = prepare_dataset_tool.load_input_dataset(args, text_field="text")["train"]
    assert source.column_names == table.column_names
    config = PreprocessingConfig(mode="text", model_name_or_path="local", num_proc=1)
    expected = source.map(build_text_row_processor(tokenizer, config.max_length), remove_columns=source.column_names)
    assert arrow_text.encode_text_split(source, tokenizer, config, "train", False) is None
    with scratch_dataset_maps(str(tmp_path / "maps")):
        actual = tokenize_dataset(source, tokenizer, config)
    assert actual.features == expected.features
    assert actual.data.table.equals(expected.data.table)


def test_rejected_documents_and_unsupported_tokenizer(tmp_path):
    source = _source(tmp_path, ["word", None])
    backend = Tokenizer(models.WordLevel({"word": 0, "<unk>": 1}, unk_token="<unk>"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<EOS>")
    config = PreprocessingConfig(mode="text", text_field="a.b", model_name_or_path="local", num_proc=1)
    assert arrow_text.encode_text_split(source, tokenizer, config, "train", False) is None
    with scratch_dataset_maps(str(tmp_path / "maps")):
        assert tokenize_dataset(source, tokenizer, config)["input_ids"][:] == [[0, tokenizer.eos_token_id]]


def test_spill_writes_a_single_ordered_stream_and_removes_failed_writes(tmp_path, monkeypatch):
    batches = [pa.table({"ids": [1, 2]}), pa.table({"ids": [3]})]
    in_memory = arrow_batches.dataset_from_tables(batches, directory=str(tmp_path))
    monkeypatch.setattr(arrow_batches, "available_process_ram_bytes", lambda: 0)
    spilled = arrow_batches.dataset_from_tables(batches, directory=str(tmp_path))
    assert spilled.cache_files and spilled["ids"][:] == [1, 2, 3]
    assert spilled._fingerprint == in_memory._fingerprint
    before = list(tmp_path.iterdir())

    def interrupted():
        yield batches[0]
        raise RuntimeError("encoding failed")

    with pytest.raises(RuntimeError, match="encoding failed"):
        arrow_batches.dataset_from_tables(interrupted(), directory=str(tmp_path))
    assert list(tmp_path.iterdir()) == before


def test_empty_native_split_raises(tmp_path, tokenizer):
    source = _source(tmp_path, ["", None])
    config = PreprocessingConfig(mode="text", text_field="a.b", model_name_or_path="local", num_proc=1)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(source, tokenizer, config)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
