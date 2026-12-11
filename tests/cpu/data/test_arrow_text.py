"""Streaming text preparation, packing boundaries, source snapshots and the HF fallback."""

import pickle
import threading

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import ClassLabel, Dataset, DatasetDict, Features, Value, load_from_disk
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import arrow_batches, byte_bpe
from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS, coordinated_pack, scratch_dataset_maps
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import arrow_text, prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import parquet_split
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


@pytest.mark.parametrize("native", [True, False])
def test_parallel_pages_pack_across_rejected_rows_and_files(tmp_path, tokenizer, monkeypatch, native):
    if not native:
        tokenizer.backend_tokenizer.normalizer = normalizers.Replace("!", "")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setattr(arrow_text, "available_cpu_count", lambda: 8)
    monkeypatch.setattr(arrow_text, "DEFAULT_GROUP_BYTES", 2048)
    paths = []
    values = []
    for shard in range(2):
        texts = [
            None if i % 13 == 0 else "" if i % 7 == 0 else f"{shard} {i} 猫 é! <EOS>"
            for i in range(PACK_BATCH_ROWS + 53)
        ]
        values.extend(texts)
        path = tmp_path / f"{shard}.parquet"
        pq.write_table(pa.table({"text": texts}), path, use_dictionary=False, write_batch_size=32, data_page_size=512)
        paths.append(str(path))
    source = parquet_split.read_parquet_split(paths)
    plans, _ = source.plan_column("text", 2, target_bytes=2048)
    assert all(plan.num_row_groups > 1 for plan in plans)
    config = PreprocessingConfig(
        mode="text", model_name_or_path="local", num_proc=8, max_length=64, pack_sequences=True
    )
    accepted = [
        row + [tokenizer.eos_token_id]
        for row in tokenizer([text for text in values if text], add_special_tokens=False).input_ids
    ]
    assert len(accepted) > PACK_BATCH_ROWS
    with scratch_dataset_maps(str(tmp_path / "maps")):
        expected = coordinated_pack(Dataset.from_dict({"input_ids": accepted}), config.max_length, "bfd", num_proc=1)
        actual = tokenize_dataset(source, tokenizer, config, pack=True)
    assert actual["input_ids"][:] == expected["input_ids"][:]
    assert actual["seq_lengths"][:] == expected["seq_lengths"][:]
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


@pytest.mark.parametrize("source_kind", ["parquet", "memory", "selection"])
@pytest.mark.parametrize("strategy", [None, "bfd", "bfd_split", "wrapped"])
@pytest.mark.parametrize("append_eos", [True, False])
def test_hf_batch_matches_row_map_and_pack(tmp_path, source_kind, strategy, append_eos):
    words = {"a": 0, "b": 1, "<unk>": 2, "<EOS>": 3}
    backend = Tokenizer(models.WordLevel(words, unk_token="<unk>"))
    backend.normalizer = normalizers.Replace("!", "")
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(single="$A <EOS>", special_tokens=[("<EOS>", 3)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<EOS>", pad_token="<EOS>")
    tokenizer.split_special_tokens = True
    texts = ["a b a", None, "", "!", "b", "a <EOS>", "a b", "a", "é"] * 17
    if source_kind == "parquet":
        source = _source(tmp_path, texts)
    else:
        source = Dataset.from_dict({"a.b": texts})
        if source_kind == "selection":
            source = source.select(range(len(source) - 1, -1, -1))
    config = PreprocessingConfig(
        mode="text",
        text_field="a.b",
        model_name_or_path="local",
        max_length=2,
        num_proc=3,
        pack_sequences=strategy is not None,
        packing_strategy=strategy or "bfd",
        append_eos=append_eos,
    )
    assert byte_bpe.ByteBPE.from_tokenizer(tokenizer) is None
    # Simulate a tokenizer previously used for a left-truncated, padded batch.
    backend = tokenizer.backend_tokenizer
    backend.enable_truncation(1, direction="left")
    backend.enable_padding(length=5, pad_id=3, pad_token="<EOS>")
    state = backend.to_str()
    ids = arrow_text.encode_text_split(source, tokenizer, config, "train", pack=bool(strategy))
    assert ids is not None
    actual, count = arrow_text.build_text_split(ids, source, "train", config, pack=bool(strategy))
    if source_kind == "parquet":
        assert source.deferred
    assert backend.to_str() == state

    process = build_text_row_processor(tokenizer, 2, "a.b", append_eos=append_eos, truncate=strategy is None)
    reference = source.map(process, remove_columns=source.column_names).filter(is_valid_example)
    assert count == len(reference)
    if strategy:
        reference = coordinated_pack(reference, 2, strategy, num_proc=1)
    assert actual[:] == reference[:]


@pytest.mark.parametrize("parallelism", [None, "true", "false"])
def test_hf_worker_budget_and_oversized_document(tmp_path, monkeypatch, parallelism):
    if parallelism is None:
        monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)
    else:
        monkeypatch.setenv("TOKENIZERS_PARALLELISM", parallelism)
    source = _source(tmp_path, ["a", "a " * 150_000, "", None, "a", "a"])
    config = PreprocessingConfig(mode="text", text_field="a.b", model_name_or_path="local", max_length=1, num_proc=2)
    backend = Tokenizer(models.WordLevel({"a": 0, "[unk]": 1}, unk_token="[unk]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<EOS>")
    batch_sizes = []
    original = Tokenizer.encode_batch_fast

    def encode(self, documents, **kwargs):
        batch_sizes.append(len(documents))
        return original(self, documents, **kwargs)

    monkeypatch.setattr(Tokenizer, "encode_batch_fast", encode)
    actual = tokenize_dataset(source, tokenizer, config)
    assert actual["input_ids"][:] == [[tokenizer.eos_token_id]] * 4
    assert 1 in batch_sizes
    if parallelism != "false":
        assert max(batch_sizes) <= config.num_proc
    assert source.deferred


def test_hf_callback_error_joins_workers_and_preserves_existing_settings(tmp_path, monkeypatch):
    threads = set()

    class RejectText:
        def pre_tokenize(self, text):
            threads.add(threading.current_thread())
            raise ValueError("document rejected by pre-tokenizer")

    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    source = _source(tmp_path, ["text"] * 512)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"text": 0})))
    backend = tokenizer.backend_tokenizer
    backend.pre_tokenizer = pre_tokenizers.PreTokenizer.custom(RejectText())
    config = PreprocessingConfig(mode="text", text_field="a.b", model_name_or_path="local", num_proc=3)
    with pytest.raises(Exception, match="document rejected by pre-tokenizer"):
        tokenize_dataset(source, tokenizer, config)
    assert threads and all(not thread.is_alive() for thread in threads)
    assert source.deferred

    backend.enable_truncation(max_length=1)
    monkeypatch.setattr(source, "iter_tables", lambda: pytest.fail("decoded before selecting an encoder"))
    assert arrow_text.encode_text_split(source, tokenizer, config, "train", False) is None
    assert backend.truncation["max_length"] == 1


def test_tokenizer_override_declines_before_opening_parquet(tmp_path, monkeypatch):
    class CustomTokenizer(PreTrainedTokenizerFast):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    source = _source(tmp_path, ["word", None])
    tokenizer = CustomTokenizer(tokenizer_object=Tokenizer(models.WordLevel({"word": 0})))
    config = PreprocessingConfig(mode="text", text_field="a.b", model_name_or_path="local", num_proc=2)
    monkeypatch.setattr(source, "iter_tables", lambda: pytest.fail("decoded before selecting an encoder"))
    assert arrow_text.encode_text_split(source, tokenizer, config, "train", False) is None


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
