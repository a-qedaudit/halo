"""Local BPE file loading preserves the stock wrapper and its post-construction graph."""

import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import AddedToken, Tokenizer, models, normalizers, pre_tokenizers
from transformers import AutoTokenizer, Qwen2Tokenizer, Qwen3Config
from transformers.models.auto import tokenization_auto

from halo.data.pipeline.byte_bpe import ByteBPE, supports_standard_hf_encoding
from halo.data.pipeline.fast_tokenizer import load_local_bpe
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig


def _write_tokenizer(path, name="Qwen2Tokenizer", model_type="qwen3", padded=False):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {symbol: i for i, symbol in enumerate([*alphabet, "ab", "<unk>"])}
    backend = Tokenizer(models.BPE(vocab, [("a", "b")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    backend.normalizer = normalizers.NFKC()
    backend.add_special_tokens([AddedToken("<EOS>", lstrip=True, normalized=False, special=True)])
    if padded:
        backend.enable_padding(length=10)
        backend.enable_truncation(max_length=8)
    backend.save(str(path / "tokenizer.json"))
    (path / "chat_template.jinja").write_text("{{ messages }}")
    (path / "config.json").write_text(json.dumps({"model_type": model_type}))
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": name, "eos_token": "<EOS>", "model_max_length": 9000})
    )


def _assert_same_wrapper(tokenizer, stock):
    assert type(tokenizer) is type(stock)
    assert tokenizer.backend_tokenizer.__getstate__() == stock.backend_tokenizer.__getstate__()
    for key in (
        "eos_token_id",
        "pad_token_id",
        "bos_token_id",
        "unk_token_id",
        "added_tokens_decoder",
        "chat_template",
        "model_max_length",
        "split_special_tokens",
    ):
        assert getattr(tokenizer, key) == getattr(stock, key)
    assert supports_standard_hf_encoding(tokenizer) == supports_standard_hf_encoding(stock)
    texts = ["ab", "<EOS> ab", "e\u0301", "世界", "ab" * 2200]
    assert tokenizer(texts).input_ids == stock(texts).input_ids


@pytest.mark.parametrize(
    ("name", "model_type", "padded"),
    [
        ("Qwen2Tokenizer", "qwen3", False),
        ("Qwen2Tokenizer", "qwen3", True),
        ("TokenizersBackend", "gpt_oss", False),
        ("GemmaTokenizer", "gemma", False),
    ],
)
def test_local_bpe_matches_auto_tokenizer(tmp_path, name, model_type, padded):
    _write_tokenizer(tmp_path, name, model_type, padded)
    stock = AutoTokenizer.from_pretrained(tmp_path)
    tokenizer = load_local_bpe(tmp_path)
    _assert_same_wrapper(tokenizer, stock)


@pytest.mark.parametrize(
    "name",
    [
        "qwen3-4b",
        "gpt-oss-20b",
        "gemma4-26b",
        "mistral-small-4",
        "nemotron-3.5-lightning",
        "inkling2-small",
        "muse-glimmer-30b",
        "muse-spark-open",
    ],
)
def test_cached_tokenizer_matches_stock_wrapper(name):
    root = os.environ.get("REF_ROOT")
    if not root or not (directory := Path(root) / "tokenizers" / name).is_dir():
        pytest.skip(f"needs cached {name} in REF_ROOT")
    config = PreprocessingConfig(model_name_or_path=str(directory), mode="text", num_proc=1)
    stock = AutoTokenizer.from_pretrained(directory, trust_remote_code=False)
    prepare_dataset_tool.apply_tokenizer_overrides(stock, config)
    _assert_same_wrapper(prepare_dataset_tool.load_tokenizer(config), stock)


def test_mixed_legacy_merge_formats_match_stock(tmp_path):
    _write_tokenizer(tmp_path)
    source = tmp_path / "tokenizer.json"
    state = json.loads(source.read_bytes())
    state["model"]["vocab"]["aba"] = len(state["model"]["vocab"])
    state["model"]["merges"] = ["a b", ["ab", "a"]]
    source.write_text(json.dumps(state))
    stock = AutoTokenizer.from_pretrained(tmp_path)
    tokenizer = load_local_bpe(tmp_path)
    assert tokenizer.backend_tokenizer.__getstate__() == stock.backend_tokenizer.__getstate__()


@pytest.mark.parametrize(
    "override",
    [
        {"tokenizer_class": "UnknownTokenizer"},
        {"fast_tokenizer_files": ["tokenizer.9.0.json"]},
        {"tokenizer_object": "unused"},
        {"auto_map": {"AutoTokenizer": [None, "custom.CustomTokenizer"]}},
    ],
)
def test_ineligible_sidecar_declines(tmp_path, override):
    _write_tokenizer(tmp_path)
    sidecar = tmp_path / "tokenizer_config.json"
    sidecar.write_text(json.dumps(json.loads(sidecar.read_bytes()) | override))
    assert load_local_bpe(tmp_path) is None


def test_public_loader_reads_live_model_after_same_size_replacement(tmp_path):
    _write_tokenizer(tmp_path)
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", num_proc=1, eos_token="a")
    tokenizer = prepare_dataset_tool.load_tokenizer(config)
    assert tokenizer.eos_token_id == tokenizer.convert_tokens_to_ids("a")
    backend = tokenizer.backend_tokenizer
    vocab = backend.get_vocab(with_added_tokens=False)
    size = backend.get_vocab_size()
    backend.model = models.BPE(vocab, [])
    assert backend.get_vocab_size() == size
    engine = ByteBPE.from_tokenizer(tokenizer)
    ids = engine.encode(pa.array(["ab"]), max_length=12, truncate=False, append_eos=False, workers=1)
    assert ids.to_pylist() == [[vocab["a"], vocab["b"]]]


def test_private_capture_is_immutable_and_public_resolve_reads_live_model(tmp_path):
    _write_tokenizer(tmp_path)
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", num_proc=1, eos_token="a")
    tokenizer, snapshot = prepare_dataset_tool._load_tokenizer(config, capture_model=True)
    backend = tokenizer.backend_tokenizer
    assert Tokenizer.from_buffer(snapshot).__getstate__() == backend.__getstate__()
    assert tokenizer.eos_token == "a"
    vocab = backend.get_vocab(with_added_tokens=False)
    backend.model = models.BPE(vocab, [])
    expected = [[vocab["a"], vocab["b"]]]
    for engine in [ByteBPE.resolve(tokenizer)[0], ByteBPE.from_tokenizer(tokenizer)]:
        assert (
            engine.encode(pa.array(["ab"]), max_length=12, truncate=False, append_eos=False, workers=1).to_pylist()
            == expected
        )
    assert Tokenizer.from_buffer(snapshot).encode("ab", add_special_tokens=False).ids == [vocab["ab"]]


def test_sidecar_conversion_override_uses_stock_file_graph(tmp_path):
    _write_tokenizer(tmp_path)
    sidecar = tmp_path / "tokenizer_config.json"
    sidecar.write_text(json.dumps(json.loads(sidecar.read_bytes()) | {"trust_remote_code": True}))
    stock = AutoTokenizer.from_pretrained(tmp_path, trust_remote_code=False)
    assert load_local_bpe(tmp_path) is None
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", num_proc=1)
    actual = prepare_dataset_tool.load_tokenizer(config)
    assert actual.backend_tokenizer.__getstate__() == stock.backend_tokenizer.__getstate__()


def test_registered_class_replacing_builtin_uses_auto(tmp_path, monkeypatch):
    _write_tokenizer(tmp_path)
    custom = type("Qwen2Tokenizer", (Qwen2Tokenizer,), {})
    monkeypatch.setattr(
        tokenization_auto, "REGISTERED_TOKENIZER_CLASSES", dict(tokenization_auto.REGISTERED_TOKENIZER_CLASSES)
    )
    mapping = tokenization_auto.TOKENIZER_MAPPING
    monkeypatch.setattr(mapping, "_extra_content", dict(mapping._extra_content))
    AutoTokenizer.register(Qwen3Config, tokenizer_class=custom, exist_ok=True)
    assert load_local_bpe(tmp_path) is None
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", num_proc=1)
    assert type(prepare_dataset_tool.load_tokenizer(config)) is custom


def test_local_parquet_bake_passes_its_constructor_snapshot(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    _write_tokenizer(model)
    input_file = tmp_path / "input.parquet"
    pq.write_table(pa.table({"text": ["ab", "aba", "世界", None]}), input_file)
    config = PreprocessingConfig(
        model_name_or_path=str(model), mode="text", text_field="text", max_length=8, num_proc=1, pack_sequences=True
    )
    args = prepare_dataset_tool.PrepareDatasetArguments(input=str(input_file), output=str(tmp_path / "bake"))
    captured = []
    resolve = ByteBPE.resolve

    def inspect(tokenizer, *, snapshot=None):
        assert (
            snapshot is not None
            and Tokenizer.from_buffer(snapshot).__getstate__() == tokenizer.backend_tokenizer.__getstate__()
        )
        captured.append(type(tokenizer))
        return resolve(tokenizer, snapshot=snapshot)

    monkeypatch.setattr(ByteBPE, "resolve", staticmethod(inspect))
    prepare_dataset_tool.run_dataset_preparation(args, config)
    assert captured == [Qwen2Tokenizer]


@pytest.mark.parametrize("trust", [True, False])
def test_remote_and_trusted_tokenizers_use_auto(tmp_path, monkeypatch, trust):
    _write_tokenizer(tmp_path)
    stock = AutoTokenizer.from_pretrained(tmp_path)
    calls = []

    def from_pretrained(path, **kwargs):
        calls.append((path, kwargs))
        return stock

    monkeypatch.setattr(prepare_dataset_tool.AutoTokenizer, "from_pretrained", from_pretrained)
    path = str(tmp_path) if trust else "public/model"
    config = PreprocessingConfig(model_name_or_path=path, mode="text", trust_remote_code=trust, num_proc=1)
    assert prepare_dataset_tool.load_tokenizer(config) is stock
    assert calls == [(path, {"trust_remote_code": trust})]
