"""Compare native Arrow encoding to HF with learned merges, modified ranks and raw-text edge cases."""

import json
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest
from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import byte_bpe, native_library
from halo.data.pipeline.byte_bpe import ByteBPE
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig

_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_CASES = (
    "  shouldn't—can't THEY'VE 'ſ 'RE 'ß ‘x’\r\n ",
    "a\x00b\x85\x1f",
    "tab\t  word\v\f",
    " \r  \n   ",
    "雪 猫 𝟠९𝟙٣",
    "👍🏽👩‍💻 🇦🇺",
    "E\u0301ÉÅ\u1100\u1161\u11a8",
    "a<end> xyz <EOS>\t HERE",
    "xHERE  HERE left HERE ",
    "a" * 2000,
    "aAbBaBBbaaaabaaabb",
    " abcde",
    "01234567890123456",
)


def _texts():
    rng = random.Random(1234)
    alphabet = "AaAbBbcde09  \r\n\t!'reSéſßⅧ🪶\x85 汉語\u0301\u1161"
    return [*_CASES, "", None, *("".join(rng.choices(alphabet, k=rng.randrange(80))) for _ in range(200))]


@pytest.fixture(scope="module", params=["byte", "prefix", "split", "three-digits"])
def tokenizer(request):
    backend = Tokenizer(models.BPE())
    if request.param in ("byte", "prefix"):
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=request.param == "prefix")
    else:
        pattern = _PATTERN if request.param == "split" else _PATTERN.replace(r"|\p{N}|", r"|\p{N}{1,3}|")
        backend.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
        backend.normalizer = normalizers.NFC()
    splitter = backend.pre_tokenizer
    # Learn merges across the eventual boundaries so a misplaced split changes ids.
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    trainer = trainers.BpeTrainer(vocab_size=650, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    backend.train_from_iterator([*_CASES, "aab abc abcde abcde ab", " lower   HIGH"], trainer=trainer)
    backend.pre_tokenizer = splitter
    # HF accepts arbitrary id order. Merge priority comes from the rank of a pair.
    state = json.loads(backend.to_str())
    vocab = state["model"]["vocab"]
    ids = list(vocab.values())
    random.Random(9238).shuffle(ids)
    state["model"]["vocab"] = dict(zip(vocab, ids, strict=True))
    backend = Tokenizer.from_str(json.dumps(state))
    backend.add_tokens([AddedToken("HERE", single_word=True, lstrip=True, rstrip=True)])
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<EOS>")


@pytest.fixture(scope="module")
def encoder(tokenizer):
    engine = ByteBPE.from_tokenizer(tokenizer)
    assert engine is not None
    return engine


@pytest.mark.parametrize(
    ("append_eos", "truncate", "cap"),
    [(True, False, 4), (False, False, 8), (True, True, 1), (False, True, 6), (True, True, 7)],
)
def test_arrow_matches_hf(encoder, tokenizer, append_eos, truncate, cap):
    texts = _texts()
    expected = []
    for text in texts:
        if not text:
            expected.append([])
            continue
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        if truncate:
            ids = ids[: cap - int(append_eos)]
        expected.append(ids + [tokenizer.eos_token_id] if append_eos else ids)
    for dtype in [pa.string(), pa.large_string()]:
        array = pa.array(["not in slice", *texts, "outside"], type=dtype).slice(1, len(texts))
        result = encoder.encode(array, max_length=cap, truncate=truncate, append_eos=append_eos, workers=2)
        assert result.type == pa.list_(pa.int32())
        assert result.to_pylist() == expected


def test_unsupported_wrapper_and_model_keep_their_encoder(tokenizer):
    class CustomCalls(PreTrainedTokenizerFast):
        def __call__(self, *args, **kwargs):
            return {"input_ids": [42]}

    class CustomConversion(PreTrainedTokenizerFast):
        def _convert_encoding(self, *args, **kwargs):
            data, encodings = super()._convert_encoding(*args, **kwargs)
            data["input_ids"] = [[13] for _ in encodings]
            return data, encodings

    converted = CustomConversion(tokenizer_object=tokenizer.backend_tokenizer)
    assert converted("hello")["input_ids"] == [13]
    assert ByteBPE.resolve(converted) == (None, byte_bpe.NativeRejection.WRAPPER)
    assert ByteBPE.from_tokenizer(CustomCalls(tokenizer_object=tokenizer.backend_tokenizer)) is None
    word_level = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"x": 0})))
    assert ByteBPE.resolve(word_level) == (None, byte_bpe.NativeRejection.MODEL)
    altered = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
    altered.normalizer = normalizers.NFKC()
    assert ByteBPE.resolve(PreTrainedTokenizerFast(tokenizer_object=altered)) == (
        None,
        byte_bpe.NativeRejection.NORMALIZER,
    )


def test_fallback_ignores_backend_padding_and_truncation(tokenizer):
    backend = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
    backend.enable_truncation(1)
    backend.enable_padding(length=6)
    wrapper = PreTrainedTokenizerFast(tokenizer_object=backend, split_special_tokens=True)
    encoder = ByteBPE.from_tokenizer(wrapper)
    assert encoder is not None
    texts = ["before <EOS> after", "   HERE  next", "E\u0301 hello"]
    actual = encoder.encode(pa.array(texts), max_length=12, truncate=False, append_eos=True, workers=1)
    assert actual.to_pylist() == [
        wrapper(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts
    ]


def test_python_pretokenizer_uses_wrapper(tokenizer):
    class SplitCharacters:
        def pre_tokenize(self, pretokenized):
            pretokenized.split(lambda i, text: [text[j : j + 1] for j in range(len(str(text)))])

    wrapper = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(tokenizer.backend_tokenizer.to_str()))
    wrapper.backend_tokenizer.pre_tokenizer = pre_tokenizers.PreTokenizer.custom(SplitCharacters())
    assert len(wrapper("cat", add_special_tokens=False)["input_ids"]) == 3
    assert ByteBPE.from_tokenizer(wrapper) is None


def test_unaligned_arrow_offsets(tokenizer, encoder):
    contents = b"hello world"
    positions = b"x" + np.array([0, 5, 11], dtype=np.int32).tobytes()
    data = pa.Array.from_buffers(pa.string(), 2, [None, pa.py_buffer(positions).slice(1), pa.py_buffer(contents)])
    actual = encoder.encode(data, max_length=10, truncate=False, append_eos=False, workers=2)
    assert actual.to_pylist() == [tokenizer(text, add_special_tokens=False)["input_ids"] for text in data.to_pylist()]


def test_concurrent_encodes_share_model(tokenizer, encoder):
    words = ["uncommonabc", "uncommonabcc", "é", "12345678", "ABCDEFGH", "abcdefgh"]
    inputs = [[" ".join(random.Random(100 * run + i).choices(words, k=8)) for i in range(289)] for run in range(4)]
    expected = [tokenizer(texts, add_special_tokens=False)["input_ids"] for texts in inputs]

    def encode(texts):
        return encoder.encode(pa.array(texts), max_length=128, truncate=False, append_eos=False, workers=2).to_pylist()

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(encode, inputs)) == expected


@pytest.mark.parametrize("duplicate", [False, True])
def test_reordered_model_settings_keep_hf_semantics(tokenizer, monkeypatch, duplicate):
    backend = tokenizer.backend_tokenizer
    state = json.loads(backend.__getstate__())
    if not duplicate:
        del state["model"]["ignore_merges"]
    serialized = json.dumps(state, ensure_ascii=False, separators=(",", ":")).encode()
    # A later serializer may append a setting and an array after the two large tables.
    serialized = serialized[:-2] + b',"ignore_merges":true,"extra":[]}}'
    monkeypatch.setattr(Tokenizer, "__getstate__", lambda _self: serialized)
    assert ByteBPE.from_tokenizer(tokenizer) is None


@pytest.mark.parametrize("sparse", [False, True])
def test_escaped_merge_spellings_and_sparse_ids(sparse):
    vocab = {symbol: i for i, symbol in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    quote, slash = '"', "\\"
    merges = [(quote, slash), (quote + slash, slash), (slash, quote)]
    for left, right in merges:
        vocab[left + right] = len(vocab)
    vocab[slash + quote] += int(sparse)
    backend = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    texts = [quote + slash * 2, slash + quote, quote + slash, slash * 2 + quote]
    expected = tokenizer(texts, add_special_tokens=False)["input_ids"]
    assert expected[:3] == [[vocab[text]] for text in texts[:3]]
    engine = ByteBPE.from_tokenizer(tokenizer)
    actual = engine.encode(pa.array(texts), max_length=32, truncate=False, append_eos=False, workers=1)
    assert actual.to_pylist() == expected


def test_known_tokens_respect_merge_rank_and_check_collisions():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {symbol: i for i, symbol in enumerate(alphabet)}
    merges = []

    def add(left, right):
        token = left + right
        if token not in vocab:
            vocab[token] = len(vocab)
            merges.append((left, right))

    # The first merge produces ab, making the later a+bcd rule unreachable for this piece.
    for left, right in [("a", "b"), ("b", "c"), ("bc", "d"), ("a", "bcd")]:
        add(left, right)
    # The prefix and suffix sampled by the word hash are identical.
    words = ["QRSTUVWXaKLMNOPqr", "QRSTUVWXbKLMNOPqr"]
    for word in words:
        for i in range(1, len(word)):
            add(word[:i], word[i])
    # Build a vocabulary large enough for the verified spelling table.
    other = [symbol for symbol in alphabet if ord(symbol) >= 128]
    for left in other[:32]:
        for right in other:
            add(left, right)
    assert len(merges) >= 4096
    backend = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    wrapper = PreTrainedTokenizerFast(tokenizer_object=backend)
    engine = ByteBPE.from_tokenizer(wrapper)

    # Exercise the raw-byte lookup at every eligible length, at row end and before another piece.
    prefixes = [words[0][:length] for length in range(3, 9)]
    texts = ["abcd", *words, *prefixes, *(prefix + "!!! more" for prefix in prefixes), "abcd. trailing"] * 80
    expected = wrapper(texts, add_special_tokens=False)["input_ids"]
    assert expected[0] == [vocab["ab"], vocab["c"], vocab["d"]]
    assert expected[1:3] == [[vocab[word]] for word in words]
    actual = engine.encode(pa.array(texts), max_length=8, truncate=False, append_eos=False, workers=2)
    assert actual.to_pylist() == expected


def test_parallel_slab_compaction(tokenizer, encoder):
    # These cache keys share their first and last eight bytes.
    shared = "uncommon" + "a" * 8
    words = [f"{shared}{middle}abcdefgh" for middle in ("a", "b", "ba", "ab")]
    choices = [
        None,
        "",
        *words,
        "<EOS>",
        "  HERE a   HERE <EOS>",
        "E\u0301Z\u0307",
        "A\ue321 punctuation\u0378 'ſ 'r雪 '愛",
        "a" * 49,
        "aaaaab" * 51,
        "a" * 4097,
        "a " * 1025 + "end",
    ]
    texts = random.Random(9403).choices(choices, k=657)
    reference = {
        text: tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in choices if text
    }
    array = pa.array(["outside", *texts, "outside"], type=pa.large_string()).slice(1, len(texts))
    for limit in (None, 7):
        result = encoder.encode(array, max_length=limit or 1, truncate=limit is not None, append_eos=True, workers=3)
        assert result.to_pylist() == [
            reference[text][: limit - 1 if limit else None] + [tokenizer.eos_token_id] if text else []
            for text in texts
        ]


@pytest.mark.parametrize("normalize_matches", [True, False])
def test_nfc_and_literal_added_tokens_stay_native(tokenizer, normalize_matches):
    state = json.loads(tokenizer.backend_tokenizer.to_str())
    state["added_tokens"] = []
    backend = Tokenizer.from_str(json.dumps(state))
    backend.normalizer = normalizers.NFC()
    backend.add_tokens([AddedToken("Á", normalized=normalize_matches), AddedToken("ÁB", normalized=normalize_matches)])
    wrapper = PreTrainedTokenizerFast(tokenizer_object=backend)
    engine = ByteBPE.from_tokenizer(wrapper)
    texts = ["A\u0301B", "leftÁBÁ right", "aE\u0301", "ÁÁB E\u0301", "A\u0301 and E\u0301"]
    expected = wrapper(texts, add_special_tokens=False)["input_ids"]
    for limit in (None, 1, 3):
        result = engine.encode(
            pa.array(texts), max_length=limit or 1, truncate=limit is not None, append_eos=False, workers=2
        )
        assert result.to_pylist() == [row[:limit] for row in expected]
    # A non-normalized literal created only by NFC can require HF's two-stage evaluation.
    if normalize_matches:
        assert "backend" not in vars(engine)


def test_nfc_across_ascii_boundaries(tokenizer):
    backend = Tokenizer.from_buffer(tokenizer.backend_tokenizer.__getstate__())
    backend.normalizer = normalizers.NFC()
    wrapper = PreTrainedTokenizerFast(tokenizer_object=backend)
    engine = ByteBPE.from_tokenizer(wrapper)
    boundary = "ordinary ASCII" * 6
    samples = ["A\u0301", "e\u0315\u0300", "\u1100\u1161\u11a8", "K", "\u0378", "\u0300" * 100, "a\u0327\u0301"]
    texts = [boundary + value + boundary + value for value in samples]
    actual = engine.encode(pa.array(texts), max_length=1024, truncate=False, append_eos=False, workers=2)
    assert actual.to_pylist() == wrapper(texts, add_special_tokens=False)["input_ids"]


def test_unsupported_split_skips_vocabulary_serialization(monkeypatch):
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    wrapper = PreTrainedTokenizerFast(tokenizer_object=backend)

    def unexpected(_):
        pytest.fail("An unsupported pre-tokenizer serialized its entire vocabulary")

    monkeypatch.setattr(Tokenizer, "__getstate__", unexpected)
    assert ByteBPE.resolve(wrapper) == (None, byte_bpe.NativeRejection.PATTERN)


def test_tokenizer_load_can_finish_while_native_build_runs(tmp_path, monkeypatch):
    started, release = Event(), Event()

    def compile_library():
        started.set()
        assert release.wait(10)
        return object()

    build = native_library.BackgroundBuild(compile_library)
    monkeypatch.setattr(byte_bpe, "native_library_build", build)
    monkeypatch.setattr(native_library, "native_library_build", build)
    monkeypatch.setattr(prepare_dataset_tool, "available_cpu_count", lambda: 2)
    (tmp_path / "merges.txt").touch()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"x": 0})))
    monkeypatch.setattr(prepare_dataset_tool.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", num_proc=2)
    with ThreadPoolExecutor(max_workers=1) as executor:
        loading = executor.submit(prepare_dataset_tool.load_tokenizer, config)
        try:
            assert started.wait(10)
            assert loading.result(timeout=5) is tokenizer
            assert not build.start().done()
        finally:
            release.set()
            byte_bpe.finish_byte_bpe_warmup()
    assert build.start().done()


def test_real_noexec_scratch_unlinks_mapped_library(tmp_path, monkeypatch):
    scratch = Path("/run/lock")
    if not scratch.is_dir() or not os.statvfs(scratch).f_flag & os.ST_NOEXEC:
        pytest.skip("needs an ST_NOEXEC mount at /run/lock")
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setenv("HALO_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(
        native_library, "native_library_build", native_library.BackgroundBuild(native_library._compile)
    )
    assert native_library.native_library_status().state == "uninitialized"
    mapped = Path(native_library.load_native_library()._name)
    assert native_library.native_library_status().state == "ready"
    assert mapped.parent.parent == tmp_path
    assert f"{mapped} (deleted)" in Path("/proc/self/maps").read_text()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("allowed", ["TMPDIR", "HALO_DATA_ROOT", "HOME/.cache", "HOME"])
def test_load_on_executable_scratch_and_unlink(tmp_path, monkeypatch, allowed):
    for key in ("TMPDIR", "HALO_DATA_ROOT", "XDG_CACHE_HOME", "HOME", "HF_DATASETS_CACHE"):
        monkeypatch.setenv(key, str(tmp_path / key))
    selected = tmp_path / allowed
    visited = []

    def flags(path):
        visited.append(Path(path))
        return SimpleNamespace(f_flag=0 if Path(path) == selected else os.ST_NOEXEC)

    monkeypatch.setattr(os, "statvfs", flags)
    monkeypatch.setattr(native_library.native_library_build, "_future", None)
    library = native_library.load_native_library()
    mapped = Path(library._name)
    assert mapped.parent.parent == selected
    priority = ["TMPDIR", "HALO_DATA_ROOT", "XDG_CACHE_HOME", "HOME/.cache", "HOME"]
    assert visited == [tmp_path / key for key in priority[: priority.index(allowed) + 1]]
    assert not mapped.parent.exists()
    assert f"{mapped} (deleted)" in Path("/proc/self/maps").read_text()


def test_native_graph_raises_without_executable_scratch(tmp_path, monkeypatch):
    for key in ("TMPDIR", "HALO_DATA_ROOT", "XDG_CACHE_HOME", "HOME", "HF_DATASETS_CACHE"):
        monkeypatch.setenv(key, str(tmp_path / key))
    monkeypatch.setattr(os, "statvfs", lambda path: SimpleNamespace(f_flag=os.ST_NOEXEC))
    vocab = {symbol: i for i, symbol in enumerate(pre_tokenizers.ByteLevel.alphabet())}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel()
    wrapper = PreTrainedTokenizerFast(tokenizer_object=backend)
    monkeypatch.setattr(native_library.native_library_build, "_future", None)
    assert native_library.supports_native_library()
    with pytest.raises(PermissionError, match="TMPDIR"):
        ByteBPE.from_tokenizer(wrapper)


def test_missing_compiler_is_cached_and_explained(monkeypatch):
    calls = []

    def missing(name):
        calls.append(name)

    monkeypatch.setattr(native_library.native_library_build, "_future", None)
    monkeypatch.setattr(native_library.shutil, "which", missing)
    native_library._compiler.cache_clear()
    try:
        status = native_library.native_library_status()
        assert status.state == "unavailable" and "gcc" in status.reason
        wrapper = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.BPE()))
        assert ByteBPE.resolve(wrapper) == (None, byte_bpe.NativeRejection.NATIVE)
        assert calls == ["gcc"]
    finally:
        native_library._compiler.cache_clear()


@pytest.mark.parametrize("stage", ["compile", "load"])
def test_native_loader_propagates_warmup_errors(tmp_path, monkeypatch, stage):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(native_library.native_library_build, "_future", None)
    if stage == "compile":
        error = subprocess.CalledProcessError(1, "gcc")
        target, name = subprocess, "run"
    else:
        error = OSError("could not map library")
        target, name = native_library.ctypes, "CDLL"

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(target, name, fail)
    with ThreadPoolExecutor(max_workers=1) as compiler:
        native_library.warm_native_library(compiler)
    with pytest.raises(type(error)) as raised:
        native_library.load_native_library()
    assert raised.value is error
    assert native_library.native_library_status() == native_library.NativeAvailability("unavailable", str(error))
    assert native_library.supports_native_library()
    assert not list(tmp_path.iterdir())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
