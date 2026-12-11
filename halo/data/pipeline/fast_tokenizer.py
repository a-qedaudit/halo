"""Construct a local BPE tokenizer once, retaining Transformers' wrapper and sidecar handling."""

from fnmatch import fnmatch
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoConfig, GemmaTokenizer, Qwen2Tokenizer, TokenizersBackend
from transformers.models.auto.tokenization_auto import (
    MODEL_IDS_TO_TOKENIZERS_BACKEND,
    TOKENIZER_MAPPING_NAMES,
    tokenizer_class_from_name,
)

try:
    import orjson
except ImportError:
    orjson = None


def build_local_bpe_snapshot(tokenizer):
    """Freeze the just-constructed local Qwen2 model before its private bake releases the wrapper."""
    if type(tokenizer) is not Qwen2Tokenizer:
        return None
    vocab, merges = tokenizer._vocab, tokenizer._merges
    # Duplicate pairs collapse to the last rank in Rust's model. Use its canonical serializer there.
    if len(set(merges)) != len(merges) or len(set(vocab.values())) != len(vocab):
        return None
    backend = tokenizer.backend_tokenizer
    model = backend.model
    components = {
        key: orjson.loads(component.__getstate__()) if (component := getattr(backend, key)) is not None else None
        for key in ("normalizer", "pre_tokenizer", "post_processor", "decoder")
    }
    settings = {
        key: getattr(model, key)
        for key in (
            "dropout",
            "unk_token",
            "continuing_subword_prefix",
            "end_of_word_suffix",
            "fuse_unk",
            "byte_fallback",
            "ignore_merges",
        )
    }
    if backend.padding or backend.truncation:
        return None
    return orjson.dumps(
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [
                {"id": index, **tok.__getstate__()} for index, tok in backend.get_added_tokens_decoder().items()
            ],
            **components,
            "model": {"type": "BPE", **settings, "vocab": vocab, "merges": merges},
        }
    )


def _local_wrapper(path, config):
    name = config.get("tokenizer_class")
    if name not in ("Qwen2Tokenizer", "GemmaTokenizer", "PreTrainedTokenizerFast", "TokenizersBackend"):
        return None
    if {
        "auto_map",
        "trust_remote_code",
        "fast_tokenizer_files",
        "init_inputs",
        "tokenizer_file",
        "tokenizer_object",
        "gguf_file",
        "model",
        "vocab",
        "merges",
        "post_processor",
        "tokenizer_padding",
        "tokenizer_truncation",
    } & config.keys():
        return None
    if any(fnmatch(str(path).lower(), pattern) for pattern in MODEL_IDS_TO_TOKENIZERS_BACKEND):
        return None
    if not (path / "config.json").is_file() or (path / "tekken.json").exists():
        return None
    try:
        model = AutoConfig.from_pretrained(path, trust_remote_code=False)
    except (ValueError, OSError):
        return None
    # A conflicting registration or checkpoint-specific dispatch belongs to AutoTokenizer.
    registered = TOKENIZER_MAPPING_NAMES.get(model.model_type)
    if getattr(model, "auto_map", None) or getattr(model, "model_name", None):
        return None
    target = tokenizer_class_from_name(name.removesuffix("Fast"))
    if target not in (TokenizersBackend, Qwen2Tokenizer, GemmaTokenizer):
        return None
    if registered is not None and registered.removesuffix("Fast") != target.__name__:
        return None
    return target


def _decoder_entries(entries):
    return {entry["id"]: {key: value for key, value in entry.items() if key != "id"} for entry in entries}


def load_local_bpe(directory):
    """Load a supported local BPE, or return None for ordinary AutoTokenizer dispatch."""
    path = Path(directory)
    sidecar = path / "tokenizer_config.json"
    source = path / "tokenizer.json"
    if orjson is None or not sidecar.is_file() or not source.is_file():
        return None
    try:
        config = orjson.loads(sidecar.read_bytes())
    except ValueError:
        return None
    if not isinstance(config, dict):
        return None
    # With a saved decoder the generic wrapper already loads its Rust tokenizer directly from disk.
    if config.get("tokenizer_class") in ("TokenizersBackend", "PreTrainedTokenizerFast") and (
        "added_tokens_decoder" in config
        or (path / "special_tokens_map.json").exists()
        or (path / "added_tokens.json").exists()
    ):
        return None
    target = _local_wrapper(path, config)
    if target is None:
        return None
    try:
        state = orjson.loads(source.read_bytes())
        model = state["model"]
        if model["type"] != "BPE" or not isinstance(model["vocab"], dict):
            return None
        added = state.pop("added_tokens")
        if len({entry["id"] for entry in added}) != len(added) or len({entry["content"] for entry in added}) != len(
            added
        ):
            return None
        if target is TokenizersBackend:
            return target.from_pretrained(directory, added_tokens_decoder=_decoder_entries(added))
        vocab = model.pop("vocab")
        pairs = model.pop("merges")
        merges = [tuple(pair.split(" ")) if isinstance(pair, str) else tuple(pair) for pair in pairs]
        # Parse the small graph through Rust, including its padding, truncation and post-processor.
        normalizer = state.get("normalizer") or {}
        if not isinstance(normalizer, dict):
            return None
        if any(item.get("type") == "Precompiled" for item in normalizer.get("normalizers", [normalizer])):
            return None
        graph = Tokenizer.from_buffer(
            orjson.dumps(state | {"added_tokens": [], "model": model | {"vocab": {}, "merges": []}})
        )
    except (KeyError, TypeError, ValueError):
        return None

    arguments = {
        "vocab": vocab,
        "merges": merges,
        "post_processor": graph.post_processor,
        "tokenizer_padding": graph.padding,
        "tokenizer_truncation": graph.truncation,
    }
    if graph.padding:
        arguments["_json_padding"] = graph.padding
    if graph.truncation:
        arguments["_json_truncation"] = graph.truncation

    class LocalFiles(target):
        @classmethod
        def convert_to_native_format(cls, **kwargs):
            kwargs.pop("tokenizer_file")
            return kwargs | arguments

        def __new__(cls, *args, **kwargs):
            return target(*args, **kwargs)

    kwargs = {}
    if (
        "added_tokens_decoder" not in config
        and not (path / "special_tokens_map.json").exists()
        and not (path / "added_tokens.json").exists()
    ):
        kwargs["added_tokens_decoder"] = _decoder_entries(added)
    try:
        wrapper = LocalFiles.from_pretrained(directory, **kwargs)
    except (ValueError, TypeError):
        return None
    finally:
        # Release constructor tables even if Python retains the temporary class until its next GC.
        arguments.clear()
    return wrapper
