"""Arrow binding for deterministic ByteLevel BPE on raw-text documents."""

from __future__ import annotations

import ctypes
import json
import os
import re
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from enum import StrEnum
from functools import cached_property, partial
from operator import add, itemgetter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import regex
from tokenizers import Regex, Tokenizer, decoders, models, normalizers
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from halo.data.pipeline.native_library import (
    BackgroundBuild,
    load_native_library,
    native_library_build,
    supports_native_library,
    warm_native_library,
)

try:
    from orjson import loads as _load_json
except ImportError:
    from json import loads as _load_json

_INT32_MAX = np.iinfo(np.int32).max
# NFC can compose a following mark with the last ASCII starter. Keep that starter in the next span.
_NFC_ASCII_RUN = re.compile(r"([\x00-\x7f]{32,})(?=[\x00-\x7f])")
_HF_ENCODING_METHODS = (
    "__call__",
    "_get_padding_truncation_strategies",
    "_encode_plus",
    "set_truncation_and_padding",
    "_convert_encoding",
    "_eventual_warn_about_too_long_sequence",
)
_GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
_LETTERS = r"[^\r\n\p{L}\p{N}]?\p{L}+"
_PUNCTUATION = r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_CONTRACTIONS = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)", r"'(?i:[sdmt]|ll|ve|re)")
_SPLITS = {
    "|".join((contractions, _LETTERS, numbers, _PUNCTUATION)): pattern
    for contractions in _CONTRACTIONS
    for numbers, pattern in ((r"\p{N}", 1), (r"\p{N}{1,3}", 2))
}


def supports_standard_hf_encoding(tokenizer) -> bool:
    """Whether single-sequence IDs follow the unmodified fast-tokenizer wrapper methods."""
    return (
        issubclass(type(tokenizer), TokenizersBackend)
        and not hasattr(tokenizer, "_switch_to_input_mode")
        and type(tokenizer.backend_tokenizer) is Tokenizer
        and tokenizer.backend_tokenizer is tokenizer._tokenizer
        and all(
            getattr(getattr(tokenizer, method), "__func__", None) is getattr(TokenizersBackend, method)
            for method in _HF_ENCODING_METHODS
        )
    )


def _split_pattern(pre: dict | None) -> tuple[int, bool] | None:
    if not pre:
        return None
    if pre["type"] == "ByteLevel" and pre.get("use_regex", True):
        return 0, pre.get("add_prefix_space", True)
    steps = pre.get("pretokenizers", [])
    if pre["type"] != "Sequence" or len(steps) != 2:
        return None
    split, byte = steps
    if (
        split["type"] != "Split"
        or split["behavior"] != "Isolated"
        or split["invert"]
        or byte["type"] != "ByteLevel"
        or byte.get("use_regex", True)
        or byte.get("add_prefix_space", True)
    ):
        return None
    pattern = split["pattern"].get("Regex")
    if pattern == _GPT2:
        return 0, False
    if pattern in _SPLITS:
        return _SPLITS[pattern], False
    return None


def _single_sequence_ids(processor: dict | None) -> bool:
    # For a single sequence with add_special_tokens=False, these processors preserve every id.
    if processor is None or processor["type"] in ("ByteLevel", "BertProcessing", "RobertaProcessing"):
        return True
    if processor["type"] == "Sequence":
        return all(_single_sequence_ids(step) for step in processor["processors"])
    if processor["type"] == "TemplateProcessing":
        sequence = [step for step in processor["single"] if "SpecialToken" not in step]
        return len(sequence) == 1 and sequence[0].get("Sequence", {}).get("id") == "A"
    return False


def _byte_alphabet() -> list[str]:
    alphabet = []
    extra = 256
    for byte in range(256):
        if 33 <= byte <= 126 or 161 <= byte <= 172 or byte >= 174:
            alphabet.append(chr(byte))
        else:
            alphabet.append(chr(extra))
            extra += 1
    return alphabet


def _bpe_tables(model: dict):
    vocab = model["vocab"]
    if not vocab or max(vocab.values()) > _INT32_MAX or len(set(vocab.values())) != len(vocab):
        return None
    try:
        byte_ids = np.asarray([vocab[symbol] for symbol in _byte_alphabet()], dtype=np.int32)
        pairs = model["merges"]
        if pairs and isinstance(pairs[0], str):
            pairs = [pair.split(" ") for pair in pairs]
        left, right = itemgetter(0), itemgetter(1)
        columns = (map(left, pairs), map(right, pairs), map(add, map(left, pairs), map(right, pairs)))
        merges = np.empty((len(pairs), 3), dtype=np.int32)
        for column, symbols in enumerate(columns):
            merges[:, column] = np.fromiter(map(vocab.__getitem__, symbols), dtype=np.int32, count=len(pairs))
    except (KeyError, ValueError):
        return None
    return byte_ids, merges


def _model_metadata(serialized: bytes):
    # Rust emits compact JSON. Parse the BPE settings without materializing the two large tables.
    vocab_key = b',"vocab":{'
    merges_key = b'},"merges":['
    vocab = serialized.find(vocab_key)
    if vocab >= 0 and serialized.endswith(b"]}}"):
        pairs = serialized.find(merges_key, vocab + len(vocab_key))
        if pairs >= 0:
            try:
                state = _load_json(serialized[:vocab] + b',"vocab":null}}')
            except ValueError:
                pass
            else:
                model = state.get("model", {})
                if (
                    isinstance(model, dict)
                    and {"added_tokens", "normalizer", "pre_tokenizer", "post_processor"} <= state.keys()
                    and {"type", "dropout", "ignore_merges", "end_of_word_suffix", "continuing_subword_prefix"}
                    <= model.keys()
                    and model.get("vocab", False) is None
                ):
                    return state, (vocab + len(vocab_key), pairs, pairs + len(merges_key), len(serialized) - 3)
    return _load_json(serialized), None


def _serialized_tables(backend, serialized, spans, library):
    start, end = spans[2:]
    count = serialized.count(b'"],["', start, end) + (end > start)
    size = backend.get_vocab_size(with_added_tokens=False)
    if count > _INT32_MAX or not 0 < size <= _INT32_MAX:
        return None
    alphabet = json.dumps(_byte_alphabet(), ensure_ascii=False, separators=(",", ":"))[1:-1].encode("utf-8")
    byte_ids = np.empty(256, dtype=np.int32)
    merges = np.empty((count, 3), dtype=np.int32)
    status = library.bpe_read_tables(
        serialized, *spans, size, count, merges.ctypes.data, alphabet, len(alphabet), byte_ids.ctypes.data
    )
    if status < 0:
        raise MemoryError("Could not allocate the ByteLevel BPE vocabulary table.")
    return (byte_ids, merges) if status else None


def _ranges(text):
    for run in text.split("\0"):
        if run:
            yield slice(ord(run[0]), ord(run[-1]) + 1)


def _marked_ranges(text, exclude):
    return _ranges(decoders.Replace(Regex(exclude), "\0").decode([text]))


def _character_classes() -> np.ndarray:
    # Keep unassigned scalars on the normalizer path even when its Unicode version differs from Oniguruma's.
    classes = np.full(0x110000, 0x80, dtype=np.uint8)
    scalars = "\0".join(
        np.arange(start, stop, dtype="<u4").tobytes().decode("utf-32-le")
        for start, stop in ((128, 0xD800), (0xE000, 0x110000))
    )
    assigned = decoders.Replace(Regex(r"[\p{Cn}\p{Co}]+"), "\0").decode([scalars])
    for span in _ranges(assigned):
        classes[span] = 0x40
    for span in _marked_ranges(assigned, r"(?i:ll|ve|re|[sdtmrvle])"):
        classes[span] = 0
    for category, exclude in enumerate((r"[^\p{L}]+", r"[^\p{N}]+", r"\S+"), 1):
        for span in _marked_ranges(assigned, exclude):
            classes[span] |= category

    # A mark can reorder. Across a scalar boundary, NFC can compose only with a trailing unit
    # of a canonical decomposition. NUL separates scalars while the tokenizer derives each NFD.
    for span in _marked_ranges(assigned, r"\P{M}+"):
        classes[span] |= 0x80
    scalars = assigned.replace("\0", "")
    parts = normalizers.NFD().normalize_str("\0".join(scalars)).split("\0")
    decomposed = {char: nfd for char, nfd in zip(scalars, parts, strict=True) if char != nfd}
    trailing = {unit for nfd in decomposed.values() for unit in nfd[1:]}
    for unit in trailing:
        classes[ord(unit)] |= 0x80
    composed = normalizers.NFC().normalize_str("\0".join(decomposed)).split("\0")
    for (char, nfd), nfc in zip(decomposed.items(), composed, strict=True):
        if nfd[0] in trailing or nfc != char:
            classes[ord(char)] |= 0x80
    classes.flags.writeable = False
    return classes


_class_build = BackgroundBuild(_character_classes)


def warm_byte_bpe() -> None:
    """Overlap the native build and Unicode classification with loading a local tokenizer."""
    warm_native_library()
    _class_build.start()


def finish_byte_bpe_warmup() -> None:
    """Join speculative work even when this split needs a different encoder."""
    native_library_build.join()
    _class_build.join()


def _library() -> ctypes.CDLL:
    library = load_native_library()
    ptr, integer = ctypes.c_void_p, ctypes.c_int32
    text, size = ctypes.c_char_p, ctypes.c_size_t
    library.bpe_read_tables.argtypes = [text, size, size, size, size, integer, integer, ptr, text, size, ptr]
    library.bpe_read_tables.restype = integer
    library.bpe_create.argtypes = [ptr, ptr, integer, integer, ptr, ptr, integer, integer, ptr]
    library.bpe_create.restype = ptr
    library.bpe_free.argtypes = [ptr]
    library.bpe_free.restype = None
    library.bpe_encode.argtypes = [ptr, ptr, ptr, integer, integer, integer, integer, integer, ptr, ptr, integer]
    library.bpe_encode.restype = ptr
    library.bpe_batch_free.argtypes = [ptr]
    library.bpe_batch_free.restype = None
    library.bpe_compact.argtypes = [ptr, ptr, integer, ptr, ptr, integer]
    library.bpe_compact.restype = integer
    return library


class TokenSpans:
    """Nonempty encoded documents whose source buffers stay live while the packer reads them."""

    def __init__(self, pointers, lengths, exceptional, buffers):
        accepted = lengths > 0
        if not accepted.all():
            pointers, lengths = pointers[accepted], lengths[accepted]
        self.pointers = pointers
        self.lengths = lengths
        self._exceptional = exceptional
        weakref.finalize(self, buffers.pop_all().close)

    def __len__(self):
        return len(self.lengths)


class NativeRejection(StrEnum):
    WRAPPER = "wrapper override"
    NATIVE = "native unavailable"
    MODEL = "model setting"
    NORMALIZER = "normalization semantics"
    PATTERN = "unsupported pre-tokenizer pattern"
    PROCESSOR = "post-processor changes single-sequence IDs"


class ByteBPE:
    """An immutable merge table for the native encoder, with an HF backend for exceptional rows."""

    def __init__(self, library, model, snapshot, split_special, eos_id, nfc, added):
        self.library = library
        self.model = model
        self.snapshot = snapshot
        self.split_special = split_special
        self.eos_id = eos_id
        self.normalizer = normalizers.NFC() if nfc else None
        weakref.finalize(self, library.bpe_free, model)
        self.added_ids = {}
        self.normalize_added = False
        # Leftmost-longest literal matching is sufficient for a single added-token stage.
        if (
            added
            and not split_special
            and len({t["normalized"] for t in added}) == 1
            and not any(t["single_word"] or t["lstrip"] or t["rstrip"] for t in added)
        ):
            self.added_ids = {t["content"]: t["id"] for t in added}
            self.normalize_added = added[0]["normalized"] and nfc

    @classmethod
    def from_tokenizer(cls, tokenizer) -> ByteBPE | None:
        """Return None when the wrapper or serialized tokenizer needs its own encoding semantics."""
        return cls.resolve(tokenizer)[0]

    @classmethod
    def resolve(cls, tokenizer, *, snapshot: bytes | None = None) -> tuple[ByteBPE | None, NativeRejection | None]:
        """Build an encoder or identify the graph component requiring HF semantics."""
        if not supports_standard_hf_encoding(tokenizer):
            return None, NativeRejection.WRAPPER
        if not supports_native_library():
            return None, NativeRejection.NATIVE
        backend = tokenizer.backend_tokenizer
        normalizer = backend.normalizer
        pre = backend.pre_tokenizer
        if not isinstance(backend.model, models.BPE):
            return None, NativeRejection.MODEL
        if normalizer is not None and not isinstance(normalizer, normalizers.NFC):
            return None, NativeRejection.NORMALIZER
        if pre is None:
            return None, NativeRejection.PATTERN
        try:
            # Inspect the small pre-tokenizer graph before serializing the vocabulary and merge table.
            pattern = _split_pattern(_load_json(pre.__getstate__()))
            if pattern is None:
                return None, NativeRejection.PATTERN
            serialized = backend.__getstate__() if snapshot is None else snapshot
        except Exception as exc:
            # The tokenizers binding uses a plain Exception for a custom Python preprocessing step.
            if "cannot be serialized" in str(exc):
                return None, NativeRejection.PATTERN
            raise
        state, spans = _model_metadata(serialized)
        normalizer = state["normalizer"]
        pattern = _split_pattern(state["pre_tokenizer"])
        bpe = state["model"]
        if pattern is None:
            return None, NativeRejection.PATTERN
        if normalizer not in (None, {"type": "NFC"}):
            return None, NativeRejection.NORMALIZER
        if not _single_sequence_ids(state["post_processor"]):
            return None, NativeRejection.PROCESSOR
        if (
            bpe["type"] != "BPE"
            or bpe.get("dropout") is not None
            or bpe.get("ignore_merges")
            or bpe.get("end_of_word_suffix")
            or bpe.get("continuing_subword_prefix")
        ):
            return None, NativeRejection.MODEL
        # A normalized added token can match a spelling different from its literal entry.
        if normalizer and any(
            t["normalized"] and backend.normalizer.normalize_str(t["content"]) != t["content"]
            for t in state["added_tokens"]
        ):
            return None, NativeRejection.NORMALIZER
        if any(not t["content"] or t["id"] > _INT32_MAX for t in state["added_tokens"]):
            return None, NativeRejection.MODEL
        library = _library()
        tables = _serialized_tables(backend, serialized, spans, library) if spans is not None else None
        if tables is None:
            if spans is not None:
                full_state = _load_json(serialized)
                bpe = full_state["model"]
                # The compact reader declined this layout. An uninspected setting after the
                # tables can change encoding, so only reuse the eligibility check on an exact match.
                full_state["model"] = {key: value for key, value in bpe.items() if key not in ("vocab", "merges")}
                full_state["model"]["vocab"] = None
                if full_state != state:
                    return None, NativeRejection.MODEL
            if len(bpe["merges"]) > _INT32_MAX or (tables := _bpe_tables(bpe)) is None:
                return None, NativeRejection.MODEL
        classes = _class_build.result()
        byte_ids, merges = tables
        kind, prefix_space = pattern
        names = [t["content"].encode("utf-8") for t in state["added_tokens"]]
        if sum(map(len, names)) > _INT32_MAX:
            return None, NativeRejection.MODEL
        offsets = np.empty(len(names) + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(list(map(len, names)), dtype=np.int32, out=offsets[1:])
        model = library.bpe_create(
            byte_ids.ctypes.data,
            merges.ctypes.data,
            len(merges),
            kind,
            b"".join(names),
            offsets.ctypes.data,
            len(names),
            prefix_space,
            classes.ctypes.data,
        )
        if not model:
            raise MemoryError("Could not allocate the ByteLevel BPE merge table.")
        return cls(
            library,
            model,
            serialized,
            tokenizer.split_special_tokens,
            tokenizer.eos_token_id,
            normalizer is not None,
            state["added_tokens"],
        ), None

    @cached_property
    def added_pattern(self):
        return regex.compile("|".join(regex.escape(t) for t in sorted(self.added_ids, key=len, reverse=True)))

    @cached_property
    def backend(self):
        # Keep exceptional rows independent of later mutations to the caller's tokenizer.
        backend = Tokenizer.from_buffer(self.snapshot)
        backend.no_padding()
        backend.no_truncation()
        backend.encode_special_tokens = self.split_special
        return backend

    def encode(self, array, *, max_length: int, truncate: bool, append_eos: bool, workers: int) -> pa.ListArray:
        """Encode one Arrow string array. Empty and null documents have no output ids."""
        array, cap, eos, workers = self._encoding_args(array, max_length, truncate, append_eos, workers)
        if not len(array):
            return pa.array([], type=pa.list_(pa.int32()))
        return self._encode(array, cap, eos, workers, split_added=True)

    def encode_spans(self, array, *, max_length: int, truncate: bool, append_eos: bool, workers: int) -> TokenSpans:
        """Retain the native slabs so a packer can copy each accepted row straight to its final position."""
        array, cap, eos, workers = self._encoding_args(array, max_length, truncate, append_eos, workers)
        with ExitStack() as buffers:
            if len(array):
                pointers, lengths, exceptional = self._row_spans(array, cap, eos, workers, True, buffers)
            else:
                pointers, lengths, exceptional = np.empty(0, dtype=np.uintp), np.empty(0, dtype=np.int32), None
            return TokenSpans(pointers, lengths, exceptional, buffers)

    def _encoding_args(self, array, max_length, truncate, append_eos, workers):
        if not (pa.types.is_string(array.type) or pa.types.is_large_string(array.type)):
            raise TypeError(f"ByteBPE expects Arrow strings, got {array.type}.")
        if not len(array):
            return array, 0, -1, 1
        if len(array) > _INT32_MAX:
            raise OverflowError("Native BPE supports at most 2^31 - 1 rows per batch.")
        if array.null_count:
            array = pc.fill_null(array, "")
        eos = self.eos_id if append_eos and self.eos_id is not None else -1
        if truncate and max_length <= 0:
            raise ValueError("ByteBPE truncation requires a positive max_length.")
        cap = min(max_length - (eos >= 0), _INT32_MAX) if truncate else -1
        workers = max(1, min(len(array), workers, len(os.sched_getaffinity(0))))
        return array, cap, eos, workers

    def _normalize_nfc(self, text):
        return "".join(
            part if part.isascii() else self.normalizer.normalize_str(part) for part in _NFC_ASCII_RUN.split(text)
        )

    def _row_spans(self, array, cap, eos, workers, split_added, buffers):
        row_ptrs, lengths = self._native(array, cap, eos, workers, buffers, normalized=self.normalizer is None)
        retry = np.flatnonzero(lengths == -2)
        if retry.size:
            texts = array.take(retry).to_pylist()
            normalized = pa.array(map(self._normalize_nfc, texts), type=array.type)
            row_ptrs[retry], lengths[retry] = self._native(normalized, cap, eos, workers, buffers, normalized=True)
        exceptional = None
        exceptions = np.flatnonzero(lengths < 0)
        if exceptions.size:
            exceptional = self._fallback(
                array.take(exceptions).to_pylist(), lengths[exceptions], cap, eos, workers, split_added
            )
            positions = exceptional.offsets.to_numpy()
            lengths[exceptions] = np.diff(positions)
            row_ptrs[exceptions] = exceptional.values.buffers()[1].address + positions[:-1].astype(np.uintp) * 4
        return row_ptrs, lengths, exceptional

    def _encode(self, array, cap, eos, workers, split_added):
        with ExitStack() as buffers:
            row_ptrs, lengths, _exceptional = self._row_spans(array, cap, eos, workers, split_added, buffers)
            count = lengths.sum(dtype=np.int64)
            if count > _INT32_MAX:
                raise OverflowError("Encoded batch exceeds Arrow ListArray's capacity. Use a smaller batch.")
            out = np.empty(count, dtype=np.int32)
            out_offsets = np.empty(len(array) + 1, dtype=np.int32)
            status = self.library.bpe_compact(
                row_ptrs.ctypes.data,
                lengths.ctypes.data,
                len(array),
                out_offsets.ctypes.data,
                out.ctypes.data,
                workers,
            )
            if status:
                raise RuntimeError(f"Native BPE compaction failed (status {status}).")
        return pa.ListArray.from_arrays(out_offsets, out)

    def _native(self, array, cap, eos, workers, buffers, normalized):
        _, offsets_buffer, text = array.buffers()
        width = 8 if pa.types.is_large_string(array.type) else 4
        offsets = np.require(
            np.frombuffer(offsets_buffer, f"i{width}", len(array) + 1, array.offset * width), requirements="A"
        )
        row_ptrs = np.empty(len(array), dtype=np.uintp)
        lengths = np.empty(len(array), dtype=np.int32)
        slabs = self.library.bpe_encode(
            self.model,
            text.address,
            offsets.ctypes.data,
            width,
            len(array),
            cap,
            eos,
            workers,
            row_ptrs.ctypes.data,
            lengths.ctypes.data,
            normalized,
        )
        if not slabs:
            raise RuntimeError("Native BPE could not allocate output slabs or start its workers.")
        buffers.callback(self.library.bpe_batch_free, slabs)
        return row_ptrs, lengths

    def _fallback(self, texts, reasons, cap, eos, workers, split_added):
        output = [None] * len(texts)
        if split_added and self.added_ids:
            rows = np.flatnonzero(reasons == -3)
            if rows.size:
                self._encode_added(texts, rows, output, cap, workers)
        remaining = [i for i, row in enumerate(output) if row is None]
        if remaining:
            encode = partial(self.backend.encode, add_special_tokens=False)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i, encoding in zip(remaining, pool.map(encode, (texts[i] for i in remaining)), strict=True):
                    output[i] = encoding.ids
        for ids in output:
            if cap >= 0:
                del ids[cap:]
            if eos >= 0:
                ids.append(eos)
        return pa.array(output, type=pa.list_(pa.int32()))

    def _encode_added(self, texts, rows, output, cap, workers):
        segments = []
        plans = {}
        for row in rows:
            text = self._normalize_nfc(texts[row]) if self.normalize_added else texts[row]
            plan, start = [], 0
            for match in self.added_pattern.finditer(text):
                if start < match.start():
                    plan.append(~len(segments))
                    segments.append(text[start : match.start()])
                plan.append(self.added_ids[match[0]])
                start = match.end()
            if not plan:
                continue
            if start < len(text):
                plan.append(~len(segments))
                segments.append(text[start:])
            plans[row] = plan
        encoded = (
            self._encode(pa.array(segments, type=pa.large_string()), cap, -1, workers, split_added=False).to_pylist()
            if segments
            else []
        )
        for row, plan in plans.items():
            ids = []
            for entry in plan:
                if entry < 0:
                    ids.extend(encoded[~entry])
                else:
                    ids.append(entry)
                if cap >= 0 and len(ids) >= cap:
                    break
            output[row] = ids
