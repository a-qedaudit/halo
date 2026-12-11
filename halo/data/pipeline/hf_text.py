"""Ordered Arrow batches of document IDs from the Hugging Face tokenizer backend."""

import copy
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from itertools import batched, islice

import pyarrow as pa

from halo.data.pipeline.byte_bpe import supports_standard_hf_encoding


def _encode_batch(texts, backend, eos, cap, rayon_batch_size):
    documents = [text for text in texts.to_pylist() if text]
    groups = batched(documents, rayon_batch_size) if rayon_batch_size else (documents,)
    rows = []
    for group in groups:
        for encoding in backend.encode_batch_fast(group, add_special_tokens=False):
            ids = encoding.ids if cap != 0 else []
            if cap is not None:
                del ids[cap:]
            if eos is not None:
                ids.append(eos)
            if ids:
                rows.append(ids)
    return pa.array(rows, type=pa.list_(pa.int32()))


def resolve_hf_batch_backend(tokenizer):
    """Return an HF backend configured for plain documents without changing the caller's tokenizer."""
    if not supports_standard_hf_encoding(tokenizer):
        return None
    backend = tokenizer.backend_tokenizer
    if (
        backend.truncation is None
        and backend.padding is None
        and backend.encode_special_tokens == tokenizer.split_special_tokens
    ):
        return backend
    try:
        backend = copy.copy(backend)
    except Exception as exc:
        # The binding cannot copy Python-defined components. Let the wrapper apply its own settings.
        if "cannot be serialized" in str(exc):
            return None
        raise
    backend.no_padding()
    backend.no_truncation()
    backend.encode_special_tokens = tokenizer.split_special_tokens
    return backend


def encode_hf_batches(batches, backend, eos, config, workers, pack, readers=0):
    """Tokenize with one read-only backend and at most the split's configured CPU workers."""
    cap = None
    if not config.pack_sequences:
        cap = config.max_length - int(eos is not None)
    elif pack and config.packing_strategy == "bfd":
        cap = config.max_length
    use_rayon = os.environ.get("TOKENIZERS_PARALLELISM", "true").lower() not in (
        "",
        "off",
        "false",
        "f",
        "no",
        "n",
        "0",
    )
    # Rayon parallelizes over documents. Its process-wide pool can already be larger than this split's budget.
    encode = partial(
        _encode_batch, backend=backend, eos=eos, cap=cap, rayon_batch_size=workers - readers if use_rayon else None
    )
    if use_rayon or workers == 1:
        with closing(batches(pool=None) if callable(batches) else batches) as stream:
            yield from map(encode, stream)
        return
    # Encoding and Parquet decoding share the other CPUs while the caller collects and packs rows.
    pool = ThreadPoolExecutor(max_workers=workers - 1)
    try:
        with closing(batches(pool=pool) if callable(batches) else batches) as stream:
            pending = deque(pool.submit(encode, piece) for piece in islice(stream, 2 * workers))
            for piece in stream:
                yield pending.popleft().result()
                pending.append(pool.submit(encode, piece))
            for result in pending:
                yield result.result()
    finally:
        pool.shutdown(cancel_futures=True)
