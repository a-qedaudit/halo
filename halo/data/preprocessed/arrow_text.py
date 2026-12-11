"""In-memory Arrow batches for single-process raw text preparation."""

import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from itertools import chain

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets.fingerprint import get_temporary_cache_files_directory

from halo.data.pipeline.arrow_batches import dataset_from_tables
from halo.data.pipeline.arrow_packing import pack_token_rows, pack_token_spans
from halo.data.pipeline.byte_bpe import ByteBPE, TokenSpans
from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS, resolve_map_num_proc, run_load_rank_first
from halo.data.pipeline.hf_text import encode_hf_batches, resolve_hf_batch_backend
from halo.data.pipeline.native_library import supports_native_library
from halo.data.sources.parquet_split import ParquetSplit, supports_plain_text
from halo.data.sources.parquet_virtual import DEFAULT_GROUP_BYTES
from halo.hardware import available_cpu_count
from halo.runtime.ranks import launcher_global_world_size

logger = logging.getLogger(__name__)

_MAX_TEXT_BATCH_BYTES = 64 << 20
# Rust keeps full Encoding objects until their IDs have been copied into Arrow.
_HF_BATCH_BYTES = 256 << 10
_HF_BATCH_ROWS = 64


def _bounded_chunks(column, max_bytes=_MAX_TEXT_BATCH_BYTES, max_rows=None):
    for chunk in column.iterchunks():
        if chunk.nbytes <= max_bytes and (max_rows is None or len(chunk) <= max_rows):
            if len(chunk):
                yield chunk
            continue
        dtype = np.int32 if pa.types.is_string(chunk.type) else np.int64
        offsets = np.frombuffer(chunk.buffers()[1], dtype=dtype)[chunk.offset : chunk.offset + len(chunk) + 1]
        start = 0
        while start < len(chunk):
            last = int(np.searchsorted(offsets, int(offsets[start]) + max_bytes, side="right")) - 1
            end = max(start + 1, last)
            if max_rows is not None:
                end = min(end, start + max_rows)
            yield chunk.slice(start, end - start)
            start = end


def _text_batches(column):
    # Group small in-memory Arrow chunks before starting native encoder workers.
    pending = []
    size = 0
    for chunk in _bounded_chunks(column):
        if pending and size + chunk.nbytes > _MAX_TEXT_BATCH_BYTES:
            yield pending[0] if len(pending) == 1 else pa.concat_arrays(pending)
            pending = []
            size = 0
        pending.append(chunk)
        size += chunk.nbytes
    if pending:
        yield pending[0] if len(pending) == 1 else pa.concat_arrays(pending)


def _source_batches(dataset, field, *, native, plans=None, readers=1, pool=None):
    if dataset._indices is not None:
        # The public iterator applies a selection or shuffle before handing us its Arrow buffers.
        tables = dataset.with_format("arrow", columns=[field]).iter(batch_size=1024)
    elif isinstance(dataset, ParquetSplit) and dataset.deferred:
        tables = dataset.iter_tables(column=field, plans=plans, workers=readers, pool=pool)
    elif native:
        yield from _text_batches(dataset.data.column(field))
        return
    else:
        tables = (dataset.data,)
    for table in tables:
        column = table.column(field)
        if native:
            yield from _bounded_chunks(column)
        else:
            yield from _bounded_chunks(column, _HF_BATCH_BYTES, _HF_BATCH_ROWS)


def _prefetch(batches):
    # Hold one result ahead of the consumer. Join the producer before closing its generator.
    try:
        with ThreadPoolExecutor(max_workers=1) as reader:
            pending = reader.submit(next, batches, None)
            while (chunk := pending.result()) is not None:
                pending = reader.submit(next, batches, None)
                yield chunk
    finally:
        if close := getattr(batches, "close", None):
            close()


def _encode_column(batches, encoder, config, workers, pack):
    # BFD drops every ID after the cap. One extra slot lets the ordinary truncation
    # rule append EOS without replacing the document's last retained token.
    crop = pack and config.pack_sequences and config.packing_strategy == "bfd"
    encode = encoder.encode_spans if crop else encoder.encode
    with closing(batches):
        for chunk in batches:
            tokens = encode(
                chunk,
                max_length=config.max_length + int(crop),
                truncate=crop or not config.pack_sequences,
                append_eos=config.append_eos,
                workers=workers,
            )
            if not crop:
                lengths = pc.list_value_length(tokens)
                if pc.min(lengths).as_py() == 0:
                    tokens = tokens.filter(pc.greater(lengths, 0))
            yield tokens


def encode_text_split(dataset, tokenizer, config, split_name, pack, *, tokenizer_snapshot: bytes | None = None):
    """Yield accepted token rows in source order when the input and tokenizer support direct buffer access."""
    format_options = dataset.format
    if (
        config.mode != "text"
        or config.tokenizer_backend != "hf"
        or config.max_length < 1
        or config.train_on_completions_only
        or launcher_global_world_size() != 1
        or not len(dataset)
        or format_options["type"] is not None
        # Dataset.format expands the default to all columns, losing the explicit column selection.
        or dataset._format_columns is not None
        or format_options["format_kwargs"]
        or format_options["output_all_columns"]
        or not supports_plain_text(dataset.features, config.text_field)
    ):
        return None
    workers = max(1, min(available_cpu_count(), resolve_map_num_proc(config.num_proc)))
    streaming = isinstance(dataset, ParquetSplit) and dataset.deferred
    if pack and not supports_native_library():
        return None
    encoder, rejection = ByteBPE.resolve(tokenizer, snapshot=tokenizer_snapshot)
    plans = None
    readers = 0
    if streaming and workers >= 4 and dataset._indices is None:
        max_readers = min(8, max(1, workers // 8))
        # Native workers encode entire groups. Larger groups amortize their per-batch setup.
        target_bytes = 2 * DEFAULT_GROUP_BYTES if encoder is not None else DEFAULT_GROUP_BYTES
        plans, readers = dataset.plan_column(config.text_field, max_readers, target_bytes=target_bytes)
    source = partial(
        _source_batches, dataset, config.text_field, native=encoder is not None, plans=plans, readers=readers
    )
    if encoder is None:
        backend = resolve_hf_batch_backend(tokenizer)
        if backend is None:
            return None
        logger.info(
            "Encoding the %s split with %s in Arrow batches (%s).", split_name, type(tokenizer).__name__, rejection
        )
        return encode_hf_batches(
            source, backend, tokenizer.eos_token_id if config.append_eos else None, config, workers, pack, readers
        )
    batches = source()
    workers -= readers
    if streaming and not readers and workers > 1:
        batches = _prefetch(batches)
        workers -= 1
    if streaming and pack and workers > 1:
        # Leave a CPU for the caller to pack and write the previous batch.
        return _prefetch(_encode_column(batches, encoder, config, workers - 1, pack))
    return _encode_column(batches, encoder, config, workers, pack)


def _pack_batch(parts, config):
    if isinstance(parts[0][0], TokenSpans):
        pointers = np.concatenate([rows.pointers[start : start + size] for rows, start, size in parts])
        lengths = np.concatenate([rows.lengths[start : start + size] for rows, start, size in parts])
        return pack_token_spans(pointers, lengths, config.max_length)
    ids = pa.chunked_array([rows.slice(start, size) for rows, start, size in parts])
    return pack_token_rows(ids, config.max_length, config.packing_strategy)


def _packed_tables(chunks, config):
    pending = []
    count = 0
    for rows in chunks:
        start = 0
        while start < len(rows):
            size = min(len(rows) - start, PACK_BATCH_ROWS - count)
            pending.append((rows, start, size))
            count += size
            start += size
            if count == PACK_BATCH_ROWS:
                yield _pack_batch(pending, config)
                pending.clear()
                count = 0
    if pending:
        yield _pack_batch(pending, config)


def _unpacked_tables(chunks):
    for ids in chunks:
        mask = pa.ListArray.from_arrays(ids.offsets, np.ones(len(ids.values), dtype=np.int8))
        yield pa.table({"input_ids": ids, "attention_mask": mask})


def build_text_split(ids, dataset, split_name, config, pack, *, writer=None):
    """Consume accepted rows in source order. Return the dataset and its pre-pack document count."""
    accepted = 0

    def chunks():
        nonlocal accepted
        for rows in ids:
            accepted += len(rows)
            if len(rows):
                yield rows

    def info():
        source_info = dataset.info.copy()
        source_info.features = None
        return source_info

    def build():
        batches = _packed_tables(chunks(), config) if pack else _unpacked_tables(chunks())
        first = next(batches, None)
        if first is None:
            return None
        tables = chain((first,), batches)
        if pack and writer is not None:
            return writer.write(tables, split_name)
        return dataset_from_tables(
            tables,
            split=None if pack else dataset.split,
            directory=get_temporary_cache_files_directory(),
            info=None if pack else info,
        )

    rows = run_load_rank_first(build, f"{'packing' if pack else 'tokenizing'} the {split_name} split")
    return rows, accepted
