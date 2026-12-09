"""In-memory Arrow batches for single-process raw text preparation."""

import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import chain

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets.fingerprint import get_temporary_cache_files_directory

from halo.data.pipeline.arrow_batches import dataset_from_tables
from halo.data.pipeline.arrow_packing import pack_token_rows, pack_token_spans
from halo.data.pipeline.byte_bpe import ByteBPE, TokenSpans
from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS, resolve_map_num_proc, run_load_rank_first
from halo.data.sources.parquet_split import ParquetSplit, supports_plain_text
from halo.hardware import available_cpu_count, available_process_ram_bytes
from halo.runtime.ranks import launcher_global_world_size

logger = logging.getLogger(__name__)

# Allow for byte-level expansion to int32 IDs, output copies, masks and concurrent tokenizer allocations.
_MEMORY_EXPANSION = 16
_MAX_TEXT_BATCH_BYTES = 64 << 20


def text_input_budget() -> int:
    return min(1 << 30, available_process_ram_bytes() // _MEMORY_EXPANSION)


def _bounded_chunks(column):
    for chunk in column.iterchunks():
        if chunk.nbytes <= _MAX_TEXT_BATCH_BYTES:
            if len(chunk):
                yield chunk
            continue
        dtype = np.int32 if pa.types.is_string(chunk.type) else np.int64
        offsets = np.frombuffer(chunk.buffers()[1], dtype=dtype)[chunk.offset : chunk.offset + len(chunk) + 1]
        start = 0
        while start < len(chunk):
            last = int(np.searchsorted(offsets, int(offsets[start]) + _MAX_TEXT_BATCH_BYTES, side="right")) - 1
            end = max(start + 1, last)
            yield chunk.slice(start, end - start)
            start = end


def _text_batches(column):
    # Small Parquet batches decode with less temporary memory. Group them before starting encoder workers.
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


def _parquet_batches(dataset, field):
    for table in dataset.iter_tables():
        yield from _bounded_chunks(table.column(field))


def _prepare_parquet_encoder(tokenizer, batches):
    # Fill the beginning of the pipeline while the live tokenizer builds its native model.
    # Keep the decoded prefix small even for a corpus backed by a scratch mapping.
    held = []
    size = 0
    limit = min(text_input_budget(), _MAX_TEXT_BATCH_BYTES)
    with ThreadPoolExecutor(max_workers=1) as pool:
        model = pool.submit(ByteBPE.from_tokenizer, tokenizer)
        while size < limit and not model.done():
            chunk = next(batches, None)
            if chunk is None:
                break
            held.append(chunk)
            size += chunk.nbytes
        return model.result(), chain(held, batches)


def _prefetch(batches):
    # Parquet decodes sequentially within each column chunk. Read one batch ahead while the
    # encoder uses the other CPUs; on error the executor joins before the reader is discarded.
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


def encode_text_split(dataset, tokenizer, config, split_name, pack):
    """Yield accepted token rows in source order when the input and tokenizer support direct buffer access."""
    if (
        config.mode != "text"
        or config.tokenizer_backend != "hf"
        or config.max_length < 1
        or config.train_on_completions_only
        or launcher_global_world_size() != 1
        or not len(dataset)
        or dataset._indices is not None
        or dataset._format_type is not None
        or dataset._format_columns is not None
        or dataset._format_kwargs
        or dataset._output_all_columns
        or not supports_plain_text(dataset.features, config.text_field)
    ):
        return None
    workers = min(available_cpu_count(), resolve_map_num_proc(config.num_proc))
    streaming = isinstance(dataset, ParquetSplit) and dataset.deferred
    if streaming:
        batches = _parquet_batches(dataset, config.text_field)
    else:
        column = dataset.data.column(config.text_field)
        if column.nbytes > text_input_budget():
            return None
        batches = _text_batches(column)
    if streaming and workers > 1:
        encoder, batches = _prepare_parquet_encoder(tokenizer, batches)
        batches = _prefetch(batches)
        workers -= 1
    else:
        encoder = ByteBPE.from_tokenizer(tokenizer)
    if encoder is None:
        logger.info("Using %s to encode the %s split.", type(tokenizer).__name__, split_name)
        return None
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
