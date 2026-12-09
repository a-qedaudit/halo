"""Pack a batch of int32 Arrow token rows in the same order as TRL."""

import ctypes
from functools import cache

import numpy as np
import pyarrow as pa

from halo.data.pipeline.native_library import load_native_library


@cache
def _pack_function():
    function = load_native_library().pack_rows
    function.argtypes = (ctypes.c_int32,) * 3 + (ctypes.c_void_p,) * 6
    function.restype = ctypes.c_int32
    return function


def _packed_table(mode, capacity, offsets, source, packed, max_bins, max_pieces):
    packed_offsets = np.empty(max_bins + 1, dtype=np.int32)
    lengths = np.empty(max_pieces, dtype=np.int32)
    length_offsets = np.empty(max_bins + 1, dtype=np.int32)
    bins = _pack_function()(
        mode,
        capacity,
        len(offsets) - 1,
        offsets.ctypes.data,
        source.ctypes.data,
        packed.ctypes.data,
        packed_offsets.ctypes.data,
        lengths.ctypes.data,
        length_offsets.ctypes.data,
    )
    if bins < 0:
        raise MemoryError("Could not allocate native packing workspace")
    return pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(packed_offsets[: bins + 1], packed),
            "seq_lengths": pa.ListArray.from_arrays(length_offsets[: bins + 1], lengths[: length_offsets[bins]]),
        }
    )


def pack_token_spans(pointers, lengths, seq_length) -> pa.Table:
    """Pack a batch of native int32 row spans without compacting their token buffers first."""
    capacity = min(seq_length, int(np.iinfo(np.int32).max))
    clipped = np.minimum(lengths, capacity)
    size = int(clipped.sum(dtype=np.int64))
    if size > np.iinfo(np.int32).max:
        raise OverflowError("Packed batch exceeds Arrow ListArray's capacity.")
    offsets = np.empty(len(lengths) + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(clipped, out=offsets[1:])
    packed = np.empty(size, dtype=np.int32)
    return _packed_table(3, capacity, offsets, pointers, packed, len(lengths), len(lengths))


def pack_token_rows(ids: pa.ListArray | pa.ChunkedArray, seq_length: int, strategy: str) -> pa.Table:
    """Pack one logical batch of non-null list<int32> rows, including the document boundaries."""
    if seq_length < 1:
        raise ValueError("seq_length must be positive")
    if isinstance(ids, pa.ChunkedArray):
        ids = ids.chunk(0) if ids.num_chunks == 1 else ids.combine_chunks()
    if ids.type != pa.list_(pa.int32()) or ids.null_count or ids.values.null_count:
        raise ValueError("Native packing requires non-null list<int32> token rows")
    if len(ids) > np.iinfo(np.int32).max:
        raise OverflowError("Native packing supports at most 2^31 - 1 rows per batch")

    capacity = min(seq_length, int(np.iinfo(np.int32).max))
    # Arrow may borrow buffers at arbitrary byte addresses. The C planner reads int32_t pointers.
    offsets = np.require(ids.offsets.to_numpy(), requirements=["A"])
    total = int(offsets[-1] - offsets[0])
    if strategy == "bfd":
        mode = 0
        packed_size = int(np.minimum(np.diff(offsets), capacity).sum())
        max_bins = max_pieces = len(ids)
    elif strategy == "bfd_split":
        mode = 1
        packed_size = total
        row_lengths = np.diff(offsets).astype(np.int64)
        max_bins = max_pieces = int(((row_lengths + capacity - 1) // capacity).sum())
    elif strategy == "wrapped":
        mode = 2
        packed_size = total
        max_bins = (total + capacity - 1) // capacity
        max_pieces = min(total, len(ids) + max_bins)
    else:
        raise ValueError(f"Unknown packing strategy {strategy!r}")

    source = ids.values.to_numpy()
    # Only the list offsets change when consecutive documents wrap onto the next row.
    if strategy == "wrapped":
        packed = source[offsets[0] : offsets[-1]]
    else:
        source = np.require(source, requirements=["A"])
        packed = np.empty(packed_size, dtype=np.int32)
    return _packed_table(mode, capacity, offsets, source, packed, max_bins, max_pieces)
