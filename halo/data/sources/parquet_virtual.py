"""Schedule independent Parquet string pages with a projected, in-memory footer."""

import base64
import struct
from typing import NamedTuple

import pyarrow as pa
import pyarrow.parquet as pq

# Thrift Compact wire types used by Parquet metadata and page headers.
_I32, _I64, _BINARY, _LIST, _STRUCT = 5, 6, 8, 9, 12
_ENCODINGS = {"PLAIN": 0, "PLAIN_DICTIONARY": 2, "RLE": 3, "BIT_PACKED": 4, "RLE_DICTIONARY": 8}
_CODECS = {"UNCOMPRESSED": 0, "SNAPPY": 1, "GZIP": 2, "BROTLI": 4, "ZSTD": 6, "LZ4": 7}
DEFAULT_GROUP_BYTES = 8 << 20
_MAX_DECODED_BYTES = 32 << 20
_MAX_PAGES = 65536
_MAX_FOOTER_BYTES = 16 << 20


class _Page(NamedTuple):
    offset: int
    compressed: int
    uncompressed: int
    rows: int


class _UnsupportedPage(ValueError):
    pass


class _Header:
    """Read a bounded Compact Protocol PageHeader, skipping binary statistics in place."""

    def __init__(self, data):
        self.data = data
        self.pos = 0

    def varint(self):
        pos = self.pos
        data = self.data
        byte = data[pos]
        if byte < 128:
            self.pos = pos + 1
            return byte
        value = byte & 127
        for shift in range(7, 70, 7):
            pos += 1
            byte = data[pos]
            value |= (byte & 127) << shift
            if byte < 128:
                self.pos = pos + 1
                return value
        raise _UnsupportedPage

    def integer(self):
        value = self.varint()
        return (value >> 1) ^ -(value & 1)

    def fields(self, depth=0):
        if depth > 3:
            raise _UnsupportedPage
        fields = {}
        start = self.pos
        field = 0
        while True:
            if self.pos - start > (16 << 20) or len(fields) >= 64:
                raise _UnsupportedPage
            header = self.data[self.pos]
            self.pos += 1
            if not header:
                return fields
            delta, kind = divmod(header, 16)
            field = field + delta if delta else self.integer()
            if kind in (4, _I32, _I64):
                value = self.integer()
            elif kind in (1, 2):
                value = kind == 1
            elif kind == _BINARY:
                size = self.varint()
                self.pos += size
                if self.pos > len(self.data):
                    raise _UnsupportedPage
                value = None
            elif kind == _STRUCT:
                value = self.fields(depth + 1)
            else:
                raise _UnsupportedPage
            fields[field] = value


def _uint(value):
    result = bytearray()
    while value > 127:
        result.append(128 | (value & 127))
        value >>= 7
    result.append(value)
    return result


def _int(value):
    return _uint(value << 1)


def _binary(value):
    return _uint(len(value)) + value


def _list(kind, values):
    size = len(values)
    header = bytes([(min(size, 15) << 4) | kind])
    return header + (_uint(size) if size >= 15 else b"") + b"".join(values)


def _struct(*fields):
    result = bytearray()
    previous = 0
    for field, kind, value in fields:
        result.append((field - previous) << 4 | kind)
        result.extend(value)
        previous = field
    result.append(0)
    return result


def _row_group(name, codec, encodings, start, data_start, compressed, decoded, rows):
    column = _struct(
        (1, _I32, _int(6)),  # BYTE_ARRAY
        (2, _LIST, _list(_I32, [_int(value) for value in encodings])),
        (3, _LIST, _list(_BINARY, [_binary(name)])),
        (4, _I32, _int(codec)),
        (5, _I64, _int(rows)),
        (6, _I64, _int(decoded)),
        (7, _I64, _int(compressed)),
        (9, _I64, _int(data_start)),
        *([(11, _I64, _int(start))] if data_start != start else []),
    )
    chunk = _struct((2, _I64, _int(0)), (3, _STRUCT, column))
    return _struct((1, _LIST, _list(_STRUCT, [chunk])), (2, _I64, _int(decoded)), (3, _I64, _int(rows)))


def _scan_pages(data, chunk):
    start = chunk.dictionary_page_offset if chunk.has_dictionary_page else chunk.data_page_offset
    size = chunk.total_compressed_size
    if start < 4 or size <= 0 or start + size > len(data):
        raise _UnsupportedPage
    reader = _Header(data[start : start + size])
    pages = []
    prefix_end = 0
    while reader.pos < size:
        offset = reader.pos
        fields = reader.fields()
        header_size = reader.pos - offset
        kind, decoded, compressed = fields[1], fields[2], fields[3]
        if min(decoded, compressed) < 0 or len(pages) >= _MAX_PAGES:
            raise _UnsupportedPage
        reader.pos += compressed
        if reader.pos > size:
            raise _UnsupportedPage
        if (kind == 2) != (not pages and chunk.has_dictionary_page):
            raise _UnsupportedPage
        if kind == 2:  # DICTIONARY_PAGE
            if fields[7][2] not in (0, 2):
                raise _UnsupportedPage
            rows = 0
            prefix_end = 1
        elif kind in (0, 3):  # DATA_PAGE / DATA_PAGE_V2
            body = fields[5 if kind == 0 else 8]
            rows = body[1]
            if rows <= 0 or (kind == 3 and body[3] != rows):
                raise _UnsupportedPage
            encoding = body[2 if kind == 0 else 4]
            if (not pages or len(pages) == 1 and prefix_end) and start + offset != chunk.data_page_offset:
                raise _UnsupportedPage
            if encoding in (2, 8):
                if not chunk.has_dictionary_page or not prefix_end:
                    raise _UnsupportedPage
                prefix_end = len(pages) + 1
            elif encoding != 0:
                raise _UnsupportedPage
        else:
            raise _UnsupportedPage
        pages.append(_Page(start + offset, compressed + header_size, decoded + header_size, rows))

    if (
        sum(p.rows for p in pages) != chunk.num_values
        or sum(p.uncompressed for p in pages) != chunk.total_uncompressed_size
    ):
        raise _UnsupportedPage
    return pages, prefix_end


def _chunk_groups(data, chunk, name, target):
    try:
        pages, prefix_end = _scan_pages(data, chunk)
    except (IndexError, KeyError, TypeError) as exc:
        # Arrow owns diagnostics for truncated and malformed headers.
        raise _UnsupportedPage from exc
    if not set(chunk.encodings).issubset(_ENCODINGS):
        raise _UnsupportedPage
    encodings = [_ENCODINGS[value] for value in chunk.encodings]
    plain_encodings = [value for value in encodings if value not in (2, 8)]
    if prefix_end and (sum(p.compressed for p in pages[:prefix_end]) > target or prefix_end == 1):
        raise _UnsupportedPage

    def group(first, compressed, decoded, rows):
        start_offset = pages[first].offset
        data_offset = chunk.data_page_offset if first == 0 else start_offset
        used = encodings if start_offset != data_offset else plain_encodings
        return _row_group(name, _CODECS[chunk.compression], used, start_offset, data_offset, compressed, decoded, rows)

    first = 0
    compressed = decoded = rows = 0
    for index, page in enumerate(pages):
        # Even an all-null large_string needs eight offset bytes and a validity bit per row.
        over_budget = (
            compressed + page.compressed > target
            or decoded + page.uncompressed + 9 * (rows + page.rows + 1) > _MAX_DECODED_BYTES
        )
        if rows and (index == prefix_end or (index > prefix_end and over_budget)):
            yield group(first, compressed, decoded, rows)
            first = index
            compressed = decoded = rows = 0
        compressed += page.compressed
        decoded += page.uncompressed
        rows += page.rows
        if decoded + 9 * (rows + 1) > _MAX_DECODED_BYTES:
            raise _UnsupportedPage
    yield group(first, compressed, decoded, rows)


def _metadata(parquet, schema, groups):
    name = schema[0].name.encode()
    root = _struct((4, _BINARY, _binary(b"schema")), (5, _I32, _int(1)))
    leaf = _struct(
        (1, _I32, _int(6)),  # BYTE_ARRAY
        (3, _I32, _int(int(schema[0].nullable))),
        (4, _BINARY, _binary(name)),
        (6, _I32, _int(0)),  # UTF8
    )
    attributes = dict(schema.metadata or {})
    attributes[b"ARROW:schema"] = base64.b64encode(schema.serialize())
    key_values = [_struct((1, _BINARY, _binary(k)), (2, _BINARY, _binary(v))) for k, v in attributes.items()]
    footer = _struct(
        (1, _I32, _int(1 if parquet.metadata.format_version == "1.0" else 2)),
        (2, _LIST, _list(_STRUCT, [root, leaf])),
        (3, _I64, _int(parquet.metadata.num_rows)),
        (4, _LIST, _list(_STRUCT, groups)),
        (5, _LIST, _list(_STRUCT, key_values)),
        (6, _BINARY, _binary(parquet.metadata.created_by.encode())),
    )
    with pq.ParquetFile(pa.BufferReader(b"PAR1" + footer + struct.pack("<I", len(footer)) + b"PAR1")) as projected:
        return projected.metadata


def plan_virtual_row_groups(
    snapshot: pa.Buffer, parquet: pq.ParquetFile, column: str, *, target_bytes: int = DEFAULT_GROUP_BYTES
) -> pq.FileMetaData | None:
    """Project a flat string column onto independent page ranges, or decline an unsupported layout."""
    data = memoryview(snapshot).cast("B")
    original = parquet.metadata
    schema = parquet.schema_arrow
    index = schema.get_field_index(column)
    if (
        index < 0
        or len(set(schema.names)) != len(schema)
        or original.serialized_size > _MAX_FOOTER_BYTES
        or schema.names != parquet.schema.names
        or not (pa.types.is_string(schema[index].type) or pa.types.is_large_string(schema[index].type))
        or data[:4] != b"PAR1"
        or data[-4:] != b"PAR1"
        # An encrypted file with a plaintext footer appends its signature to the Thrift message.
        or int.from_bytes(data[-8:-4], "little") != original.serialized_size
    ):
        return None
    leaf = parquet.schema.column(index)
    if (
        leaf.physical_type != "BYTE_ARRAY"
        or leaf.logical_type.type != "STRING"
        or leaf.max_repetition_level
        or leaf.max_definition_level != int(schema[index].nullable)
        or leaf.path != column
    ):
        return None
    page_data = data[: len(data) - 8 - original.serialized_size]
    groups = []
    remaining = _MAX_FOOTER_BYTES
    name = column.encode()
    for i in range(original.num_row_groups):
        row_group = original.row_group(i)
        if any(row_group.column(j).file_path for j in range(row_group.num_columns)):
            return None
        chunk = row_group.column(index)
        if chunk.num_values != row_group.num_rows or chunk.compression not in _CODECS:
            return None
        try:
            for group in _chunk_groups(page_data, chunk, name, target_bytes):
                remaining -= len(group)
                if remaining < 0 or len(groups) >= _MAX_PAGES:
                    return None
                groups.append(group)
        except _UnsupportedPage:
            return None
    if len(groups) <= original.num_row_groups:
        return None
    return _metadata(parquet, pa.schema([schema[index]], metadata=schema.metadata), groups)
