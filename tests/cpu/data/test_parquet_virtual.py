"""The projected Parquet footer schedules the same UTF-8 and null values in source order."""

import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pyarrow.parquet import encryption

from halo.data.sources import parquet_virtual
from halo.data.sources.parquet_virtual import plan_virtual_row_groups


def _write(table, **options):
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, **options)
    return sink.getvalue()


def _read_groups(snapshot, metadata):
    tables = []
    for i in range(metadata.num_row_groups):
        with pq.ParquetFile(
            pa.BufferReader(snapshot), metadata=metadata, pre_buffer=False, page_checksum_verification=True
        ) as reader:
            tables.append(reader.read_row_group(i, columns=["text"], use_threads=False))
    return pa.concat_tables(tables)


@pytest.mark.parametrize("target_bytes", [8 << 20, 16 << 20])
def test_cached_fineweb_groups_match_full_projection(target_bytes):
    root = os.environ.get("REF_ROOT")
    if not root:
        pytest.skip("set REF_ROOT to the cached reference sample")
    path = Path(root) / "data/samples/HuggingFaceFW--fineweb-edu-87f09149ef47-100000.parquet"
    if not path.is_file():
        pytest.skip("needs the 100,000-row FineWeb-Edu sample")
    with pa.memory_map(str(path), "r") as mapped:
        snapshot = mapped.read_buffer()
    with pq.ParquetFile(pa.BufferReader(snapshot)) as original:
        metadata = plan_virtual_row_groups(snapshot, original, "text", target_bytes=target_bytes)
        assert metadata.num_row_groups > original.num_row_groups
        assert metadata.num_rows == original.metadata.num_rows == 100_000
    expected = pq.read_table(pa.BufferReader(snapshot), columns=["text"])
    assert _read_groups(snapshot, metadata).equals(expected, check_metadata=True)


@pytest.mark.parametrize("version", ["1.0", "2.0"])
@pytest.mark.parametrize("codec", ["snappy", "zstd", "gzip", "NONE"])
@pytest.mark.parametrize("strings", [pa.string(), pa.large_string()])
def test_projected_plain_groups_match_arrow(version, codec, strings):
    values = [None if i % 5 == 0 else "" if i % 7 == 0 else f"a\u0301-🌱 {i}" for i in range(1500)]
    field = pa.field("text", strings, metadata={b"units": b"words"})
    schema = pa.schema([pa.field("other", pa.int64()), field], metadata={b"split": b"train"})
    table = pa.Table.from_arrays([pa.array(range(len(values))), pa.array(values, type=strings)], schema=schema)
    snapshot = _write(
        table,
        data_page_version=version,
        compression=codec,
        use_dictionary=False,
        row_group_size=750,
        data_page_size=128,
        write_batch_size=32,
        write_page_checksum=True,
        write_page_index=True,
    )
    with pq.ParquetFile(pa.BufferReader(snapshot)) as original:
        metadata = plan_virtual_row_groups(snapshot, original, "text", target_bytes=700)
        assert metadata.num_row_groups > original.num_row_groups
        assert metadata.num_columns == 1
    expected = pq.read_table(pa.BufferReader(snapshot), columns=["text"])
    assert _read_groups(snapshot, metadata).equals(expected, check_metadata=True)


@pytest.mark.parametrize("codec", ["brotli", "lz4"])
def test_required_field_metadata(codec):
    field = pa.field("text", pa.string(), nullable=False, metadata={b"PARQUET:field_id": b"17"})
    table = pa.Table.from_arrays([pa.array([str(i) for i in range(512)])], schema=pa.schema([field]))
    snapshot = _write(table, use_dictionary=False, compression=codec, data_page_size=128, write_batch_size=32)
    with pq.ParquetFile(pa.BufferReader(snapshot)) as reader:
        metadata = plan_virtual_row_groups(snapshot, reader, "text", target_bytes=256)
        assert metadata.num_row_groups > 1
        assert _read_groups(snapshot, metadata).equals(reader.read(), check_metadata=True)


@pytest.mark.parametrize("version", ["1.0", "2.0"])
def test_dictionary_prefix_stays_in_one_group(version):
    texts = ["文 🌱" * 6 + str(i) if i % 7 else None for i in range(4000)]
    table = pa.table({"text": texts})
    snapshot = _write(
        table,
        data_page_version=version,
        dictionary_pagesize_limit=256,
        data_page_size=256,
        write_batch_size=32,
        write_page_checksum=True,
    )
    original = pq.ParquetFile(pa.BufferReader(snapshot))
    metadata = plan_virtual_row_groups(snapshot, original, "text", target_bytes=2048)
    assert metadata.num_row_groups > 2
    assert metadata.row_group(0).column(0).has_dictionary_page
    assert metadata.row_group(0).num_rows == 32
    assert all(not metadata.row_group(i).column(0).has_dictionary_page for i in range(1, metadata.num_row_groups))
    assert _read_groups(snapshot, metadata).equals(table, check_metadata=True)
    compact = pq.ParquetFile(pa.BufferReader(snapshot), metadata=metadata, read_dictionary=["text"]).read_row_group(0)
    assert pa.types.is_dictionary(compact.schema[0].type)
    assert compact.column(0).cast(pa.string()).equals(table.column(0)[:32])
    assert plan_virtual_row_groups(snapshot, original, "text", target_bytes=16) is None


def test_unsplit_dictionary_group_precedes_virtual_groups():
    first = pa.table({"text": ["one", "two"] * 128})
    second = pa.table({"text": [f"unseen-{i}" for i in range(1024)]})
    sink = pa.BufferOutputStream()
    with pq.ParquetWriter(
        sink, first.schema, dictionary_pagesize_limit=256, data_page_size=256, write_batch_size=32
    ) as writer:
        writer.write_table(first)
        writer.write_table(second)
    snapshot = sink.getvalue()
    with pq.ParquetFile(pa.BufferReader(snapshot)) as reader:
        metadata = plan_virtual_row_groups(snapshot, reader, "text", target_bytes=1024)
        assert metadata.num_row_groups > 2
        assert metadata.row_group(0).num_rows == first.num_rows
        assert metadata.row_group(0).column(0).has_dictionary_page
        assert _read_groups(snapshot, metadata).equals(pa.concat_tables([first, second]), check_metadata=True)


@pytest.mark.parametrize(
    "table,options",
    [
        (pa.table({"text": ["a", "b"] * 1000}), {}),
        (pa.table({"text": [["a", "b"]] * 1000}), {}),
        (pa.table({"text": [b"a", b"b"] * 1000}), {}),
        (
            pa.table({"text": ["a", "b"] * 1000}),
            {"use_dictionary": False, "column_encoding": "DELTA_LENGTH_BYTE_ARRAY"},
        ),
    ],
)
def test_unsupported_layout_uses_original_reader(table, options):
    snapshot = _write(table, data_page_size=128, write_batch_size=32, **options)
    with pq.ParquetFile(pa.BufferReader(snapshot)) as reader:
        assert plan_virtual_row_groups(snapshot, reader, "text", target_bytes=256) is None
        assert reader.read().equals(table)


def test_null_pages_budget_includes_arrow_offsets(monkeypatch):
    table = pa.table({"text": pa.array([None] * 4096, type=pa.large_string())})
    snapshot = _write(table, data_page_version="2.0", use_dictionary=False, max_rows_per_page=512)
    with pq.ParquetFile(pa.BufferReader(snapshot)) as reader:
        assert plan_virtual_row_groups(snapshot, reader, "text", target_bytes=32) is not None
        monkeypatch.setattr(parquet_virtual, "_MAX_DECODED_BYTES", 4096)
        assert plan_virtual_row_groups(snapshot, reader, "text", target_bytes=32) is None


def test_external_chunks_use_original_reader():
    table = pa.table({"text": ["a", "b"]})
    metadata = []
    _write(table, metadata_collector=metadata)
    metadata[0].set_file_path("part.parquet")
    sink = pa.BufferOutputStream()
    metadata[0].write_metadata_file(sink)
    snapshot = sink.getvalue()
    with pq.ParquetFile(pa.BufferReader(snapshot)) as original:
        assert plan_virtual_row_groups(snapshot, original, "text", target_bytes=1) is None


def test_virtual_groups_preserve_page_crc():
    table = pa.table({"text": [str(i) * 20 for i in range(2000)]})
    snapshot = _write(
        table,
        use_dictionary=False,
        compression="NONE",
        data_page_size=512,
        write_batch_size=32,
        write_page_checksum=True,
    )
    reader = pq.ParquetFile(pa.BufferReader(snapshot))
    metadata = plan_virtual_row_groups(snapshot, reader, "text", target_bytes=2000)
    chunk = metadata.row_group(1).column(0)
    corrupt = bytearray(snapshot)
    corrupt[chunk.data_page_offset + chunk.total_compressed_size - 1] ^= 1
    with pq.ParquetFile(pa.BufferReader(corrupt), metadata=metadata, page_checksum_verification=True) as reader:
        with pytest.raises(OSError, match="CRC checksum"):
            reader.read_row_group(1)


class _MemoryKeys(encryption.KmsClient):
    def __init__(self):
        super().__init__()
        self.keys = {}

    def wrap_key(self, key_bytes, master_key_identifier):
        handle = str(len(self.keys))
        self.keys[(master_key_identifier, handle)] = key_bytes
        return handle.encode()

    def unwrap_key(self, wrapped_key, master_key_identifier):
        return self.keys[(master_key_identifier, wrapped_key)]


@pytest.mark.parametrize("plaintext_footer", [True, False])
def test_encrypted_pages_use_original_footer(plaintext_footer):
    table = pa.table({"text": [str(i) for i in range(1200)]})
    keys = _MemoryKeys()
    factory = encryption.CryptoFactory(lambda _: keys)
    connection = encryption.KmsConnectionConfig()
    properties = factory.file_encryption_properties(
        connection,
        encryption.EncryptionConfiguration(
            "footer", column_keys={"column": ["text"]}, plaintext_footer=plaintext_footer
        ),
    )
    snapshot = _write(
        table, use_dictionary=False, encryption_properties=properties, data_page_size=256, write_batch_size=32
    )
    props = factory.file_decryption_properties(connection)
    with pq.ParquetFile(pa.BufferReader(snapshot), decryption_properties=props) as reader:
        assert plan_virtual_row_groups(snapshot, reader, "text", target_bytes=512) is None
        assert reader.read().equals(table)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
