"""Security regression tests for DOCX ZIP-container validation."""

from __future__ import annotations

import io
import os
import struct
import zipfile

import pytest

from felops.adapters.ingestion._docx_config import DocxParserConfig
from felops.adapters.ingestion.docx_parser import _validate_zip_container
from felops.domain.ingestion import IngestionError, IngestionErrorCode


def _archive(
    entries: list[tuple[str, bytes]], *, compression: int = zipfile.ZIP_DEFLATED
) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=compression) as archive:
        for name, content in entries:
            archive.writestr(name, content)
    return buffer.getvalue()


def _patch_entry_fields(
    raw: bytes,
    *,
    uncompressed_size: int | None = None,
    compressed_size: int | None = None,
    compression: int | None = None,
    flags: int | None = None,
) -> bytes:
    """Patch matching local-header and central-directory fields for the first entry."""
    patched = bytearray(raw)
    local = patched.find(b"PK\x03\x04")
    central = patched.find(b"PK\x01\x02")
    assert local >= 0 and central >= 0
    if uncompressed_size is not None:
        struct.pack_into("<I", patched, local + 22, uncompressed_size)
        struct.pack_into("<I", patched, central + 24, uncompressed_size)
    if compressed_size is not None:
        struct.pack_into("<I", patched, local + 18, compressed_size)
        struct.pack_into("<I", patched, central + 20, compressed_size)
    if compression is not None:
        struct.pack_into("<H", patched, local + 8, compression)
        struct.pack_into("<H", patched, central + 10, compression)
    if flags is not None:
        struct.pack_into("<H", patched, local + 6, flags)
        struct.pack_into("<H", patched, central + 8, flags)
    return bytes(patched)


def _assert_validation_error(raw: bytes, config: DocxParserConfig) -> None:
    with pytest.raises(IngestionError) as exc_info:
        _validate_zip_container(raw, config)
    assert exc_info.value.code is IngestionErrorCode.VALIDATION_ERROR


def test_spoofed_file_size_is_detected_after_streaming_entry() -> None:
    archive = _archive([("word/document.xml", os.urandom(1_100_000))])
    spoofed = _patch_entry_fields(archive, uncompressed_size=50)

    with pytest.raises(IngestionError, match="inconsistent entry size") as exc_info:
        _validate_zip_container(spoofed, DocxParserConfig())
    assert exc_info.value.code is IngestionErrorCode.VALIDATION_ERROR


def test_actual_uncompressed_limit_is_enforced() -> None:
    archive = _archive([("word/document.xml", b"x" * 4096)])

    _assert_validation_error(
        archive,
        DocxParserConfig(max_uncompressed_bytes=1024, max_compression_ratio=1000),
    )


def test_zip_entry_count_limit_is_enforced() -> None:
    archive = _archive(
        [("word/document.xml", b"<document/>") , ("extra.xml", b"<extra/>")]
    )

    _assert_validation_error(archive, DocxParserConfig(max_zip_entries=1))


def test_zero_compressed_size_with_large_stream_is_rejected(monkeypatch) -> None:
    class Info:
        filename = "word/document.xml"
        flag_bits = 0
        file_size = 2048
        compress_size = 0

    class FakeZip:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def infolist(self):
            return [Info()]

        def open(self, _info):
            return io.BytesIO(b"x" * 2048)

    monkeypatch.setattr(zipfile, "ZipFile", FakeZip)
    _assert_validation_error(b"PK\x03\x04", DocxParserConfig())


def test_encrypted_member_is_rejected_as_parse_failure() -> None:
    archive = _archive([("word/document.xml", b"<document/>")])
    encrypted = _patch_entry_fields(archive, flags=0x1)

    with pytest.raises(IngestionError, match="Encrypted DOCX archives") as exc_info:
        _validate_zip_container(encrypted, DocxParserConfig())
    assert exc_info.value.code is IngestionErrorCode.PARSE_FAILED


def test_unsupported_compression_is_rejected_as_parse_failure() -> None:
    archive = _archive([("word/document.xml", b"<document/>")])
    unsupported = _patch_entry_fields(archive, compression=99)

    with pytest.raises(IngestionError) as exc_info:
        _validate_zip_container(unsupported, DocxParserConfig())
    assert exc_info.value.code is IngestionErrorCode.PARSE_FAILED


@pytest.mark.parametrize(
    "archive",
    [
        _archive([("other.xml", b"<document/>")]),
        b"PK\x03\x04truncated archive",
    ],
    ids=["missing-document", "corrupt-zip"],
)
def test_missing_document_or_corrupt_archive_is_parse_failure(archive: bytes) -> None:
    with pytest.raises(IngestionError) as exc_info:
        _validate_zip_container(archive, DocxParserConfig())
    assert exc_info.value.code is IngestionErrorCode.PARSE_FAILED


def test_max_image_size_must_not_be_below_minimum() -> None:
    with pytest.raises(ValueError, match="max_image_px"):
        DocxParserConfig(min_image_px=512, max_image_px=128)
