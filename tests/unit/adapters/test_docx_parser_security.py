"""Security regression tests for DOCX ZIP-container validation."""

from __future__ import annotations

import asyncio
import io
import os
import shutil
import struct
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from docx import Document
from docx.shared import Inches
from PIL import Image
from tests.support.docx_builder import doc_to_bytes, make_png_bytes

from felops.adapters.ingestion._docx_config import DocxParserConfig
from felops.adapters.ingestion.docx_parser import LightweightDocxParser, _validate_zip_container
from felops.adapters.ingestion.image_store import LocalFileImageStore
from felops.domain.ingestion import (
    IngestionError,
    IngestionErrorCode,
    IngestionSource,
    SourceType,
)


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


def _source() -> IngestionSource:
    return IngestionSource(
        workspace_id="ws-security",
        agent_id="agent-security",
        source_id="src-security",
        type=SourceType.DOCX,
        name="security-test.docx",
        ref="https://files.example.com/security-test.docx",
    )


def _image_docx(image_bytes: bytes | None = None, *, second_image: bytes | None = None) -> bytes:
    document = Document()
    document.add_paragraph("Document text with an embedded image for parser testing.")
    document.add_picture(io.BytesIO(image_bytes or make_png_bytes()), width=Inches(2))
    if second_image is not None:
        document.add_picture(io.BytesIO(second_image), width=Inches(2))
    return doc_to_bytes(document)


def _rewrite_package(raw: bytes, transform) -> bytes:
    result = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as source, zipfile.ZipFile(result, "w") as target:
        for info in source.infolist():
            name, content = transform(info.filename, source.read(info))
            target.writestr(name, content)
    return result.getvalue()


def _add_document_declaration(raw: bytes, declaration: bytes, *, entity_ref: bool) -> bytes:
    def transform(name: str, content: bytes) -> tuple[str, bytes]:
        if name == "word/document.xml":
            root = content.find(b"<w:document")
            assert root >= 0
            content = content[:root] + declaration + b"\n" + content[root:]
            if entity_ref:
                content = content.replace(b"Document text", b"&xxe;", 1)
        return name, content

    return _rewrite_package(raw, transform)


@pytest.mark.asyncio
async def test_internal_xxe_declaration_is_rejected_before_entity_expansion() -> None:
    raw = _add_document_declaration(
        _image_docx(),
        b'<!DOCTYPE w:document [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>',
        entity_ref=True,
    )

    with pytest.raises(IngestionError, match="disallowed DTD or entity") as exc_info:
        await LightweightDocxParser().parse(raw, source=_source())
    assert exc_info.value.code is IngestionErrorCode.PARSE_FAILED


@pytest.mark.asyncio
async def test_external_dtd_is_rejected_without_network_request() -> None:
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"<!ENTITY xxe 'expanded'>")

        def log_message(self, *_args) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/dtd"
        raw = _add_document_declaration(
            _image_docx(), f'<!DOCTYPE w:document SYSTEM "{url}">'.encode(), entity_ref=False
        )
        with pytest.raises(IngestionError, match="disallowed DTD or entity") as exc_info:
            await LightweightDocxParser().parse(raw, source=_source())
        assert exc_info.value.code is IngestionErrorCode.PARSE_FAILED
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()
    assert requests == []


@pytest.mark.asyncio
async def test_corrupt_raster_blob_has_unreadable_placeholder() -> None:
    raw = _rewrite_package(
        _image_docx(),
        lambda name, content: (
            name,
            b"corrupt raster bytes" if name.endswith("/image1.png") else content,
        ),
    )

    parsed = await LightweightDocxParser().parse(raw, source=_source())
    assert "[Image omitted: unreadable image]" in parsed.text


@pytest.mark.asyncio
@pytest.mark.parametrize("extension,content_type", [("wmf", "image/x-wmf"), ("emf", "image/x-emf")])
async def test_vector_blob_has_unsupported_placeholder(extension: str, content_type: str) -> None:
    def transform(name: str, content: bytes) -> tuple[str, bytes]:
        if name == "word/media/image1.png":
            return f"word/media/image1.{extension}", content
        if name == "word/_rels/document.xml.rels":
            content = content.replace(b"image1.png", f"image1.{extension}".encode())
        if name == "[Content_Types].xml":
            content = content.replace(
                b'Extension="png" ContentType="image/png"',
                f'Extension="{extension}" ContentType="{content_type}"'.encode(),
            )
        return name, content

    parsed = await LightweightDocxParser().parse(
        _rewrite_package(_image_docx(), transform), source=_source()
    )
    assert "[Image omitted: unsupported vector format]" in parsed.text


def _oriented_jpeg_bytes() -> bytes:
    image = Image.new("RGB", (400, 300), color=(100, 20, 180))
    exif = Image.Exif()
    exif[274] = 6
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    image.close()
    return buffer.getvalue()


@pytest.mark.asyncio
async def test_exif_orientation_is_transposed_before_downscaling(tmp_path: Path) -> None:
    store = LocalFileImageStore(tmp_path)
    parser = LightweightDocxParser(
        image_store=store,
        config=DocxParserConfig(max_image_px=200),
    )
    parsed = await parser.parse(_image_docx(_oriented_jpeg_bytes()), source=_source())

    assert len(parsed.images) == 1
    image_path = tmp_path / "ws-security" / "src-security" / "img1.jpg"
    with Image.open(image_path) as stored:
        assert stored.size == (150, 200)
        assert stored.getexif().get(274) in (None, 1)


@pytest.mark.asyncio
async def test_max_image_pixels_is_enforced() -> None:
    parser = LightweightDocxParser(
        config=DocxParserConfig(max_image_pixels=100_000),
    )

    with pytest.raises(IngestionError) as exc_info:
        await parser.parse(_image_docx(make_png_bytes(400, 300)), source=_source())
    assert exc_info.value.code is IngestionErrorCode.VALIDATION_ERROR


@pytest.mark.asyncio
async def test_image_after_document_limit_gets_visible_placeholder() -> None:
    raw = _image_docx(
        make_png_bytes(160, 100),
        second_image=make_png_bytes(160, 100, color=(1, 2, 3)),
    )
    parser = LightweightDocxParser(config=DocxParserConfig(max_images_per_doc=1))

    parsed = await parser.parse(raw, source=_source())
    assert len(parsed.images) == 1
    assert "[Image omitted: image limit reached]" in parsed.text


@pytest.mark.asyncio
async def test_cancelled_parse_waits_for_in_flight_save_before_cleanup(tmp_path: Path) -> None:
    class BlockingStore:
        def __init__(self) -> None:
            self.started = threading.Event()
            self.release = threading.Event()
            self.events: list[str] = []
            self.delete_calls = 0
            self.source_dir = tmp_path / "ws-security" / "src-security"

        async def save(
            self,
            *,
            workspace_id: str,
            source_id: str,
            image_id: str,
            data: bytes,
            mime_type: str = "image/png",
        ) -> str:
            del mime_type

            def write() -> str:
                self.started.set()
                if not self.release.wait(timeout=5):
                    raise TimeoutError("test did not release blocked image save")
                self.source_dir.mkdir(parents=True, exist_ok=True)
                (self.source_dir / f"{image_id}.png").write_bytes(data)
                return f"local:///{workspace_id}/{source_id}/{image_id}.png"

            key = await asyncio.to_thread(write)
            self.events.append("save_complete")
            return key

        async def delete_source(self, *, workspace_id: str, source_id: str) -> int:
            del workspace_id, source_id
            self.delete_calls += 1
            self.events.append("delete")
            if not self.source_dir.exists():
                return 0
            count = len(list(self.source_dir.iterdir()))
            shutil.rmtree(self.source_dir)
            return count

    store = BlockingStore()
    parser = LightweightDocxParser(image_store=store)
    task = asyncio.create_task(parser.parse(_image_docx(), source=_source()))
    assert await asyncio.to_thread(store.started.wait, 2)

    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done()
    assert store.delete_calls == 1

    store.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert store.events[-2:] == ["save_complete", "delete"]
    assert not store.source_dir.exists()


class _FailingVisionClient:
    async def describe_image(self, *_args, **_kwargs) -> str:
        raise IngestionError(
            IngestionErrorCode.PARSE_FAILED,
            "simulated vision failure",
            retryable=True,
        )

    async def ocr_page_to_markdown(self, *_args, **_kwargs) -> str:
        raise IngestionError(
            IngestionErrorCode.PARSE_FAILED,
            "simulated OCR failure",
            retryable=True,
        )


@pytest.mark.asyncio
async def test_vision_failure_preserves_preexisting_image_store_contents(tmp_path: Path) -> None:
    store = LocalFileImageStore(tmp_path)
    await store.save(
        workspace_id="ws-security",
        source_id="src-security",
        image_id="preexisting",
        data=make_png_bytes(),
    )
    image_path = tmp_path / "ws-security" / "src-security" / "preexisting.png"
    parser = LightweightDocxParser(vision_client=_FailingVisionClient(), image_store=store)

    with pytest.raises(IngestionError, match="simulated vision failure"):
        await parser.parse(_image_docx(), source=_source())

    assert image_path.is_file()


@pytest.mark.asyncio
async def test_extracted_character_limit_preserves_preexisting_images(tmp_path: Path) -> None:
    store = LocalFileImageStore(tmp_path)
    await store.save(
        workspace_id="ws-security",
        source_id="src-security",
        image_id="preexisting",
        data=make_png_bytes(),
    )
    image_path = tmp_path / "ws-security" / "src-security" / "preexisting.png"
    parser = LightweightDocxParser(
        image_store=store,
        config=DocxParserConfig(max_extracted_chars=20),
    )

    with pytest.raises(IngestionError) as exc_info:
        await parser.parse(_image_docx(), source=_source())

    assert exc_info.value.code is IngestionErrorCode.VALIDATION_ERROR
    assert image_path.is_file()


@pytest.mark.asyncio
async def test_mid_batch_save_error_cleans_up_already_written_images(tmp_path: Path) -> None:
    class FailingSecondSaveStore(LocalFileImageStore):
        def __init__(self, root: Path) -> None:
            super().__init__(root)
            self.first_saved = asyncio.Event()

        async def save(self, *, image_id: str, **kwargs) -> str:
            if image_id == "img2":
                await self.first_saved.wait()
                raise OSError("simulated second save failure")
            key = await super().save(image_id=image_id, **kwargs)
            self.first_saved.set()
            return key

    store = FailingSecondSaveStore(tmp_path)
    raw = _image_docx(
        make_png_bytes(160, 100),
        second_image=make_png_bytes(160, 100, color=(10, 20, 30)),
    )
    parser = LightweightDocxParser(image_store=store)

    with pytest.raises(IngestionError, match="Failed to persist extracted image"):
        await parser.parse(raw, source=_source())

    assert not (tmp_path / "ws-security" / "src-security").exists()


@pytest.mark.asyncio
async def test_duplicate_image_is_deduplicated_before_max_images_per_doc_cap() -> None:
    img_a = make_png_bytes(160, 100, color=(200, 40, 40))
    img_b = make_png_bytes(160, 100, color=(40, 40, 200))
    doc = Document()
    doc.add_paragraph("First logo:")
    doc.add_picture(io.BytesIO(img_a), width=Inches(1.2))
    doc.add_paragraph("Second distinct image:")
    doc.add_picture(io.BytesIO(img_b), width=Inches(1.2))
    doc.add_paragraph("Repeated logo:")
    doc.add_picture(io.BytesIO(img_a), width=Inches(1.2))

    parser = LightweightDocxParser(config=DocxParserConfig(max_images_per_doc=1))
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())

    assert len(parsed.images) == 1
    assert parsed.text.count("![Image img1]") == 2
    assert parsed.text.count("[Image omitted: image limit reached]") == 1
