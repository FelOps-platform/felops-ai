"""Lightweight CPU DOCX parser using python-docx, Pillow, and optional VisionClient."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import logging
import threading
import zipfile
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass

from docx import Document as open_docx_document
from docx.opc.exceptions import PackageNotFoundError
from lxml import etree
from PIL import Image, ImageOps, UnidentifiedImageError

from felops.adapters.ingestion._docx_config import DocxParserConfig
from felops.adapters.ingestion._docx_layout import (
    UNSUPPORTED_IMAGE_PLACEHOLDER,
    walk_docx_body,
)
from felops.adapters.ingestion._markdown import (
    format_image_markdown,
    gather_checked,
    sanitize_markdown,
)
from felops.domain.ingestion import (
    ExtractedImageRef,
    IngestionError,
    IngestionErrorCode,
    IngestionSource,
    ParsedDocument,
)
from felops.ports.ingestion import ImageStore, VisionClient

__all__ = ["DocxParserConfig", "LightweightDocxParser"]

logger = logging.getLogger(__name__)

_ZIP_MAGIC = b"PK\x03\x04"
_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_PIL_LIMIT_LOCK = threading.Lock()
_VECTOR_CONTENT_TYPES = frozenset(
    {"image/x-emf", "image/x-wmf", "application/x-msmetafile"}
)
_VECTOR_SUFFIXES = (".emf", ".wmf")
_UNREADABLE_IMAGE_PLACEHOLDER = "[Image omitted: unreadable image]"
_IMAGE_LIMIT_PLACEHOLDER = "[Image omitted: image limit reached]"
_RASTER_MIME_BY_FORMAT = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "GIF": "image/png",
    "BMP": "image/png",
    "TIFF": "image/png",
    "WEBP": "image/png",
}


@dataclass(frozen=True, slots=True)
class _PendingDocxImage:
    image_id: str
    data: bytes
    mime_type: str
    sha256: str
    context_hint: str | None


@dataclass(frozen=True, slots=True)
class _DocxCpuResult:
    blocks: tuple[str, ...]
    token_replacements: dict[str, str]
    token_to_image_id: dict[str, str]
    pending_images: tuple[_PendingDocxImage, ...]
    is_image_only: bool


def _render_markdown(
    cpu_result: _DocxCpuResult,
    vision_outputs: Mapping[str, str],
    ref_by_id_or_none: Mapping[str, ExtractedImageRef] | None,
) -> str:
    """Render normalized Markdown, using empty image keys for a pre-save lower bound."""
    rendered_blocks: list[str] = []
    for block in cpu_result.blocks:
        resolved = block
        for token, replacement in cpu_result.token_replacements.items():
            if token in resolved:
                resolved = resolved.replace(token, replacement)
        for token, image_id in cpu_result.token_to_image_id.items():
            if token not in resolved:
                continue
            ref = ref_by_id_or_none.get(image_id) if ref_by_id_or_none is not None else None
            storage_key = ref.storage_key if ref is not None else ""
            if cpu_result.is_image_only:
                ocr_md = vision_outputs.get(image_id, "").strip()
                img_md = f"![Image {image_id}]({storage_key})"
                if ocr_md:
                    img_md = f"{img_md}\n\n{ocr_md}"
            else:
                img_md = format_image_markdown(
                    image_id,
                    storage_key,
                    vision_outputs.get(image_id),
                )
            resolved = resolved.replace(token, img_md)
        if resolved.strip():
            rendered_blocks.append(resolved.strip("\n\r").rstrip())
    return sanitize_markdown("\n\n".join(rendered_blocks))


def _validate_zip_container(raw: bytes, config: DocxParserConfig) -> None:
    if raw[:8] == _OLE_MAGIC:
        raise IngestionError(
            IngestionErrorCode.PARSE_FAILED,
            "Legacy or encrypted Word documents are not supported",
            retryable=False,
        )
    if raw[:4] != _ZIP_MAGIC:
        raise IngestionError(
            IngestionErrorCode.PARSE_FAILED,
            "Input is not a valid DOCX archive",
            retryable=False,
        )
    try:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            infos = zf.infolist()
            if len(infos) > config.max_zip_entries:
                raise IngestionError(
                    IngestionErrorCode.VALIDATION_ERROR,
                    f"DOCX archive exceeds maximum entry limit of {config.max_zip_entries}",
                    retryable=False,
                )
            total_uncompressed = 0
            names: set[str] = set()
            for info in infos:
                if info.flag_bits & 0x1:
                    raise IngestionError(
                        IngestionErrorCode.PARSE_FAILED,
                        "Encrypted DOCX archives are not supported",
                        retryable=False,
                    )
                names.add(info.filename)
                entry_actual = 0
                is_xml = info.filename.lower().endswith((".xml", ".rels"))
                xml_overlap = b""
                with zf.open(info) as entry:
                    # ZipExtFile normally stops at the header's file_size, which would hide
                    # trailing decompressed bytes when that header is spoofed downward.
                    if hasattr(entry, "_left"):
                        entry._left = max(entry._left, config.max_uncompressed_bytes + 1)
                    while chunk := entry.read(64 * 1024):
                        if is_xml:
                            xml_window = xml_overlap + chunk
                            lower_window = xml_window.lower()
                            if b"<!doctype" in lower_window or b"<!entity" in lower_window:
                                raise IngestionError(
                                    IngestionErrorCode.PARSE_FAILED,
                                    "DOCX XML contains disallowed DTD or entity declarations",
                                    retryable=False,
                                )
                            xml_overlap = xml_window[-31:]
                        entry_actual += len(chunk)
                        total_uncompressed += len(chunk)
                        if total_uncompressed > config.max_uncompressed_bytes:
                            raise IngestionError(
                                IngestionErrorCode.VALIDATION_ERROR,
                                "DOCX archive exceeds maximum uncompressed size",
                                retryable=False,
                            )
                        if info.compress_size > 0:
                            if entry_actual / info.compress_size > config.max_compression_ratio:
                                raise IngestionError(
                                    IngestionErrorCode.VALIDATION_ERROR,
                                    "DOCX archive exceeds maximum compression ratio",
                                    retryable=False,
                                )
                        elif entry_actual > 1024:
                            raise IngestionError(
                                IngestionErrorCode.VALIDATION_ERROR,
                                "DOCX archive contains suspicious uncompressed entry",
                                retryable=False,
                            )
                if entry_actual != info.file_size:
                    raise IngestionError(
                        IngestionErrorCode.VALIDATION_ERROR,
                        "DOCX archive contains inconsistent entry size",
                        retryable=False,
                    )
            if "word/document.xml" not in names:
                raise IngestionError(
                    IngestionErrorCode.PARSE_FAILED,
                    "DOCX archive is missing word/document.xml",
                    retryable=False,
                )
    except IngestionError:
        raise
    except (
        zipfile.BadZipFile,
        OSError,
        ValueError,
        RuntimeError,
        NotImplementedError,
        EOFError,
    ) as exc:
        raise IngestionError(
            IngestionErrorCode.PARSE_FAILED,
            "Input is not a valid DOCX archive",
            retryable=False,
        ) from exc


def _normalize_image_blob(
    blob: bytes,
    *,
    content_type: str,
    partname: str,
    extent_emu: tuple[int, int] | None,
    config: DocxParserConfig,
) -> tuple[bytes, str] | str | None:
    """Return ``(bytes, mime_type)``, a placeholder string, or ``None`` if decorative."""
    ct_lower = content_type.lower().split(";", 1)[0].strip()
    name_lower = partname.lower()
    if ct_lower in _VECTOR_CONTENT_TYPES or name_lower.endswith(_VECTOR_SUFFIXES):
        return UNSUPPORTED_IMAGE_PLACEHOLDER

    if extent_emu is not None:
        # 1 inch = 914400 EMU; skip tiny icons (< 16 px displayed at 96 DPI).
        disp_w = extent_emu[0] * 96.0 / 914400.0
        disp_h = extent_emu[1] * 96.0 / 914400.0
        if disp_w < 16.0 or disp_h < 16.0:
            return None

    with _PIL_LIMIT_LOCK:
        old_limit = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = config.max_image_pixels
        try:
            with Image.open(io.BytesIO(blob)) as img:
                oriented = ImageOps.exif_transpose(img)
                try:
                    width, height = oriented.size
                    if width * height > config.max_image_pixels:
                        raise IngestionError(
                            IngestionErrorCode.VALIDATION_ERROR,
                            "DOCX embedded image exceeds pixel limit",
                            retryable=False,
                        )
                    if width < config.min_image_px or height < config.min_image_px:
                        return None

                    fmt = (img.format or "PNG").upper()
                    target_mime = _RASTER_MIME_BY_FORMAT.get(fmt, "image/png")
                    needs_resize = max(width, height) > config.max_image_px
                    if (
                        fmt == "JPEG"
                        and not needs_resize
                        and oriented is img
                        and img.mode in ("RGB", "L")
                    ):
                        return blob, "image/jpeg"

                    working = oriented.copy()
                    try:
                        if needs_resize:
                            working.thumbnail((config.max_image_px, config.max_image_px))
                        if target_mime == "image/jpeg":
                            if working.mode not in ("RGB", "L"):
                                working = working.convert("RGB")
                            buf = io.BytesIO()
                            working.save(buf, format="JPEG", quality=85)
                            return buf.getvalue(), "image/jpeg"
                        if working.mode not in ("RGB", "RGBA", "L"):
                            working = working.convert("RGBA" if "A" in working.mode else "RGB")
                        buf = io.BytesIO()
                        working.save(buf, format="PNG")
                        return buf.getvalue(), "image/png"
                    finally:
                        working.close()
                finally:
                    if oriented is not img:
                        oriented.close()
        except IngestionError:
            raise
        except Image.DecompressionBombError as exc:
            raise IngestionError(
                IngestionErrorCode.VALIDATION_ERROR,
                "DOCX embedded image exceeds decompression limit",
                retryable=False,
            ) from exc
        except (UnidentifiedImageError, OSError, ValueError):
            return _UNREADABLE_IMAGE_PLACEHOLDER
        finally:
            Image.MAX_IMAGE_PIXELS = old_limit


class LightweightDocxParser:
    """Convert DOCX documents to clean Markdown without PyTorch, CUDA, or Docling."""

    def __init__(
        self,
        *,
        vision_client: VisionClient | None = None,
        image_store: ImageStore | None = None,
        config: DocxParserConfig = DocxParserConfig(),
    ) -> None:
        self._vision_client = vision_client
        self._image_store = image_store
        self._config = config

    def _extract_cpu_stage(self, raw: bytes, *, allow_ocr: bool) -> _DocxCpuResult:
        _validate_zip_container(raw, self._config)
        try:
            doc = open_docx_document(io.BytesIO(raw))
            walk = walk_docx_body(doc)
        except IngestionError:
            raise
        except (
            PackageNotFoundError,
            ValueError,
            KeyError,
            etree.XMLSyntaxError,
            zipfile.BadZipFile,
            OSError,
            RuntimeError,
            NotImplementedError,
            RecursionError,
        ) as exc:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Failed to parse DOCX document",
                retryable=False,
            ) from exc

        token_replacements: dict[str, str] = {}
        token_to_image_id: dict[str, str] = {}
        pending_images: list[_PendingDocxImage] = []
        seen_by_sha: dict[str, str] = {}
        skipped_over_cap = 0

        for raw_ref in walk.images:
            if len(pending_images) >= self._config.max_images_per_doc:
                token_replacements[raw_ref.token] = _IMAGE_LIMIT_PLACEHOLDER
                skipped_over_cap += 1
                continue

            related = getattr(raw_ref.part, "related_parts", {})
            target_part = related.get(raw_ref.rel_id)
            blob = getattr(target_part, "blob", None) if target_part is not None else None
            if not isinstance(blob, (bytes, bytearray)) or not blob:
                token_replacements[raw_ref.token] = ""
                continue

            raw_sha = hashlib.sha256(bytes(blob)).hexdigest()
            if raw_sha in seen_by_sha:
                token_to_image_id[raw_ref.token] = seen_by_sha[raw_sha]
                continue

            content_type = getattr(target_part, "content_type", "") or ""
            partname = str(getattr(target_part, "partname", "") or "")
            normalized = _normalize_image_blob(
                bytes(blob),
                content_type=content_type,
                partname=partname,
                extent_emu=raw_ref.extent_emu,
                config=self._config,
            )
            if normalized is None:
                token_replacements[raw_ref.token] = ""
                continue
            if isinstance(normalized, str):
                token_replacements[raw_ref.token] = normalized
                continue

            img_bytes, mime_type = normalized
            image_id = f"img{len(pending_images) + 1}"
            norm_sha = hashlib.sha256(img_bytes).hexdigest()
            seen_by_sha[raw_sha] = image_id
            token_to_image_id[raw_ref.token] = image_id
            pending_images.append(
                _PendingDocxImage(
                    image_id=image_id,
                    data=img_bytes,
                    mime_type=mime_type,
                    sha256=norm_sha,
                    context_hint=raw_ref.context_hint,
                )
            )

        if skipped_over_cap:
            logger.info(
                "Skipped %d DOCX images beyond max_images_per_doc=%d",
                skipped_over_cap,
                self._config.max_images_per_doc,
            )

        is_image_only = (
            walk.body_text_chars < self._config.min_text_chars and bool(pending_images)
        )
        if is_image_only and not allow_ocr:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Vision model is required for image-only DOCX documents",
                retryable=False,
            )

        return _DocxCpuResult(
            blocks=tuple(walk.blocks),
            token_replacements=token_replacements,
            token_to_image_id=token_to_image_id,
            pending_images=tuple(pending_images),
            is_image_only=is_image_only,
        )

    async def _run_vision_stage(
        self,
        cpu_result: _DocxCpuResult,
    ) -> dict[str, str]:
        if self._vision_client is None or not cpu_result.pending_images:
            return {}
        vision = self._vision_client

        async def _call(pending: _PendingDocxImage) -> tuple[str, str]:
            if cpu_result.is_image_only:
                text = await vision.ocr_page_to_markdown(
                    pending.data,
                    mime_type=pending.mime_type,
                )
            else:
                text = await vision.describe_image(
                    pending.data,
                    mime_type=pending.mime_type,
                    context_hint=pending.context_hint,
                )
            return pending.image_id, text

        coros: list[Awaitable[tuple[str, str]]] = [
            _call(pending) for pending in cpu_result.pending_images
        ]
        results = await gather_checked(coros)
        return dict(results)

    async def parse(self, raw: bytes, *, source: IngestionSource) -> ParsedDocument:
        """Parse raw DOCX bytes into structured Markdown and extracted image references."""
        cpu_result = await asyncio.to_thread(
            self._extract_cpu_stage,
            raw,
            allow_ocr=self._vision_client is not None,
        )

        # Run Vision calls before mutating ImageStore so retries remain non-destructive.
        vision_outputs = await self._run_vision_stage(cpu_result)

        has_non_empty_blocks = any(
            b.strip() and not b.strip().startswith("[[DOCX_IMG:")
            for b in cpu_result.blocks
        )
        if not has_non_empty_blocks and not cpu_result.pending_images:
            raise IngestionError(
                IngestionErrorCode.EMPTY_CONTENT,
                "DOCX contains no extractable text",
                retryable=False,
            )

        precheck_markdown = _render_markdown(cpu_result, vision_outputs, None)
        if not precheck_markdown:
            raise IngestionError(
                IngestionErrorCode.EMPTY_CONTENT,
                "DOCX contains no extractable text",
                retryable=False,
            )
        if len(precheck_markdown) > self._config.max_extracted_chars:
            raise IngestionError(
                IngestionErrorCode.VALIDATION_ERROR,
                f"Extracted Markdown exceeds maximum length of "
                f"{self._config.max_extracted_chars} characters",
                retryable=False,
            )

        if self._image_store is not None:
            try:
                await self._image_store.delete_source(
                    workspace_id=source.workspace_id,
                    source_id=source.source_id,
                )
            except ValueError as exc:
                raise IngestionError(
                    IngestionErrorCode.VALIDATION_ERROR,
                    str(exc),
                    retryable=False,
                ) from exc
            except OSError as exc:
                raise IngestionError(
                    IngestionErrorCode.PARSE_FAILED,
                    "Failed to clear existing images",
                    retryable=True,
                ) from exc

        in_flight_saves: list[asyncio.Task[str]] = []

        async def _save_image(pending: _PendingDocxImage) -> ExtractedImageRef:
            ext = ".jpg" if pending.mime_type == "image/jpeg" else ".png"
            if self._image_store is not None:
                try:
                    save_task = asyncio.create_task(
                        self._image_store.save(
                            workspace_id=source.workspace_id,
                            source_id=source.source_id,
                            image_id=pending.image_id,
                            data=pending.data,
                            mime_type=pending.mime_type,
                        )
                    )
                    in_flight_saves.append(save_task)
                    storage_key = await asyncio.shield(save_task)
                except ValueError as exc:
                    raise IngestionError(
                        IngestionErrorCode.VALIDATION_ERROR,
                        str(exc),
                        retryable=False,
                    ) from exc
                except OSError as exc:
                    raise IngestionError(
                        IngestionErrorCode.PARSE_FAILED,
                        "Failed to persist extracted image",
                        retryable=True,
                    ) from exc
            else:
                storage_key = f"memory://{pending.image_id}{ext}"

            desc = None if cpu_result.is_image_only else vision_outputs.get(pending.image_id)
            return ExtractedImageRef(
                image_id=pending.image_id,
                page_number=1,
                storage_key=storage_key,
                mime_type=pending.mime_type,
                sha256=pending.sha256,
                description=desc,
            )

        try:
            saved_refs = await gather_checked(
                [_save_image(p) for p in cpu_result.pending_images]
            )
            ref_by_id = {ref.image_id: ref for ref in saved_refs}
            markdown = _render_markdown(cpu_result, vision_outputs, ref_by_id)
            if not markdown:
                raise IngestionError(
                    IngestionErrorCode.EMPTY_CONTENT,
                    "DOCX contains no extractable text",
                    retryable=False,
                )
            if len(markdown) > self._config.max_extracted_chars:
                raise IngestionError(
                    IngestionErrorCode.VALIDATION_ERROR,
                    f"Extracted Markdown exceeds maximum length of "
                    f"{self._config.max_extracted_chars} characters",
                    retryable=False,
                )
            return ParsedDocument(
                text=markdown,
                page_count=None,
                page_routes=(),
                images=tuple(saved_refs),
            )
        except BaseException:
            if self._image_store is not None:
                if in_flight_saves:
                    with contextlib.suppress(BaseException):
                        await asyncio.shield(
                            asyncio.gather(*in_flight_saves, return_exceptions=True)
                        )
                with contextlib.suppress(Exception):
                    await asyncio.shield(
                        self._image_store.delete_source(
                            workspace_id=source.workspace_id,
                            source_id=source.source_id,
                        )
                    )
            raise
