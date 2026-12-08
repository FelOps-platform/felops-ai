"""Lightweight CPU PDF parser using pdfplumber, pypdfium2, and optional VisionClient."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import logging
import math
import struct
import threading
import zlib
from collections.abc import Awaitable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import pdfplumber
import pypdfium2
from pdfminer.pdfdocument import PDFEncryptionError
from pdfminer.pdfexceptions import PDFException
from pdfplumber.utils.exceptions import MalformedPDFException, PdfminerException
from PIL import Image
from pypdfium2 import PdfiumError

from felops.adapters.ingestion._pdf_config import PdfParserConfig
from felops.adapters.ingestion._pdf_layout import (
    BBox,
    PageElement,
    classify_page,
    compute_body_font_size,
    extract_tables_and_bboxes,
    extract_text_blocks,
    sanitize_markdown,
)
from felops.domain.ingestion import (
    ExtractedImageRef,
    IngestionError,
    IngestionErrorCode,
    IngestionSource,
    PageRoute,
    ParsedDocument,
)
from felops.ports.ingestion import ImageStore, VisionClient

__all__ = ["LightweightPdfParser", "PdfParserConfig"]

logger = logging.getLogger(__name__)

_PDF_MAGIC = b"%PDF-"
_MAX_OCR_RENDER_PX = 2048
_MAX_RENDER_PIXELS = 25_000_000
_MAX_BUFFERED_PNG_BYTES = 64 * 1024 * 1024
_OMITTED_IMAGE_NOTE = "[Image omitted: vision model not configured]"
# PDFium (libpdfium.so + pypdfium2's global ObjectTracker) is not thread-safe.
_PDFIUM_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class _PendingImage:
    image_id: str
    page_number: int
    top: float
    x0: float
    png_bytes: bytes
    sha256: str
    context_hint: str | None


@dataclass(frozen=True, slots=True)
class _ExtractedPagePlan:
    page_number: int
    route: PageRoute
    elements: tuple[PageElement, ...] = ()
    pending_images: tuple[_PendingImage, ...] = ()
    ocr_png_bytes: bytes | None = None


@dataclass(frozen=True, slots=True)
class _CpuExtractionResult:
    page_count: int
    page_routes: tuple[PageRoute, ...]
    pages: tuple[_ExtractedPagePlan, ...]


def _bbox_iou(a: BBox, b: BBox) -> float:
    ax0, atop, ax1, abottom = a
    bx0, btop, bx1, bbottom = b
    ix0 = max(ax0, bx0)
    itop = max(atop, btop)
    ix1 = min(ax1, bx1)
    ibottom = min(abottom, bbottom)
    if ix1 <= ix0 or ibottom <= itop:
        return 0.0
    inter = (ix1 - ix0) * (ibottom - itop)
    area_a = max(0.0, ax1 - ax0) * max(0.0, abottom - atop)
    area_b = max(0.0, bx1 - bx0) * max(0.0, bbottom - btop)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _effective_render_box(page: Any) -> BBox:
    mb_raw = getattr(page, "mediabox", None) or page.bbox
    cb_raw = getattr(page, "cropbox", None) or mb_raw
    mb = (float(mb_raw[0]), float(mb_raw[1]), float(mb_raw[2]), float(mb_raw[3]))
    cb = (float(cb_raw[0]), float(cb_raw[1]), float(cb_raw[2]), float(cb_raw[3]))
    if not all(math.isfinite(v) for v in (*mb, *cb)):
        raise IngestionError(
            IngestionErrorCode.PARSE_FAILED,
            "PDF page has invalid dimensions",
            retryable=False,
        )
    x0 = max(mb[0], cb[0])
    top = max(mb[1], cb[1])
    x1 = min(mb[2], cb[2])
    bottom = min(mb[3], cb[3])
    if x1 <= x0 or bottom <= top:
        x0, top, x1, bottom = mb
    if x1 <= x0 or bottom <= top:
        raise IngestionError(
            IngestionErrorCode.PARSE_FAILED,
            "PDF page has invalid dimensions",
            retryable=False,
        )
    return (x0, top, x1, bottom)


def _render_page_pil(pdfium_doc: pypdfium2.PdfDocument, page_index: int, dpi: int) -> Any:
    pdf_page = pdfium_doc[page_index]
    try:
        width, height = pdf_page.get_size()
        if not (math.isfinite(width) and math.isfinite(height) and width > 0 and height > 0):
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "PDF page has invalid dimensions",
                retryable=False,
            )
        scale = dpi / 72.0
        max_dim = max(width, height, 1.0)
        if max_dim * scale > _MAX_OCR_RENDER_PX:
            scale = _MAX_OCR_RENDER_PX / max_dim
        est_pixels = max(1, math.ceil(width * scale)) * max(1, math.ceil(height * scale))
        if est_pixels > _MAX_RENDER_PIXELS:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Rendered PDF page exceeds pixel limit",
                retryable=False,
            )
        bitmap = pdf_page.render(scale=scale)
        try:
            raw_pil = bitmap.to_pil()
            try:
                if raw_pil.width < 1 or raw_pil.height < 1:
                    raise IngestionError(
                        IngestionErrorCode.PARSE_FAILED,
                        "Rendered PDF page is empty",
                        retryable=False,
                    )
                if raw_pil.width * raw_pil.height > _MAX_RENDER_PIXELS:
                    raise IngestionError(
                        IngestionErrorCode.PARSE_FAILED,
                        "Rendered PDF page exceeds pixel limit",
                        retryable=False,
                    )
                return raw_pil.convert("RGB")
            finally:
                raw_pil.close()
        finally:
            bitmap.close()
    finally:
        pdf_page.close()


def _render_single_page_pil(raw: bytes, page_index: int, dpi: int) -> Any:
    with _PDFIUM_LOCK:
        pdfium_doc = pypdfium2.PdfDocument(raw)
        try:
            return _render_page_pil(pdfium_doc, page_index, dpi)
        finally:
            with contextlib.suppress(Exception):
                pdfium_doc.close()


def _pil_to_png_bytes(pil_img: Any) -> bytes:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def _is_password_error(exc: Exception) -> bool:
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, PDFEncryptionError):
            return True
        msg = str(cur).lower()
        if "password" in msg or "encrypted" in msg:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


_T = TypeVar("_T")


async def _gather_checked(coros: Sequence[Awaitable[_T]]) -> list[_T]:
    """Await all tasks so in-flight disk writes settle before error cleanup runs."""
    results = await asyncio.gather(*coros, return_exceptions=True)
    for item in results:
        if isinstance(item, BaseException):
            raise item
    return results  # type: ignore[return-value]


class LightweightPdfParser:
    """Convert PDF documents to clean Markdown without PyTorch, CUDA, or Docling."""

    def __init__(
        self,
        *,
        vision_client: VisionClient | None = None,
        image_store: ImageStore | None = None,
        config: PdfParserConfig = PdfParserConfig(),
    ) -> None:
        self._vision_client = vision_client
        self._image_store = image_store
        self._config = config

    def _select_kept_images(
        self,
        page: Any,
        *,
        remaining_doc_budget: int,
    ) -> list[BBox]:
        if self._config.max_images_per_page <= 0 or remaining_doc_budget <= 0:
            return []
        page_area = (
            float(page.width) * float(page.height) if page.width > 0 and page.height > 0 else 1.0
        )
        dpi_scale = self._config.render_dpi / 72.0
        kept: list[BBox] = []
        ordered_images = sorted(
            page.images or (),
            key=lambda im: (float(im["top"]), float(im["x0"])),
        )
        for img in ordered_images:
            if len(kept) >= self._config.max_images_per_page or len(kept) >= remaining_doc_budget:
                break
            width_pt = float(img["width"])
            height_pt = float(img["height"])
            if width_pt <= 0 or height_pt <= 0:
                continue
            width_px = width_pt * dpi_scale
            height_px = height_pt * dpi_scale
            area_ratio = (width_pt * height_pt) / page_area
            if (
                width_px < self._config.min_image_px
                or height_px < self._config.min_image_px
                or area_ratio < self._config.min_image_area_ratio
            ):
                continue
            candidate = (
                float(img["x0"]),
                float(img["top"]),
                float(img["x1"]),
                float(img["bottom"]),
            )
            # Skip duplicate overlay/alpha-mask XObjects covering the exact same figure.
            if any(_bbox_iou(candidate, existing) >= 0.9 for existing in kept):
                continue
            kept.append(candidate)
        return kept

    def _crop_digital_images(
        self,
        *,
        rendered: Any,
        render_box: BBox,
        page_index: int,
        image_bboxes: list[BBox],
        context_hint: str | None,
    ) -> list[_PendingImage]:
        if not image_bboxes:
            return []
        pil_w, pil_h = rendered.size
        bx0, btop, bx1, bbottom = render_box
        bw = max(bx1 - bx0, 1.0)
        bh = max(bbottom - btop, 1.0)
        pending: list[_PendingImage] = []
        for img_idx, (ix0, itop, ix1, ibottom) in enumerate(image_bboxes, start=1):
            left = max(0, min(pil_w, math.floor(((ix0 - bx0) / bw) * pil_w)))
            upper = max(0, min(pil_h, math.floor(((itop - btop) / bh) * pil_h)))
            right = max(0, min(pil_w, math.ceil(((ix1 - bx0) / bw) * pil_w)))
            lower = max(0, min(pil_h, math.ceil(((ibottom - btop) / bh) * pil_h)))
            if right <= left or lower <= upper:
                continue
            cropped = rendered.crop((left, upper, right, lower))
            try:
                png_bytes = _pil_to_png_bytes(cropped)
            finally:
                cropped.close()
            image_id = f"p{page_index + 1}_img{img_idx}"
            sha256 = hashlib.sha256(png_bytes).hexdigest()
            pending.append(
                _PendingImage(
                    image_id=image_id,
                    page_number=page_index + 1,
                    top=itop,
                    x0=ix0,
                    png_bytes=png_bytes,
                    sha256=sha256,
                    context_hint=context_hint,
                )
            )
        return pending

    def _extract_cpu_stage(self, raw: bytes, *, allow_ocr: bool) -> _CpuExtractionResult:
        if _PDF_MAGIC not in raw[:1024]:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Input is not a valid PDF",
                retryable=False,
            )

        try:
            page_extractions: list[
                tuple[int, PageRoute, list[PageElement], list[BBox], BBox, str | None]
            ] = []
            with pdfplumber.open(io.BytesIO(raw)) as pdf:
                page_count = len(pdf.pages)
                if page_count == 0:
                    raise IngestionError(
                        IngestionErrorCode.EMPTY_CONTENT,
                        "PDF contains no pages",
                        retryable=False,
                    )
                if page_count > self._config.max_pages:
                    raise IngestionError(
                        IngestionErrorCode.VALIDATION_ERROR,
                        f"PDF exceeds maximum page limit of {self._config.max_pages}",
                        retryable=False,
                    )
                render_boxes: list[BBox] = []
                for page in pdf.pages:
                    pw = float(page.width)
                    ph = float(page.height)
                    if not (math.isfinite(pw) and math.isfinite(ph) and pw > 0 and ph > 0):
                        raise IngestionError(
                            IngestionErrorCode.PARSE_FAILED,
                            "PDF page has invalid dimensions",
                            retryable=False,
                        )
                    render_boxes.append(_effective_render_box(page))

                thresholds = self._config.to_classifier_thresholds()
                routes = tuple(classify_page(page, thresholds) for page in pdf.pages)
                if not allow_ocr and any(
                    route in (PageRoute.OCR_SCANNED, PageRoute.OCR_ARABIC) for route in routes
                ):
                    raise IngestionError(
                        IngestionErrorCode.PARSE_FAILED,
                        "Vision model is required for scanned or Arabic PDF pages",
                        retryable=False,
                    )

                body_size = compute_body_font_size(pdf.pages, routes)
                remaining_doc_images = self._config.max_images_per_doc
                cumulative_digital_chars = 0
                for page_index, (page, route, render_box) in enumerate(
                    zip(pdf.pages, routes, render_boxes, strict=True)
                ):
                    if route is PageRoute.EMPTY:
                        page.flush_cache()
                        page_extractions.append((page_index, route, [], [], render_box, None))
                        continue
                    if route in (PageRoute.OCR_SCANNED, PageRoute.OCR_ARABIC):
                        page.flush_cache()
                        page_extractions.append((page_index, route, [], [], render_box, None))
                        continue

                    table_elements, table_bboxes = extract_tables_and_bboxes(page)
                    text_elements = extract_text_blocks(
                        page,
                        body_size=body_size,
                        exclude_bboxes=table_bboxes,
                    )
                    elements = table_elements + text_elements
                    page_text = sanitize_markdown("\n\n".join(el.markdown for el in elements))
                    cumulative_digital_chars += len(page_text)
                    if cumulative_digital_chars > self._config.max_extracted_chars:
                        raise IngestionError(
                            IngestionErrorCode.VALIDATION_ERROR,
                            f"Extracted Markdown exceeds maximum length of "
                            f"{self._config.max_extracted_chars} characters",
                            retryable=False,
                        )
                    hint = text_elements[0].markdown[:200] if text_elements else None
                    kept_bboxes = self._select_kept_images(
                        page, remaining_doc_budget=remaining_doc_images
                    )
                    remaining_doc_images -= len(kept_bboxes)
                    page.flush_cache()
                    page_extractions.append(
                        (
                            page_index,
                            route,
                            elements,
                            kept_bboxes,
                            render_box,
                            hint,
                        )
                    )

            plans: list[_ExtractedPagePlan] = []
            buffered_png_bytes = 0
            for (
                page_index,
                route,
                elements,
                kept_bboxes,
                render_box,
                hint,
            ) in page_extractions:
                if route is PageRoute.EMPTY:
                    plans.append(_ExtractedPagePlan(page_number=page_index + 1, route=route))
                elif route in (PageRoute.OCR_SCANNED, PageRoute.OCR_ARABIC):
                    rendered = _render_single_page_pil(raw, page_index, self._config.render_dpi)
                    try:
                        ocr_png = _pil_to_png_bytes(rendered)
                    finally:
                        rendered.close()
                    buffered_png_bytes += len(ocr_png)
                    if buffered_png_bytes > _MAX_BUFFERED_PNG_BYTES:
                        raise IngestionError(
                            IngestionErrorCode.VALIDATION_ERROR,
                            "Rendered PDF images exceed maximum buffer limit",
                            retryable=False,
                        )
                    plans.append(
                        _ExtractedPagePlan(
                            page_number=page_index + 1,
                            route=route,
                            ocr_png_bytes=ocr_png,
                        )
                    )
                else:
                    pending_images: list[_PendingImage] = []
                    if kept_bboxes:
                        rendered = _render_single_page_pil(raw, page_index, self._config.render_dpi)
                        try:
                            pending_images = self._crop_digital_images(
                                rendered=rendered,
                                render_box=render_box,
                                page_index=page_index,
                                image_bboxes=kept_bboxes,
                                context_hint=hint,
                            )
                        finally:
                            rendered.close()
                        buffered_png_bytes += sum(len(img.png_bytes) for img in pending_images)
                        if buffered_png_bytes > _MAX_BUFFERED_PNG_BYTES:
                            raise IngestionError(
                                IngestionErrorCode.VALIDATION_ERROR,
                                "Rendered PDF images exceed maximum buffer limit",
                                retryable=False,
                            )
                    plans.append(
                        _ExtractedPagePlan(
                            page_number=page_index + 1,
                            route=route,
                            elements=tuple(elements),
                            pending_images=tuple(pending_images),
                        )
                    )
            return _CpuExtractionResult(
                page_count=page_count,
                page_routes=routes,
                pages=tuple(plans),
            )
        except IngestionError:
            raise
        except (
            PdfminerException,
            MalformedPDFException,
            PDFException,
            PdfiumError,
            Image.DecompressionBombError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            struct.error,
            zlib.error,
            OSError,
            RecursionError,
        ) as exc:
            message = (
                "Encrypted or password-protected PDFs are not supported"
                if _is_password_error(exc)
                else "Failed to parse PDF document"
            )
            raise IngestionError(IngestionErrorCode.PARSE_FAILED, message, retryable=False) from exc

    async def _resolve_digital_page(
        self,
        plan: _ExtractedPagePlan,
        *,
        source: IngestionSource,
    ) -> tuple[str, list[ExtractedImageRef]]:
        elements: list[PageElement] = list(plan.elements)
        image_refs: list[ExtractedImageRef] = []

        async def _process_image(pending: _PendingImage) -> tuple[PageElement, ExtractedImageRef]:
            if self._image_store is not None:
                storage_key = await self._image_store.save(
                    workspace_id=source.workspace_id,
                    source_id=source.source_id,
                    image_id=pending.image_id,
                    data=pending.png_bytes,
                    mime_type="image/png",
                )
            else:
                storage_key = f"memory://{pending.image_id}.png"

            description: str | None = None
            if self._vision_client is not None:
                description = await self._vision_client.describe_image(
                    pending.png_bytes,
                    mime_type="image/png",
                    context_hint=pending.context_hint,
                )
                block = (
                    f"![Image {pending.image_id}]({storage_key})\n"
                    f"> Image description: {description.strip()}"
                )
            else:
                block = f"![Image {pending.image_id}]({storage_key})\n> {_OMITTED_IMAGE_NOTE}"

            ref = ExtractedImageRef(
                image_id=pending.image_id,
                page_number=pending.page_number,
                storage_key=storage_key,
                mime_type="image/png",
                sha256=pending.sha256,
                description=description,
            )
            return PageElement(top=pending.top, x0=pending.x0, markdown=block), ref

        if plan.pending_images:
            resolved = await _gather_checked(
                [_process_image(pending) for pending in plan.pending_images]
            )
            for element, ref in resolved:
                elements.append(element)
                image_refs.append(ref)

        elements.sort(key=lambda el: (el.top, el.x0))
        page_md = "\n\n".join(el.markdown for el in elements if el.markdown.strip())
        return page_md, image_refs

    async def parse(self, raw: bytes, *, source: IngestionSource) -> ParsedDocument:
        """Parse raw PDF bytes into structured Markdown and extracted image references."""
        cpu_result = await asyncio.to_thread(
            self._extract_cpu_stage,
            raw,
            allow_ocr=self._vision_client is not None,
        )

        # Clear any stale images from an earlier attempt on this source_id before saving new ones.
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

        try:
            async def _resolve_page(
                plan: _ExtractedPagePlan,
            ) -> tuple[str, list[ExtractedImageRef]]:
                if plan.route is PageRoute.EMPTY:
                    return "", []
                if plan.route in (PageRoute.OCR_SCANNED, PageRoute.OCR_ARABIC):
                    assert self._vision_client is not None
                    assert plan.ocr_png_bytes is not None
                    hint = "ar" if plan.route is PageRoute.OCR_ARABIC else None
                    md = await self._vision_client.ocr_page_to_markdown(
                        plan.ocr_png_bytes,
                        mime_type="image/png",
                        language_hint=hint,
                    )
                    return md, []
                return await self._resolve_digital_page(plan, source=source)

            resolved_pages = await _gather_checked(
                [_resolve_page(plan) for plan in cpu_result.pages]
            )
            page_texts: list[str] = []
            all_images: list[ExtractedImageRef] = []
            for page_md, refs in resolved_pages:
                if page_md.strip():
                    page_texts.append(page_md.strip())
                all_images.extend(refs)

            markdown = sanitize_markdown("\n\n".join(page_texts))
            if not markdown:
                raise IngestionError(
                    IngestionErrorCode.EMPTY_CONTENT,
                    "PDF contains no extractable text",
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
                page_count=cpu_result.page_count,
                page_routes=cpu_result.page_routes,
                images=tuple(all_images),
            )
        except Exception:
            if self._image_store is not None:
                with contextlib.suppress(Exception):
                    await self._image_store.delete_source(
                        workspace_id=source.workspace_id,
                        source_id=source.source_id,
                    )
            raise
