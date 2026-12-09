# Feature brief: Document parsers — PDF (Part 1) & DOCX (Part 2) (Task 2.7)

- **Status:** In Progress (Part 1 merged in #152; Part 2 DOCX in review in #156)
- **Created:** 2026-12-07 · **Plan:** [plan.md](plan.md) · **Issue:** [#29](https://github.com/FelOps-platform/felops-ai/issues/29)

## Context & goal

Workspaces need to upload both PDF and DOCX documents as knowledge sources for their customer-support agents, including English and Arabic business documents containing headings, lists, tables, scanned/image-only pages, and embedded diagrams or screenshots. Prior to Task `2.7`, `IngestionPipeline` only ingested inline `text` and `txt` files and rejected `pdf` and `docx` sources with `unsupported_type`.

This work adds lightweight, CPU-friendly PDF (Part 1, `#152`) and DOCX (Part 2, `#156`) ingestion pipelines (no PyTorch, CUDA, or Docling dependency in V1) that convert documents into structured Markdown—preserving headings, lists, tables, direct Arabic Unicode text in digital DOCX, Arabic/scanned Vision OCR, and inline image descriptions—behind swappable ports (`DocumentParser`, `VisionClient`, `ImageStore`) so heavier parsers or cloud storage can replace V1 adapters later via config.

- **Product constraints:**
  - **No heavy ML runtime:** No PyTorch, CUDA, or multi-gigabyte local model weights; parsing must stay lightweight on CPU and run off the FastAPI event loop.
  - **Permissive open-source licensing only:** Exclude AGPL-licensed libraries (such as PyMuPDF / `pymupdf4llm`).
  - **Swappable storage seam for images:** V1 saves extracted images to local disk, but docs and code must state explicitly that production is expected to swap in object storage (cloud S3 or self-hosted MinIO) or Postgres behind the storage port.

## Non-goals

- **Docling or local deep-learning layout/OCR models:** Deferred; the `DocumentParser` port keeps Docling pluggable later without changing pipeline orchestration.
- **Heading-aware chunking and Arabic normalization:** Owned by tasks `3.12` and `4.9`; this task outputs clean Markdown that those tasks will consume directly.
- **Serving extracted images back in chat citations or public APIs:** No new public endpoint or citation schema change in V1.
- **Complex multi-column magazine/newspaper reflow:** V1 targets standard single-column business documents, policies, invoices, and manuals.
- **Ingestion status persistence, retry endpoint, and deletion API:** Owned by task `3.11` (though the image store exposes a `delete_source` method ready for it).

## User flows

1. **Ingest a digital English PDF:** Backend posts `POST /workspaces/{workspace_id}/knowledge-sources` with `type: "pdf"` and a presigned URL `ref`. The AI Service fetches the PDF, classifies pages as digital, extracts headings, paragraphs, GFM Markdown tables, and embedded images (saving images to workspace-scoped storage and inserting Vision API descriptions inline), then chunks, embeds, and upserts vectors to Qdrant and marks the source `ready`.
2. **Ingest an Arabic or scanned PDF:** Backend submits a scanned PDF or an Arabic PDF. The page classifier routes scanned and Arabic pages through page rendering and the configured Vision LLM API to produce clean RTL-safe Markdown (including headings and tables), then chunks, embeds, and indexes it in Qdrant.
3. **Ingest a digital PDF when no Vision API key is configured:** The parser extracts digital text, headings, and tables normally, saves embedded images, and inserts an `[Image omitted: vision model not configured]` placeholder inline instead of failing the whole document.
4. **Ingest a digital English or Arabic DOCX:** Backend submits `type: "docx"` with a presigned URL `ref`. The AI Service fetches the DOCX, extracts headings, numbered/bulleted lists, GFM tables, and direct logical Arabic/English Unicode text (no Vision OCR needed for digital Arabic DOCX), stores deduplicated embedded raster images via `ImageStore` and inserts Vision captions inline, then chunks, embeds, upserts to Qdrant, and marks the source `ready`.
5. **Ingest an image-only or scanned DOCX:** When a DOCX has fewer than the text threshold of extractable characters and contains embedded images, images route to `VisionClient.ocr_page_to_markdown` to produce Markdown (or fail cleanly with `parse_failed`, `retryable=False` if Vision is unconfigured).
6. **Ingest a digital DOCX when no Vision API key is configured:** The parser extracts digital text, headings, lists, and tables normally, persists embedded raster images, and inserts `[Image omitted: vision model not configured]` inline so ingestion still succeeds.

## Acceptance criteria

- [x] **AC-1 (Digital PDF to Markdown):** Submitting a valid digital English PDF via `POST /workspaces/{workspace_id}/knowledge-sources` transitions the source to `ready` with `chunks >= 1`, indexing Markdown that preserves heading hierarchy (`#`/`##`/`###`) and paragraphs under `NameSpace(workspace_id, agent_id, source_id)` with workspace isolation intact.
- [x] **AC-2 (Tables as Markdown):** Tables on digital PDF pages are extracted into GitHub-Flavored Markdown pipe tables placed inline at their page position, without duplicating table cell text in surrounding paragraphs.
- [x] **AC-3 (Embedded images extracted, stored, and described inline):** Significant embedded images on digital pages are saved via `ImageStore` scoped to `(workspace_id, source_id)` and described via `VisionClient`, with descriptions inserted inline at the image's vertical position; when Vision is unconfigured, an `[Image omitted: vision model not configured]` placeholder is inserted instead and ingestion still succeeds.
- [x] **AC-4 (Scanned and Arabic pages via Vision OCR):** Pages classified as scanned/image-only or Arabic/garbled are rendered to PNG and converted to Markdown via `VisionClient`; if Vision is unconfigured when a page requires OCR, ingestion fails cleanly with `error: "parse_failed"` (`retryable=False`).
- [x] **AC-5 (Safe binary fetching and bounds):** Fetching a PDF enforces SSRF protections (HTTPS-only by default, host allowlist, prohibited IP blocking, no redirects, no URL credentials, `Accept-Encoding: identity`, and `total_timeout_seconds`), accepts `application/pdf` as well as opaque S3 `application/octet-stream` / `binary/octet-stream` PDFs verified via `Content-Disposition` filename or `%PDF-` magic header (without requiring `.pdf` in the URL path) up to the configured PDF byte limit (default 20 MB), rejects non-PDF HTTP `Content-Type` responses with `fetch_failed`, rejects oversized or over-page-cap PDFs with `validation_error`, and rejects corrupt, encrypted, or spoofed PDF byte streams (failing the `%PDF-` header check) with `parse_failed` without leaking `ref` or credentials in logs or responses.
- [x] **AC-6 (Transient failure recovery and cleanup):** Transient Vision API errors (timeout, 429, 5xx) map to `IngestionResult(status="failed", error="parse_failed", retryable=True)`, and any partial images written to `ImageStore` for that `(workspace_id, source_id)` are cleaned up on failure.
- [x] **AC-7 (Event-loop safety and swap seams):** PDF parsing runs off the asyncio event loop, respects configured page/image/concurrency caps, and sits behind `ports/ingestion.py` Protocols (`DocumentParser`, `VisionClient`, `ImageStore`) with zero layer-contract violations (`lint-imports` green).
- [x] **AC-8 (Digital EN/AR DOCX to Markdown without Arabic OCR):** Submitting a valid digital English or Arabic DOCX via `POST /workspaces/{workspace_id}/knowledge-sources` transitions the source to `ready` with `chunks >= 1`, preserving heading hierarchy, paragraphs, and direct logical Arabic Unicode text under `NameSpace(workspace_id, agent_id, source_id)` without requiring Vision OCR for digital Arabic DOCX.
- [x] **AC-9 (DOCX tables, lists, and image handling):** DOCX bullet/numbered lists and tables convert cleanly to Markdown (GFM pipe tables with plain-text fallback for irregular/non-GFM tables, excluding tracked deletions and hidden text); deduplicated embedded raster images are persisted in `ImageStore` scoped to `(workspace_id, source_id)` and captioned inline via `VisionClient` (with `[Image omitted: vision model not configured]` fallback on digital DOCX when Vision is unconfigured), vector drawings emit an unsupported-image placeholder, external linked images are ignored, and image-only/scanned DOCX pages route through Vision OCR (failing cleanly with `parse_failed` when Vision is unconfigured).
- [x] **AC-10 (DOCX safe fetching, security bounds, and non-destructive cleanup):** Fetching a DOCX enforces SSRF protections, accepts OOXML DOCX as well as opaque S3 `application/octet-stream`, `binary/octet-stream`, and `application/zip` responses validated via `Content-Disposition` or ZIP magic header up to the configured DOCX byte cap (default 20 MB), rejects ZIP bombs/spoofed entry sizes/over-limit archives with `validation_error`, rejects DTD/entity payloads, legacy/encrypted OLE Word files, and corrupt archives with `parse_failed`, enforces extracted-character limits before persisting images, and cleans up partial images non-destructively on parse failure or cancellation.

## References

- [Execution Plan — Task 2.7](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [AI System Design & Architecture §5 & §8.5](../../new_version/ai_system_design_and_architecture.md)
- [AI Service Integration Contract §6](../../new_version/ai-service-contract.md)
- [ADR-0001 Ports-and-adapters layering](../../adr/ADR-0001-ports-and-adapters-layering.md)
- [ADR-0002 Workspace isolation](../../adr/ADR-0002-workspace-isolation.md)
- [ADR-0007 Lightweight CPU PDF/DOCX parsers, external Vision OCR, and interim ImageStore](../../adr/ADR-0007-lightweight-pdf-vision-and-image-store.md)

## Open decisions

None.
