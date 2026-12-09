# ADR-0007: Lightweight CPU PDF parser, external Vision OCR, and interim ImageStore

Status: Accepted
Date: 2026-12-08
Deciders: Ahmed Hasan (author of PR #152); reviewed by Gamal Osama
Area: architecture, data, security, dependencies, deployment

## Context

Execution Plan Task `2.7` originally planned `Docling` or `Unstructured` for PDF and DOCX extraction ([Design §3](../new_version/ai_system_design_and_architecture.md)). Shipping Docling pulls PyTorch, CUDA runtime wheels, and multi-gigabyte layout/OCR model weights into the API container image, inflating build size and CPU memory pressure on dev and single-node deployments. Evaluating lighter alternatives exposed two constraints:

- **Licensing:** PyMuPDF / `pymupdf4llm` is AGPL-3.0 licensed, which is incompatible with the service's permissive open-source dependency requirements without a commercial license.
- **Arabic RTL and Markdown fidelity:** Tesseract OCR adds OS `apt` dependencies (Tesseract/Ghostscript binaries) to `docker/Dockerfile` and produces degraded Arabic right-to-left word order and broken Markdown structure for headings and tables.

At the same time, extracting significant embedded images from digital PDFs requires workspace-scoped image persistence in V1 without blocking Task `2.7` on cloud object-storage provisioning, while leaving the storage backend swappable behind a port.

## Decision

- **Four ingestion ports (`src/felops/ports/ingestion.py`):** Introduce `SourceFetcher`, `DocumentParser`, `VisionClient`, and `ImageStore` Protocols so `IngestionPipeline` (`src/felops/services/ingestion/pipeline.py`) remains decoupled from HTTP, PDF, Vision LLM, and filesystem libraries in line with [ADR-0001](ADR-0001-ports-and-adapters-layering.md). `ParsedDocument.page_count` (`src/felops/domain/ingestion.py`) is `int | None = None` so future DOCX (Part 2) and web URL (Task `2.8`) parsers do not fabricate page counts.
- **SSRF-safe binary and opaque S3 fetching (`src/felops/adapters/ingestion/fetcher.py`):** Provide `HttpSourceFetcher` as the primary fetcher supporting both text and binary PDF streams (including opaque S3 `application/octet-stream` / `binary/octet-stream` responses validated via `Content-Disposition` filename or `%PDF-` magic header without requiring `.pdf` in the URL path), sending `Accept-Encoding: identity` and enforcing `total_timeout_seconds`, HTTPS-by-default, host allowlists, non-public IP checks, redirect blocking, and `max_pdf_bytes` (default 20 MB).
- **Lightweight CPU PDF parser (`src/felops/adapters/ingestion/pdf_parser.py`, `_pdf_layout.py`):** Implement `LightweightPdfParser` over `pdfplumber` (MIT), `pypdfium2` (BSD-3-Clause), and `pillow` (MIT-CMU) with zero PyTorch, CUDA, or OS binary dependencies. Run synchronous `pdfplumber` and PDFium work off the asyncio event loop via `asyncio.to_thread`, serializing non-thread-safe PDFium C / `ObjectTracker` calls with `_PDFIUM_LOCK`.
- **Page classification and external Vision OCR (`src/felops/adapters/ingestion/vision.py`):** Classify each page into `PageRoute` (`EMPTY`, `DIGITAL`, `OCR_SCANNED`, `OCR_ARABIC`). Digital pages extract headings, lists, paragraphs, GFM pipe tables, and significant embedded images locally; scanned and Arabic/garbled pages render to PNG with `pypdfium2` and route to an external multimodal `LiteLLMVisionClient` configured via `ingestion.vision` (`INGESTION__VISION__*`, with `SecretStr` `api_key`, a `VisionConfig` dataclass, and fail-fast startup validation on partial or placeholder settings).
  - If a page requires OCR (`OCR_SCANNED` or `OCR_ARABIC`) and Vision is unconfigured, parsing fails explicitly with `IngestionError(PARSE_FAILED, retryable=False)`.
  - On `DIGITAL` pages when Vision is unconfigured, embedded images fall back inline to `[Image omitted: vision model not configured]` so digital text and tables still ingest.
- **Interim workspace-scoped `ImageStore` (`src/felops/adapters/ingestion/image_store.py`):** Persist extracted images in V1 via `LocalFileImageStore` backed by the `ingested_assets` Docker Compose volume (`INGESTION__IMAGE_STORE__ROOT=/data/ingested_images`), scoped by `(workspace_id, source_id)` ([ADR-0002](ADR-0002-workspace-isolation.md)) with non-symlink path containment and logical `local:///{workspace_id}/{source_id}/{image_id}.{ext}` keys (percent-encoded, length-bounded IDs and MIME-derived extension). Defer `ImageStore` writes until image extraction/captioning completes and run `CancelledError` / post-parse `ImageStore.delete_source` cleanup so retries do not wipe prior assets prematurely or leave orphans on failure. `LocalFileImageStore` is explicitly documented as an interim V1 adapter to be swapped for object storage (cloud S3 / self-hosted MinIO) or Postgres behind `ImageStore`.

## Alternatives considered

### Docling or Unstructured (local deep-learning stack)

- **Benefits:** Layout-aware multi-column reflow and fully local OCR without external Vision API calls.
- **Costs:** Pulls PyTorch/CUDA and large model weights into the API container, sharply increasing image size, build time, and CPU RAM usage.
- **Reason selected or rejected:** Rejected for V1; kept swappable behind `DocumentParser` (`ports/ingestion.py`) so Docling can be enabled via config later without changing pipeline orchestration.

### PyMuPDF / `pymupdf4llm`

- **Benefits:** Fast C-backed PDF parsing with built-in Markdown extraction.
- **Costs:** AGPL-3.0 copyleft license incompatible with permissive open-source packaging unless a commercial license is purchased.
- **Reason selected or rejected:** Rejected on licensing grounds.

### Tesseract OCR

- **Benefits:** Apache-2.0 licensed and runs locally on CPU.
- **Costs:** Adds native OS `apt` dependencies to `docker/Dockerfile` and yields weak Arabic RTL accuracy and Markdown structure preservation (headings and tables).
- **Reason selected or rejected:** Rejected in favor of multimodal Vision LLM OCR behind `VisionClient`.

## Consequences

### Benefits

- Small, permissively licensed CPU-only container dependencies (`pdfplumber`, `pypdfium2`, `pillow`) with no PyTorch/CUDA or OS OCR binaries.
- Zero external LLM token cost on clean English digital PDFs while preserving GFM tables and heading hierarchy for Task `3.12` heading-aware chunking.
- Clean Arabic RTL and scanned-page Markdown via multimodal VLM behind `VisionClient`.
- Swappable ports (`SourceFetcher`, `DocumentParser`, `VisionClient`, `ImageStore`) keep the ingestion service isolated from vendor SDKs and storage backends.

### Trade-offs and risks

- **Security / `ModelPolicy` egress boundary:** Sending rendered PDF page PNGs and cropped embedded images to an external Vision LLM API via `LiteLLMVisionClient` bypasses the chat `ModelGateway` and does **not** yet enforce workspace `ModelPolicy` (including the `local-only` residency flag in [Design §2.3](../new_version/ai_system_design_and_architecture.md)). Workspaces requiring `local-only` data residency cannot enable an external cloud `ingestion.vision` provider until either `INGESTION__VISION__API_BASE` points to a self-hosted VLM endpoint (such as local vLLM) or a `ModelPolicy` check is wired into ingestion.
- **Single-column layout heuristic:** V1 digital extraction targets standard single-column business documents and bordered tables; complex multi-column magazine layouts or borderless tables may flatten into plain text (mitigated by `DocumentParser` swappability).
- **Per-process PDFium serialization:** `_PDFIUM_LOCK` serializes PDFium C / `ObjectTracker` operations per worker process, bounding concurrent PDFium rendering throughput inside one process.
- **Local disk retention until Task `3.11` & single-replica storage:** Failed parses clean up via `ImageStore.delete_source`, but source deletion, agent purge, and retry cleanup endpoints are wired in Task `3.11`; horizontal scaling across multiple API replicas requires swapping `LocalFileImageStore` for S3/MinIO or Postgres.

### Operations

- **Migration:** Set optional `INGESTION__VISION__PROVIDER`, `INGESTION__VISION__MODEL`, and `INGESTION__VISION__API_KEY` (and optional `INGESTION__VISION__API_BASE`) when OCR or image descriptions are needed; partial or placeholder Vision settings fail fast at startup. Rebuild the `api` image to install `pdfplumber`/`pypdfium2`/`pillow` and mount the `ingested_assets` volume at `/data/ingested_images`. No Postgres schema or Backend changes are needed.
- **Rollback:** Clean `git revert` of PR `#152`; deleting the `ingested_assets` Compose volume requires explicit authorization.
- **Monitoring:** Track `parse_failed`, `validation_error`, and `empty_content` ingestion results, Vision API latency/rate-limit (`429`) failures, and `ingested_assets` disk usage.
- **Documentation:** Updated Architecture Design (§2.3, §3, §5.1–§5.2, §8.5), Execution Plan (Tasks `2.7` and `3.11`), and `docs/work/2.7-document-parsers/`.

## Follow-ups

- [x] Complete Task `2.7` Part 2: add DOCX parser behind `DocumentParser` (Issue `#29`).
- [ ] Complete Task `3.11`: wire `ImageStore.delete_source` into source deletion, agent purge, and retry flows.
- [ ] Swap `LocalFileImageStore` for object storage (cloud S3 / self-hosted MinIO) or Postgres behind `ImageStore` before multi-replica deployment.
- [ ] Enforce workspace `ModelPolicy` (`local-only` data residency) on ingestion Vision calls or route `local-only` workspaces to a self-hosted VLM via `INGESTION__VISION__API_BASE`.

## References

- [PR #152](https://github.com/FelOps-platform/felops-ai/pull/152) and [Issue #29](https://github.com/FelOps-platform/felops-ai/issues/29)
- [Task 2.7 brief](../work/2.7-document-parsers/brief.md) and [Task 2.7 plan](../work/2.7-document-parsers/plan.md)
- [Design doc §2.3, §3, §5 and §8.5](../new_version/ai_system_design_and_architecture.md)
- [Execution Plan](../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md) tasks `2.7` and `3.11`
- [`src/felops/ports/ingestion.py`](../../src/felops/ports/ingestion.py), [`src/felops/adapters/ingestion/fetcher.py`](../../src/felops/adapters/ingestion/fetcher.py), [`src/felops/adapters/ingestion/pdf_parser.py`](../../src/felops/adapters/ingestion/pdf_parser.py), [`src/felops/adapters/ingestion/vision.py`](../../src/felops/adapters/ingestion/vision.py), and [`src/felops/adapters/ingestion/image_store.py`](../../src/felops/adapters/ingestion/image_store.py)
