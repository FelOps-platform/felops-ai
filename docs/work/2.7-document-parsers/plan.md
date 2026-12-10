# Implementation plan: Document parsers — PDF (Part 1) & DOCX (Part 2) (Task 2.7)

- **Status:** In Progress (Part 1 merged in #152; Part 2 DOCX in review in #156)
- **Created:** 2026-12-07 · **Task:** 2.7 · **Brief:** [brief.md](brief.md) · **Issue:** [#29](https://github.com/FelOps-platform/felops-ai/issues/29)

## 1. Goal & key decisions

Enable `SourceType.PDF` (Part 1, `#152`) and `SourceType.DOCX` (Part 2, `#156`) ingestion end to end using lightweight, permissively licensed CPU pipelines (`pdfplumber` + `pypdfium2` for PDF; `python-docx==1.2.0` + `lxml==6.2.1` + `pillow` for DOCX) paired with an external Vision LLM API (via LiteLLM) for scanned/Arabic PDF OCR, image-only DOCX OCR, and inline image descriptions, while persisting extracted images behind a swappable `ImageStore` port.

- **Owning docs:** [Design §5 & §8.5](../../new_version/ai_system_design_and_architecture.md), [Contract §6](../../new_version/ai-service-contract.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0002](../../adr/ADR-0002-workspace-isolation.md), [ADR-0007](../../adr/ADR-0007-lightweight-pdf-vision-and-image-store.md).
- **Code blueprints:** `src/felops/ports/ingestion.py` + `src/felops/adapters/ingestion/fetcher.py` (port + SSRF-safe adapter), `src/felops/adapters/llm/litellm.py` (LiteLLM error mapping & timeouts), `src/felops/services/ingestion/pipeline.py` (ingestion orchestration).
- **External assumptions:** Live Vision OCR and image descriptions require a reachable multimodal model configured via `INGESTION__VISION__PROVIDER`, `INGESTION__VISION__MODEL`, and `INGESTION__VISION__API_KEY` (e.g., `gemini/gemini-2.5-flash-lite` or `openai/gpt-4o-mini`). Offline CI tests use fake `VisionClient` adapters.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| PDF engine | `pdfplumber` (MIT) + `pypdfium2` (BSD-3-Clause) | Permissive license (excludes AGPL PyMuPDF), zero PyTorch/CUDA/OS binaries, strong table grids + exact font/image bboxes for clean Markdown assembly. |
| DOCX engine | `python-docx==1.2.0` (MIT) + `lxml==6.2.1` (BSD-3-Clause) + `pillow` (MIT-CMU) | Permissive license, zero Docling/PyTorch/CUDA, direct logical Arabic Unicode extraction without OCR, Vision OCR for image-only DOCX, shared `_markdown.py` helpers. |
| OCR for Arabic & scanned pages | Vision LLM API via LiteLLM (`VisionClient` port) | Zero Docker apt bloat (no Tesseract/Ghostscript), preserves Arabic RTL, Markdown headings, and tables far better than Tesseract. |
| Parser extensibility | `DocumentParser` Protocol in `ports/ingestion.py` | PDF (Part 1) and DOCX (Part 2) both implement `DocumentParser`, leaving URL (2.8) and Docling swappable via config without modifying `IngestionPipeline`. |
| Vision interface | Dedicated `VisionClient` Protocol in `ports/ingestion.py` | Keeps chat `LLMProvider` (`LLMMessage.content: str`) untouched and isolates multimodal ingestion config/errors. |
| Vision config & fallback | Dedicated `ingestion.vision` settings block | Allows a cheap vision model independent of chat `llm`; `IngestionVisionSettings` (`SecretStr` `api_key`, `VisionConfig` dataclass) fails fast at startup on partial or placeholder settings; when unconfigured, digital pages insert `[Image omitted: vision model not configured]` and OCR pages fail cleanly (`parse_failed`). |
| Extracted image storage | `ImageStore` Protocol with V1 `LocalFileImageStore` | Scoped by `(workspace_id, source_id)` on local disk/volume now; explicitly documented to swap to cloud S3, self-hosted MinIO, or Postgres later. |
| Table representation | GFM pipe tables placed inline by Y-coordinate | Clean RAG retrieval and compatible with task `3.12` heading-aware chunking; table bboxes are excluded from body text to avoid duplication. |

## 2. Contracts & pre-deploy prerequisites

### Endpoints

- **Auth & scope:** Existing `Authorization: Bearer <BACKEND_IDENTITY_TOKEN>` on `/workspaces/{workspace_id}/knowledge-sources` (no new endpoints or wire schema changes; both `type: "pdf"` and `type: "docx"` are already in Contract §6.1 as `SourceType.PDF` and `SourceType.DOCX`).

| Method & Path | Contract § | Success | Errors |
| --- | --- | --- | --- |
| `POST /workspaces/{workspace_id}/knowledge-sources` | §6.1 | `202` with `source_id`, `status: "processing"` | `401`, `409`, `422`, `503` |
| `GET /workspaces/{workspace_id}/knowledge-sources/{source_id}` | §6.2 | `200` with `status`, `chunks`, `error` | `401`, `404`, `503` |

- **Contract alignment note:** `docs/new_version/ai-service-contract.md` remains untouched in both PR `#152` and PR `#156` (Contract §6.1 already supports `pdf` and `docx`; `POST` `409` `source_already_exists` came from PR `#151`). Internal ingestion status errors (`validation_error`, `parse_failed`, `empty_content`), PDF limits (`20 MB` max bytes, `50` pages, `2M` extracted chars), DOCX limits (`20 MB` `max_docx_bytes`, `100 MB` uncompressed ZIP cap, `2000` ZIP entries, `100.0` compression ratio, `2M` extracted chars), and opaque S3 presigned URL compatibility (`application/octet-stream` / `binary/octet-stream` / `application/zip` inspected via `Content-Disposition` or `%PDF-` / `PK\x03\x04` magic headers without requiring file extensions in the URL path) are documented here and handled inside `HttpSourceFetcher`, `LightweightPdfParser`, and `LightweightDocxParser`.

### Dependencies & pre-deploy

- **New packages:** `pdfplumber` (MIT; transitively brings `pdfminer.six`, `pypdfium2`, `Pillow`) pinned explicitly in `pyproject.toml` alongside `pypdfium2` and `pillow` (Part 1), plus `python-docx==1.2.0` (MIT) and `lxml==6.2.1` (BSD-3-Clause) pinned in `pyproject.toml` (Part 2, with `docx` and `lxml` added to `import-linter` forbidden modules for non-adapter layers). No OS packages required in `docker/Dockerfile`.
- **Pre-deploy:**
  - Add `ingestion.fetch.max_pdf_bytes` (default `20971520`), `ingestion.fetch.max_docx_bytes` (default `20971520`), `ingestion.pdf` (page/image caps, DPI, classifier thresholds), `ingestion.docx` (`IngestionDocxSettings`: `max_extracted_chars`, `max_uncompressed_bytes`, `max_zip_entries`, `max_compression_ratio`, `min_text_chars`, `min_image_px`, `max_image_px`, `max_image_pixels`, `max_images_per_doc`), `ingestion.vision` (`provider`, `model`, `api_key`, `timeout`, `max_tokens`, `max_concurrency`), and `ingestion.image_store` (`root`) to `src/felops/app/settings.py` and `config/default.yaml`.
  - Document optional `INGESTION__VISION__*` keys in `.env.example`.
  - Add a named volume (`ingested_assets`) mounted on `api` in `docker/docker-compose.yml` for `INGESTION__IMAGE_STORE__ROOT=/data/ingested_images`, and ignore local dev `data/ingested_images/` in `.gitignore`.
  - No Backend-side changes required.

## 3. Technical design & invariants

### Ports & domain types

- **Domain models (`src/felops/domain/ingestion.py`):**
  - `PageRoute(StrEnum)`: `EMPTY`, `DIGITAL`, `OCR_SCANNED`, `OCR_ARABIC`.
  - `ExtractedImageRef(BaseModel, frozen=True)`: `image_id`, `page_number` (`>= 1`), `storage_key`, `mime_type`, `sha256`, `description` (`str | None`).
  - `ParsedDocument(BaseModel, frozen=True)`: `text`, `page_count: int | None = None`, `page_routes: tuple[PageRoute, ...]`, `images: tuple[ExtractedImageRef, ...]` (`page_count` stays optional so Part 2 `DOCX` and Task `2.8` `URL` parsers need not invent page counts).
- **Protocols (`src/felops/ports/ingestion.py`):**
  - `SourceFetcher`: `async def fetch(self, ref: str, *, source_type: SourceType = SourceType.TXT) -> bytes` (existing `TextFetcher` stays compatible).
  - `DocumentParser`: `async def parse(self, raw: bytes, *, source: IngestionSource) -> ParsedDocument`.
  - `VisionClient`: `async def describe_image(self, image_bytes: bytes, *, mime_type: str = "image/png", context_hint: str | None = None) -> str` and `async def ocr_page_to_markdown(self, page_image_bytes: bytes, *, mime_type: str = "image/png", language_hint: str | None = None) -> str`.
  - `ImageStore`: `async def save(self, *, workspace_id: str, source_id: str, image_id: str, data: bytes, mime_type: str = "image/png") -> str` and `async def delete_source(self, *, workspace_id: str, source_id: str) -> int`.
- **Layer rule:** `services/ingestion/pipeline.py` depends only on `ports/ingestion.py` and `domain/`; all `pdfplumber`, `pypdfium2`, `docx`, `lxml`, `PIL`, `litellm`, `httpx`, and filesystem I/O live strictly in `adapters/ingestion/` (with shared `_markdown.py` formatting helpers and DOCX modules `_docx_config.py`, `_docx_layout.py`, and `docx_parser.py`).

### Data, workspace scope & storage

- **Qdrant payloads:** Unchanged vector payload structure under `NameSpace(workspace_id, agent_id, source_id)`. Chunk text contains the clean Markdown (headings, GFM tables, inline image descriptions).
- **Extracted image storage (`LocalFileImageStore`):**
  - Layout: `<root>/<encoded_workspace_id>/<encoded_source_id>/<image_id>.<ext>` (percent-encoded, length-bounded IDs; MIME-derived extension; non-symlink path containment).
  - Strict path containment check (`resolved.is_relative_to(root)`) and ID validation rejecting separators, symlinks, or traversal segments.
  - Returns an empty-authority logical URI key (`local:///{workspace_id}/{source_id}/{image_id}.{ext}`), never a host filesystem path.
  - Explicit docstring on both `ImageStore` and `LocalFileImageStore` stating this local-disk adapter is a V1 interim implementation expected to be replaced by object storage (cloud S3 or self-hosted MinIO) or Postgres.
  - Compensating cleanup: defer `ImageStore` writes until image extraction/captioning is ready and run `CancelledError` / post-parse `ImageStore.delete_source(workspace_id=..., source_id=...)` cleanup so retries do not wipe prior assets prematurely and failed or cancelled parses leave no orphaned files.
- **Redaction & I/O:** Never log presigned `ref` URLs or `INGESTION__VISION__API_KEY`. `IngestionVisionSettings` stores `api_key` as `SecretStr`, builds a `VisionConfig` dataclass, and `_resolve_vision_client` fails fast at startup on partial or placeholder Vision config. Outbound HTTP fetch enforces `total_timeout_seconds`, `Accept-Encoding: identity`, SSRF IP checks, host allowlist, and streaming byte cap; outbound Vision calls enforce per-call timeout (`default 45s`), `num_retries=0`, and bounded concurrency (`asyncio.Semaphore`, default `3`).

### Binary fetching & pipeline dispatch

- **`HttpSourceFetcher` (`adapters/ingestion/fetcher.py`):**
  - Primary fetcher class keeping `HttpTextFetcher` behavior intact for `TXT` (`text/*`, UTF-8 charset, `max_bytes=1 MB`).
  - For `PDF`, sends `Accept-Encoding: identity` and enforces `total_timeout_seconds`; accepts `application/pdf` as well as opaque S3 `application/octet-stream` / `binary/octet-stream` responses inspected via `Content-Disposition` filename or `%PDF-` magic header (without needing `.pdf` in the URL path), rejects non-PDF HTTP `Content-Type` with `FETCH_FAILED`, skips UTF-8 charset validation, and streams up to `max_pdf_bytes` (default `20 MB`), raising `VALIDATION_ERROR` if exceeded.
  - For `DOCX`, accepts OOXML DOCX (`application/vnd.openxmlformats-officedocument.wordprocessingml.document`) as well as opaque S3 `application/octet-stream`, `binary/octet-stream`, and `application/zip` responses validated via `Content-Disposition` filename or `PK\x03\x04` ZIP magic header (without requiring `.docx` in the URL path), rejects non-DOCX/text/HTML `Content-Type` responses with `FETCH_FAILED`, and streams up to `max_docx_bytes` (default `20 MB`), raising `VALIDATION_ERROR` if exceeded.
- **`IngestionPipeline` (`services/ingestion/pipeline.py`):**
  - Accepts `parsers: Mapping[SourceType, DocumentParser]` and `source_fetcher: SourceFetcher | None`.
  - For `PDF` and `DOCX` (and future URL types), fetches raw bytes via `source_fetcher`, calls `await parser.parse(raw, source=source)`, then runs the existing `normalize_and_validate_text` → `compute_content_hash` → `chunker.chunk` → `embed_documents` → `vector_store.delete` + `upsert` flow.
  - Per-`SourceType` limits: enforces configurable `max_binary_bytes_by_type` and `max_extracted_chars_by_type` (with global `max_binary_bytes` / `max_extracted_chars` fallbacks, default `2_000_000` chars) so PDF and DOCX apply independent byte and extracted-character caps cleanly.

### PDF page classification & Markdown extraction

```mermaid
flowchart TD
    A["Raw PDF bytes"] --> B["Validate %PDF- header, decryption, page_count <= max_pages"]
    B --> C["Compute doc body font size across digital pages"]
    C --> D["Classify each page"]
    D -->|No text & no image| E["EMPTY -> skip"]
    D -->|Arabic chars or garbled CMap| F["OCR_ARABIC -> render PNG (pypdfium2)"]
    D -->|Low text + image / full-page scan| G["OCR_SCANNED -> render PNG (pypdfium2)"]
    D -->|Digital Latin/EN| H["DIGITAL -> pdfplumber extraction"]
    F --> I["VisionClient.ocr_page_to_markdown()"]
    G --> I
    H --> H1["Tables -> GFM pipe tables (exclude bboxes from body)"]
    H --> H2["Lines + font size/bold -> #/##/### headings, lists, paragraphs"]
    H --> H3["Significant images -> pypdfium2 crop -> ImageStore -> VisionClient.describe_image()"]
    H1 --> J["Sort elements by top Y -> page Markdown"]
    H2 --> J
    H3 --> J
    I --> K["Sanitize control chars & join pages"]
    J --> K
```

- **Validation & off-loop execution:** All `pdfplumber` and `pypdfium2` operations execute inside `asyncio.to_thread` (with `_PDFIUM_LOCK` serializing non-thread-safe PDFium C calls) so the FastAPI event loop stays responsive. Zero-page PDFs raise `IngestionError(EMPTY_CONTENT, retryable=False)`; corrupt, password-protected, or non-PDF byte streams raise `IngestionError(PARSE_FAILED, retryable=False)`; documents exceeding `max_pages` (default `50`) raise `IngestionError(VALIDATION_ERROR, retryable=False)`.
- **Page classification rules:**
  - `OCR_ARABIC`: Arabic Unicode chars (`U+0600–U+06FF`, `U+0750–U+077F`, `U+08A0–U+08FF`, `U+FB50–U+FDFF`, `U+FE70–U+FEFF`) make up `>= 10%` of alphabetic characters or `>= 15` chars on the page.
  - `OCR_SCANNED`: `(cid:N)` / `\ufffd` / Private-Use-Area garbled ratio `>= 15%`, OR selectable non-whitespace chars `< 40` with at least one image/drawing, OR an image covers `>= 85%` of page area with `< 80` chars.
  - `EMPTY`: zero selectable chars and no significant images.
  - `DIGITAL`: all remaining pages.
- **Digital page Markdown assembly:**
  - **Tables:** `page.find_tables()` detects bordered/grid tables; single-cell decorative boxes are ignored as text. Valid tables render as GFM pipe tables (`| h1 | h2 |\n| --- | --- |\n...`) with internal newlines collapsed and `|` escaped. Words inside kept table bboxes are filtered out of body text.
  - **Headings & body:** Document-wide modal body font size `body_size` classifies standalone lines (`>= 1.6x` → `#`, `>= 1.3x` → `##`, `>= 1.15x` or short bold header line with spacing → `###`). Bullet/numbered prefixes normalize to Markdown lists; contiguous lines merge into paragraphs.
  - **Embedded images:** Ignore decorative/tiny images (`< 64 px` in either dimension or `< 1%` of page area) and cap at `max_images_per_page` (`5`) and `max_images_per_doc` (`20`). Crop each kept image bbox from the `pypdfium2`-rendered page as clean RGB PNG, save via `ImageStore.save`, and describe via `VisionClient.describe_image` (or emit `[Image omitted: vision model not configured]` if unconfigured). Splice `![Image <id>](<storage_key>)\n> Image description: <text>` at the image's `top` Y-coordinate.
- **Scanned / Arabic page Vision OCR:** Render page at configured DPI (default `150`, capped max pixel dimension) with `pypdfium2` to PNG and call `VisionClient.ocr_page_to_markdown(png_bytes, language_hint=...)` instructing the model to output faithful Markdown preserving RTL Arabic text, headings, lists, and GFM tables without adding commentary. If `VisionClient` is `None`, raise `IngestionError(PARSE_FAILED, "Vision model is required for scanned or Arabic PDF pages", retryable=False)`.
- **Control-character sanitization:** Replace form feeds/vertical tabs (`\x0c`, `\x0b`) with `\n` and strip disallowed C0/C1 control characters before returning `ParsedDocument.text` so `normalize_and_validate_text` never rejects clean PDF output.

### DOCX security, layout & image extraction

- **Container, XML & off-loop guards:** Synchronous `zipfile`, `python-docx`, `lxml`, and `Pillow` CPU work executes inside `asyncio.to_thread`. `LightweightDocxParser` rejects legacy/encrypted OLE Word binaries (`\xd0\xcf\x11\xe0...`) and non-ZIP inputs (`PARSE_FAILED`), validates ZIP archives with stream-bounded decompression checks (`max_uncompressed_bytes`, `max_zip_entries`, `max_compression_ratio`) to catch ZIP bombs and spoofed central-directory sizes (`VALIDATION_ERROR`), rejects XML DTD/entity declarations (`PARSE_FAILED`), and ignores external linked images (`r:link` / `TargetMode="External"`).
- **Word XML layout (`_docx_layout.py`):** Converts heading styles and `w:outlineLvl` elements to `#`–`######` headings, extracts numbering-aware bullet/ordered lists and GFM pipe tables (repeating merged cells and falling back to readable plain text for non-GFM/irregular tables), and excludes tracked deletions (`w:del`) and hidden text (`w:vanish`).
- **Direct Arabic & image-only Vision OCR:** English and Arabic digital DOCX files extract logical Unicode directly without calling Vision OCR; image-only/scanned DOCX files (`< min_text_chars` extractable text with embedded images) route images through `VisionClient.ocr_page_to_markdown` (failing explicitly with `PARSE_FAILED`, `retryable=False` when Vision is unconfigured).
- **Embedded images, char caps & cleanup:** Raster images are filtered by `min_image_px`/`max_image_px`/`max_image_pixels`/`max_images_per_doc`, deduplicated via SHA-256, stored via `ImageStore` with `page_number=1` (`ParsedDocument.page_count=None`), and described via `VisionClient.describe_image` (falling back to `[Image omitted: vision model not configured]` on digital DOCX when unconfigured). Vector drawings (`.emf`/`.wmf`) emit an unsupported-image placeholder. `max_extracted_chars` is validated before committing `ImageStore` writes, and failed or cancelled parses execute thread-safe, non-destructive `ImageStore.delete_source` cleanup after writes begin.

## 4. Delivery roadmap

### Slice 1 — Ports, binary fetching, settings, and pipeline dispatch (`ahmedhasan/task-2.7/29-create-pdf-docx-parsers`)

- [x] **Done (#152)** · **Depends on:** None · **Satisfies:** `AC-5 (partial)`, `AC-7 (partial)`
- **Scope:** Add `PageRoute`, `ExtractedImageRef`, `ParsedDocument` in domain; add `SourceFetcher`, `DocumentParser`, `VisionClient`, `ImageStore` in ports; extend fetcher to `HttpSourceFetcher` supporting `PDF` media types and `max_pdf_bytes`; wire parser registry into `IngestionPipeline`; add `ingestion.pdf`, `ingestion.vision`, `ingestion.image_store`, and `ingestion.fetch.max_pdf_bytes` settings and defaults.
- **Exports / reuses:** Reused by Slices 2, 3, and 4 (and future DOCX / URL parsers).
- **Areas:** `src/felops/domain/ingestion.py`, `src/felops/ports/ingestion.py`, `src/felops/adapters/ingestion/fetcher.py`, `src/felops/services/ingestion/pipeline.py`, `src/felops/app/settings.py`, `config/default.yaml`, `.env.example`.
- **Verification:** Unit tests for PDF fetch acceptance/rejection/size caps, SSRF invariants, settings YAML/env loading, and pipeline dispatch with a fake `DocumentParser`; `ruff`, `lint-imports`, `pytest -m "not live"`.
- **Session notes:** Verified with `uv run ruff check .`, `uv run lint-imports` (5 kept), and `uv run pytest -m "not live"`.

### Slice 2 — `LocalFileImageStore` and `LiteLLMVisionClient` adapters (`ahmedhasan/task-2.7/29-create-pdf-docx-parsers`)

- [x] **Done (#152)** · **Depends on:** Slice 1 · **Satisfies:** `AC-3 (partial)`, `AC-6 (partial)`, `AC-7 (partial)`
- **Scope:** Implement `LocalFileImageStore` with `(workspace_id, source_id)` scoping, path-traversal guards, `delete_source` cleanup, and explicit S3/MinIO/Postgres future-swap documentation; implement `LiteLLMVisionClient` using `litellm.acompletion` multimodal messages, semaphore concurrency cap, timeout, and retryable `IngestionError` mapping; add Compose volume mount and `.gitignore` entry.
- **Areas:** `src/felops/adapters/ingestion/image_store.py`, `src/felops/adapters/ingestion/vision.py`, `docker/docker-compose.yml`, `.gitignore`.
- **Verification:** Offline unit tests for `LocalFileImageStore` (save, workspace isolation, traversal rejection, delete cleanup) and `LiteLLMVisionClient` (mocked LiteLLM request payload, timeout/429 retryable vs 401 non-retryable, secret redaction); Compose config check; `ruff`, `lint-imports`, `pytest -m "not live"`.
- **Session notes:** Verified with `uv run ruff check .`, `uv run lint-imports`, Compose config check, and `test_image_store.py` + `test_vision_client.py` under `uv run pytest -m "not live"`.

### Slice 3 — Lightweight PDF parser (`pdfplumber` + `pypdfium2`) (`ahmedhasan/task-2.7/29-create-pdf-docx-parsers`)

- [x] **Done (#152)** · **Depends on:** Slice 2 · **Satisfies:** `AC-1`, `AC-2`, `AC-3`, `AC-4`, `AC-5`, `AC-6`, `AC-7`
- **Scope:** Pin `pdfplumber`, `pypdfium2`, and `pillow` in `pyproject.toml`; implement `LightweightPdfParser` (magic-byte/encryption/page-cap validation, page classifier, digital heading/paragraph/GFM-table/inline-image Markdown builder, `pypdfium2` PNG renderer for scanned & Arabic Vision OCR, control-char sanitization, and compensating `ImageStore.delete_source` cleanup on error).
- **Areas:** `pyproject.toml`, `src/felops/adapters/ingestion/pdf_parser.py` (with focused internal helpers for classification, digital Markdown layout, and table formatting).
- **Verification:** Offline unit tests generating real PDFs in tests (digital EN with headings + table + embedded image, scanned image-only PDF, Arabic PDF, corrupt/encrypted/over-page PDF, unconfigured Vision fallback vs required-OCR failure, mid-parse failure image cleanup); `ruff`, `lint-imports`, `pytest -m "not live"`.
- **Session notes:** Pinned `pdfplumber==0.11.11`, `pypdfium2==5.15.2`, `pillow==13.0.0` (permissive licenses only; no PyTorch/CUDA/PyMuPDF). Added `_pdf_layout.py` helper module, hardened gather cleanup ordering before `delete_source`, and verified `test_pdf_parser.py` under `uv run pytest -m "not live"`.

### Slice 4 — Container wiring, mock-backend PDF fixtures, and E2E verification (`ahmedhasan/task-2.7/29-create-pdf-docx-parsers`)

- [x] **Done (#152)** · **Depends on:** Slice 3 · **Satisfies:** `AC-1`, `AC-2`, `AC-3`, `AC-4`, `AC-5`, `AC-6`, `AC-7`
- **Scope:** Wire `HttpSourceFetcher`, `LocalFileImageStore`, optional `LiteLLMVisionClient`, and `LightweightPdfParser` in `app/container.py`; update `mocks/mock_backend/app.py` to serve binary `.pdf` files with `application/pdf`; add compact EN + AR sample PDF fixtures and API/pipeline integration tests (plus an opt-in `@pytest.mark.live` Vision test); update `docs/project-context.md`.
- **Areas:** `src/felops/app/container.py`, `mocks/mock_backend/app.py`, `fixtures/kb/`, `tests/unit/api/`, `tests/integration/`, `docs/project-context.md`.
- **Verification:** End-to-end API test (`POST /workspaces/{id}/knowledge-sources` with `type: "pdf"` → `GET` returns `{status, chunks, error}` with `status: "ready"` and `chunks >= 1`), full CI suite (`uv run ruff check .`, `uv run lint-imports`, `uv run pytest -m "not live"`, Compose config check, `bash bin/check-agent-workflow.sh`).
- **Session notes:** Verified with `uv run ruff check .`, `uv run lint-imports` (5 kept), Compose config check, `bash bin/check-agent-workflow.sh`, and `uv run pytest -m "not live"`.

### Slice 5 — Part 2: DOCX parser (#156)

- [x] **Done (#156)** · **Depends on:** Slice 4 · **Satisfies:** `AC-8`, `AC-9`, `AC-10` (DOCX ingestion scope of Task 2.7, Issue `#29`)
- **Scope:** Implement `LightweightDocxParser` (`python-docx==1.2.0` + `lxml==6.2.1` + `pillow`, style/`outlineLvl` headings, numbering lists, GFM tables with non-GFM plain-text fallback, tracked-deletion/vanish exclusion, direct Arabic extraction, SHA-256 embedded image dedupe/store + Vision description, image-only OCR mode, stream-validated ZIP-bomb/DTD/entity/OLE/linked-image guards, and pre-save `max_extracted_chars` + non-destructive `ImageStore` cleanup), extend `HttpSourceFetcher` for `SourceType.DOCX`, add `ingestion.docx` + `max_docx_bytes` + per-`SourceType` pipeline limits, wire into `app/container.py`, and add EN/AR `.docx` fixtures and offline + live tests.
- **Areas:** `pyproject.toml`, `src/felops/adapters/ingestion/docx_parser.py`, `src/felops/adapters/ingestion/_docx_layout.py`, `src/felops/adapters/ingestion/_docx_config.py`, `src/felops/adapters/ingestion/_markdown.py`, `src/felops/adapters/ingestion/fetcher.py`, `src/felops/services/ingestion/pipeline.py`, `src/felops/app/settings.py`, `src/felops/app/container.py`, `config/default.yaml`, `mocks/mock_backend/`, `fixtures/kb/`, `tests/support/docx_builder.py`, `tests/unit/adapters/test_docx_parser_security.py`, `tests/`.
- **Verification:** Offline unit, security, and API integration tests for DOCX ingestion plus full CI checks (`uv run ruff check .`, `uv run lint-imports`, `uv run pytest -m "not live"`, Compose config check, `bash bin/check-agent-workflow.sh`).
- **Session notes:** Pinned `python-docx==1.2.0` (MIT) and `lxml==6.2.1` (BSD-3-Clause) with `import-linter` isolation, extracted shared `_markdown.py` helpers, hardened stream-validated ZIP/DTD/entity/non-GFM/tracked-deletion/pre-save-cleanup guards and per-`SourceType` pipeline limits, and verified with `ruff`, `lint-imports`, `pytest -m "not live"`, Compose config check, and `bash bin/check-agent-workflow.sh`.

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **Complex PDF layouts (borderless tables, multi-column):** `pdfplumber` works cleanly on standard business PDFs and bordered tables; borderless or magazine-style layouts may flatten into plain text. Mitigated by keeping `DocumentParser` swappable so Docling or a VLM-all-pages mode can be enabled via config later.
  - **Malformed/hostile OOXML archives & decompression bombs:** Mitigated by stream-validated ZIP uncompressed size, entry count, and compression-ratio caps, XML DTD/entity rejection, Pillow pixel caps, `max_images_per_doc`, and ignoring external linked images; complex Word drawing/vector objects emit an unsupported-image placeholder while keeping `DocumentParser` swappable.
  - **Vision API latency and cost spikes on large scanned PDFs:** Bounded by `max_pages` (50), `max_images_per_page` (5), `max_images_per_doc` (20), minimum image dimensions (`64x64`), `150 DPI` rendering, and per-client concurrency cap (`3`).
  - **Local image disk growth in V1:** Bounded by image caps and cleaned up on failed parses; `ImageStore.delete_source` prepares for task `3.11` source deletion and future migration to S3/MinIO or Postgres.
  - **Unwanted `uv.lock` churn:** Update `uv.lock` intentionally only when adding `pdfplumber` / `pypdfium2` / `pillow` in Slice 3 and `python-docx` / `lxml` in Slice 5.
- **Deploy order:** Add optional `INGESTION__VISION__*` env vars if Vision OCR / image description is desired → rebuild `api` container (picks up new Python wheels and `ingested_assets` volume) → deploy. No Backend or DB migration needed.
- **Rollback:** Clean `git revert` of the branch/PRs; remove the unused `ingested_assets` Compose volume only if explicitly authorized.
