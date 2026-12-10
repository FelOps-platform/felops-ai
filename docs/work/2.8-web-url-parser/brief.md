# Feature brief: Web URL parser (trafilatura) (Task 2.8)

- **Status:** In Progress
- **Created:** 2026-12-10 · **Plan:** [plan.md](plan.md) · **Issue:** [#30](https://github.com/FelOps-platform/felops-ai/issues/30)

## Context & goal

Workspaces need to attach public web pages (such as help-center articles, FAQs, and English or Arabic policy pages) as knowledge sources for their customer-support agents. Today, `IngestionPipeline` supports inline `text`, `txt`, `pdf`, and `docx` sources, while `type: "url"` fails with `unsupported_type`.

This task adds SSRF-safe web page fetching and lightweight, CPU-friendly HTML-to-Markdown extraction using `trafilatura` behind the existing `SourceFetcher` and `DocumentParser` ports. Extracting clean Markdown (headings, paragraphs, lists, and GFM tables with navigation/footer boilerplate removed) lets web URLs index cleanly in Qdrant now and feed directly into heading-aware chunking (`3.12`) and Arabic normalization (`4.9`).

- **Product constraints:**
  - **Permissive open-source licensing only:** Use `trafilatura` (`2.4.0`, Apache-2.0) and its permissive transitive dependencies only; no headless browser or heavy ML runtime.
  - **Public web fetch isolation from S3 file allowlists:** File sources (`txt`, `pdf`, `docx`) keep their S3 host allowlist, while website fetches allow public hosts by default and strictly block private/internal IP ranges ([Design §8.5](../../new_version/ai_system_design_and_architecture.md)).
  - **Text-only extraction without secondary fetches:** The URL parser transforms fetched HTML bytes only—no secondary image downloads, no Vision LLM calls, and no outbound requests from inside the parser.

## Non-goals

- **Multi-page site crawling or sitemap spidering:** V1 ingests the single submitted URL only.
- **JavaScript / SPA headless browser rendering (Playwright, Puppeteer, Selenium):** JS-only shells with no static HTML main content fail cleanly with `empty_content`.
- **Fetching or Vision-captioning remote web images:** `<img>` tags are omitted by default (`include_images=False`), avoiding added latency, Vision cost, and secondary SSRF surface.
- **Authenticated / login-walled web pages or custom cookies:** V1 fetches public pages only; URL credentials are rejected.
- **Heading-aware chunking, Arabic normalization, and ingestion status persistence/retry/delete endpoints:** Owned by tasks `3.11`, `3.12`, and `4.9`.

## User flows

1. **Ingest a public English or Arabic web page:** Backend posts `POST /workspaces/{workspace_id}/knowledge-sources` with `type: "url"` and a public HTTPS page URL in `ref`. The AI Service fetches the page safely (following standard web redirects and decompressing `gzip`/`deflate` within size caps), strips navigation/footer/script boilerplate via `trafilatura`, produces clean Markdown (prepending `# <title>` when the page has no `<h1>`), chunks, embeds, upserts to Qdrant, and marks the source `ready`.
2. **Submit an unsafe, non-HTML, or empty URL:** If `ref` targets a private/internal IP (directly or via redirect), uses a disallowed scheme or credentials, returns non-HTML content (e.g., PDF or JSON), or renders an empty JS-only SPA shell, the source transitions to `failed` with the corresponding error code (`fetch_failed`, `validation_error`, `parse_failed`, or `empty_content`) without indexing partial chunks or leaking the URL.

## Acceptance criteria

- [ ] **AC-1 (EN & AR web URL to Markdown):** Submitting a valid English or Arabic web page (`type: "url"`) via `POST /workspaces/{workspace_id}/knowledge-sources` transitions the source to `ready` with `chunks >= 1`, indexing clean Markdown (headings, lists, GFM tables, and paragraphs with boilerplate removed, prepending `# <title>` when no `<h1>` exists, and omitting images and raw link URLs by default) under `NameSpace(workspace_id, agent_id, source_id)` with workspace isolation intact and deterministic content hashes across workspaces and dates.
- [ ] **AC-2 (Separate URL host policy & SSRF protection):** `SourceType.URL` allows public hosts by default even when `ingestion.fetch.allowed_hosts` restricts file sources (`txt`/`pdf`/`docx`), while strictly blocking non-HTTPS schemes (by default), embedded URL credentials, port `0`, and private/loopback/link-local/CGNAT/reserved IPv4/IPv6 addresses via DNS-pinned requests; optional `url_allowed_hosts`, `url_allow_private_hosts`, and `url_require_https` enforce stricter or local-dev overrides without weakening file-host isolation.
- [ ] **AC-3 (SSRF-safe bounded redirects):** For `SourceType.URL` only, fetching manually follows `301`/`302`/`303`/`307`/`308` redirects (including relative `Location` targets) up to `url_max_redirects` (default `5`) within `total_timeout_seconds`, re-validating URL syntax, scheme (blocking `https -> http` downgrades), host rules, and DNS-pinned non-private IPs on every hop, and failing with `fetch_failed` (`retryable=False`) on loops, missing `Location`, exceeded hop caps, or prohibited targets; `txt`/`pdf`/`docx` continue rejecting all `3xx` responses.
- [ ] **AC-4 (Bounded decompression & HTML content validation):** For `SourceType.URL` only, fetching accepts `text/html` and `application/xhtml+xml` across UTF-8 and non-UTF-8 charsets (including Arabic `windows-1256`), rejects non-HTML responses with `fetch_failed`, and supports bounded streaming `gzip`/`deflate` decompression enforcing `max_url_bytes` (default `5 MB`) on both wire and decompressed bytes (rejecting oversized payloads and decompression bombs with `validation_error` and corrupt/unsupported encodings with `fetch_failed`), while keeping file sources strict `Accept-Encoding: identity`.
- [ ] **AC-5 (Parser security bounds & failure classification):** `TrafilaturaUrlParser` rejects non-HTML or corrupt binary payloads with `parse_failed` (`retryable=False`), rejects valid HTML with no extractable main content (such as empty pages or JS-only SPA shells) with `empty_content` (`retryable=False`), rejects DOM trees exceeding `max_html_elements` or extracted text exceeding `max_extracted_chars` with `validation_error` (`retryable=False`), does not expand XML DTD/external entities or make outbound network/Vision calls, and sanitizes control characters without leaking `ref` or credentials in logs or responses.
- [ ] **AC-6 (Event-loop safety, lazy loading & layer boundaries):** All `trafilatura`/`lxml` HTML parsing executes off the asyncio event loop (`asyncio.to_thread`), sits behind `DocumentParser` in `ports/ingestion.py` with zero imports of `trafilatura`, `courlan`, or `htmldate` outside `adapters/` (`lint-imports` green), and remains lazily imported so importing settings, container, or `adapters.ingestion` does not load web-parser vendor packages until ingestion is enabled.
- [ ] **AC-7 (End-to-end wiring & local stack parity):** `init_container` registers `TrafilaturaUrlParser` for `SourceType.URL` with independent per-type byte and extracted-character caps alongside PDF and DOCX parsers, `mocks/mock_backend` serves EN and AR `.html` KB fixtures as `text/html; charset=utf-8`, and local Compose grants `mock-backend` URL private-host access without exposing internal infrastructure services or host loopback addresses.

## References

- [Execution Plan — Task 2.8](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [AI System Design & Architecture §3, §5 & §8.5](../../new_version/ai_system_design_and_architecture.md)
- [AI Service Integration Contract §6](../../new_version/ai-service-contract.md)
- [ADR-0001 Ports-and-adapters layering](../../adr/ADR-0001-ports-and-adapters-layering.md)
- [ADR-0002 Workspace isolation](../../adr/ADR-0002-workspace-isolation.md)
- [Task 2.7 brief & plan](../2.7-document-parsers/plan.md)

## Open decisions

None.
