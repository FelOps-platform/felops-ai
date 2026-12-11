# Implementation plan: Web URL parser (trafilatura) (Task 2.8)

- **Status:** Done
- **Created:** 2026-12-10 · **Task:** 2.8 · **Brief:** [brief.md](brief.md) · **Issue:** [#30](https://github.com/FelOps-platform/felops-ai/issues/30)

## 1. Goal & key decisions

Enable `SourceType.URL` ingestion end to end by extending `HttpSourceFetcher` with SSRF-safe public web fetching (separate URL host policy, manual DNS-pinned redirects, bounded `gzip`/`deflate` decompression) and adding `TrafilaturaUrlParser` (`trafilatura==2.4.0`, Apache-2.0) behind the existing `DocumentParser` port.

- **Owning docs:** [Design §3, §5 & §8.5](../../new_version/ai_system_design_and_architecture.md), [Contract §6](../../new_version/ai-service-contract.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0002](../../adr/ADR-0002-workspace-isolation.md), [Task 2.7 plan](../2.7-document-parsers/plan.md).
- **Code blueprints:** `src/felops/adapters/ingestion/fetcher.py` (SSRF-safe HTTP fetching), `src/felops/adapters/ingestion/_docx_config.py` + `docx_parser.py` (dependency-free config dataclass + `DocumentParser` adapter pattern), `src/felops/adapters/ingestion/_markdown.py` (`sanitize_markdown`), `src/felops/app/container.py` (deferred parser wiring and per-`SourceType` limits).

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Extraction engine | `trafilatura==2.4.0` (Apache-2.0) | Matches Design §3/§5.2 and Execution Plan row 2.8; permissive license, reuses pinned `lxml==6.2.1`, extracts EN and AR HTML directly into clean Markdown with headings, lists, and GFM tables, and removed `signal.alarm` in 2.x (safe in `asyncio.to_thread`). |
| Network ownership | Fetch via `HttpSourceFetcher`; never call `trafilatura.fetch_url` | Preserves async event-loop safety, DNS-pinned SSRF checks, byte caps, and `DocumentParser(raw: bytes)` purity. |
| URL vs. file host policy | Separate `url_allowed_hosts`, `url_allow_private_hosts`, and `url_require_https` | Matches Design §8.5 ("File hosts are allowlisted, and website fetches block private address ranges"); prevents S3 / `mock-backend` file allowlists from blocking public web URLs while keeping HTTPS-only by default (`url_require_https=None` inherits `require_https=True`). |
| Redirect handling | Manual bounded loop (`url_max_redirects=5`) for `SourceType.URL` only | Real websites commonly redirect (apex to `www`, trailing slashes); keeping `httpx` `follow_redirects=False` and manually re-validating scheme (no `https -> http` downgrade), host policy, and DNS-pinned IPs on every hop eliminates SSRF redirect bypasses while keeping file fetches strict no-redirect. |
| HTTP compression | Bounded streaming `gzip`/`deflate` for `SourceType.URL` only | Public sites and CDNs frequently serve compressed HTML; streaming `zlib.decompressobj` with hard `max_url_bytes` caps on both wire and decompressed output prevents decompression bombs while keeping file fetches `Accept-Encoding: identity`. |
| Web images & hyperlinks | `include_images=False`, `include_links=False` by default (configurable under `ingestion.url`) | Keeps RAG chunks clean, avoids secondary image SSRF/latency/Vision costs, and stays consistent with pure `raw: bytes` parsing. |
| Title & metadata handling | `with_metadata=False`, `deduplicate=False`, plus optional `# <title>` prepend when no `<h1>` exists | Avoids `trafilatura`'s daily-changing `filedate` frontmatter (preserving content-hash idempotency) and raw URL leakage, avoids process-global LRU deduplication state (preserving workspace isolation), and preserves a top-level heading for Task `3.12`. |
| ADR requirement | No new ADR needed | `trafilatura` is already specified in Design §3/§5.2 and Execution Plan 2.8, and `SourceFetcher`/`DocumentParser` ports were settled in ADR-0007; update Design §3/§5/§8.5 and `docs/project-context.md` in Slice 3. |

## 2. Contracts & pre-deploy prerequisites

### Endpoints

- **Auth & scope:** Existing `Authorization: Bearer <BACKEND_IDENTITY_TOKEN>` on `/workspaces/{workspace_id}/knowledge-sources` (no new endpoints or wire schema changes; `type: "url"` is already defined in Contract §6.1 as `SourceType.URL`).

| Method & Path | Contract § | Success | Errors |
| --- | --- | --- | --- |
| `POST /workspaces/{workspace_id}/knowledge-sources` | §6.1 | `202` with `source_id`, `status: "processing"` | `401`, `409`, `422`, `503` |
| `GET /workspaces/{workspace_id}/knowledge-sources/{source_id}` | §6.2 | `200` with `status`, `chunks`, `error` | `401`, `404`, `503` |

- **Contract alignment note:** `docs/new_version/ai-service-contract.md` requires no edits (`type: "url"` is already in §6.1). Internal error codes (`fetch_failed`, `validation_error`, `parse_failed`, `empty_content`), HTML byte/DOM/char caps (`5 MB`, `200_000` elements, `2_000_000` chars), and redirect/decompression policies are internal to `HttpSourceFetcher` and `TrafilaturaUrlParser`.

### Dependencies & pre-deploy

- **New packages:** Pin `trafilatura==2.4.0` (Apache-2.0) in `pyproject.toml` and update `uv.lock` intentionally in Slice 2 (transitive deps: `courlan`, `htmldate`, `dateparser`, `python-dateutil`, `pytz`, `regex`, `tzlocal`, and `charset-normalizer>=3.5.3` — all permissively licensed; reuses existing `lxml==6.2.1` and `urllib3==2.8.0`). Add `trafilatura`, `courlan`, and `htmldate` to `import-linter` `forbidden_modules` in `pyproject.toml` for `felops.services`, `felops.orchestrator`, `felops.domain`, and `felops.ports`. No OS packages needed in `docker/Dockerfile`.
- **Pre-deploy:**
  - Add URL fetch settings (`max_url_bytes`, `url_require_https`, `url_allowed_hosts`, `url_allow_private_hosts`, `url_max_redirects`, `url_user_agent`) under `ingestion.fetch` and `ingestion.url` (`IngestionUrlSettings`) in `src/felops/app/settings.py` and `config/default.yaml`.
  - Add `INGESTION__FETCH__URL_ALLOW_PRIVATE_HOSTS=["mock-backend"]` to `api` in `docker/docker-compose.yml` so local stack runs can ingest mock HTML fixtures alongside public URLs without opening `postgres`/`qdrant`/`tei`.
  - No `.env.example`, Postgres, Qdrant, or Backend-side changes required.

## 3. Technical design & invariants

### Ports, domain types & layering

- **Zero port or service changes required:** `SourceType.URL`, `ParsedDocument(page_count=None, page_routes=(), images=())`, `SourceFetcher`, `DocumentParser`, and `IngestionPipeline` (including `max_binary_bytes_by_type` and `max_extracted_chars_by_type`) already accommodate URL ingestion without modifying `domain/`, `ports/`, `api/`, or `services/ingestion/pipeline.py`.
- **Lazy adapter imports:** Mirror Task 2.7's lazy-loading invariant—keep `UrlParserConfig` in dependency-free `adapters/ingestion/_url_config.py`, expose `TrafilaturaUrlParser` and `UrlParserConfig` lazily via `adapters/ingestion/__init__.py` `__getattr__`, and import `TrafilaturaUrlParser` inside `if ingestion_enabled:` in `app/container.py` so `trafilatura` (and its `urllib3.contrib.socks` import warning) never loads unless ingestion is enabled.

### Data, workspace scope & redaction

- **Workspace isolation:** Qdrant vectors are written under `NameSpace(workspace_id, agent_id, source_id)` with `source_type="url"`. `TrafilaturaUrlParser` passes `deduplicate=False` (never using `trafilatura`'s process-global LRU cache) and `with_metadata=False`, ensuring zero cross-workspace state bleed and stable SHA-256 content hashes across workspaces and calendar days.
- **Redaction & I/O bounds:** Never echo `ref`, redirect `Location` URLs, or credentials in error messages or logs. Every URL fetch runs inside a single shared `asyncio.timeout(total_timeout_seconds)` covering all redirect hops and body streaming, with `trust_env=False` (ignoring proxy env vars) and per-request `httpx.Timeout(timeout_seconds)`.

### SSRF-safe web fetching (`adapters/ingestion/fetcher.py`)

- **Host & scheme separation:**
  - `allowed_hosts` / `allow_private_hosts` govern `TXT`, `PDF`, and `DOCX` only.
  - `url_allowed_hosts` (default `None` = any public host), `url_allow_private_hosts` (default empty), and `url_require_https` (default `None`, inheriting `require_https=True`) govern `SourceType.URL` only.
  - Validation invariant: when `url_allowed_hosts` is non-empty and `url_allow_private_hosts` is non-empty, `url_allow_private_hosts` must be a subset of `url_allowed_hosts`; when `url_allowed_hosts` is `None`, `url_allow_private_hosts` unlocks only those exact normalized hostnames while all other private/loopback/link-local/CGNAT/reserved IPv4/IPv6 ranges remain blocked.
- **Manual redirect loop (`SourceType.URL` only):**
  - Keep `httpx.AsyncClient(follow_redirects=False, trust_env=False)`.
  - Strip URL fragments (`#...`) before dispatch. On `301`/`302`/`303`/`307`/`308`, require a non-blank `Location` header, check hop count `< url_max_redirects`, resolve relative locations via `urljoin(current_url, location)`, close the redirect response immediately, block `https -> http` downgrades, detect cycles via a `visited_urls` set, and re-run full `_validate_url` + `_resolve` (DNS-pinned IP validation) before sending the next hop. Any other `3xx` fails with `FETCH_FAILED`.
  - `TXT`/`PDF`/`DOCX` continue rejecting all `300 <= status < 400` with `FETCH_FAILED`.
- **Headers, content types & bounded decompression (`SourceType.URL` only):**
  - Request headers: `Host` (per hop), `Accept: text/html,application/xhtml+xml;q=0.9,*/*;q=0.1`, `Accept-Encoding: gzip, deflate`, `User-Agent: <url_user_agent>`.
  - Accept only `text/html` and `application/xhtml+xml` (independent of `allowed_content_types` so PDF/text allowlists cannot bleed into URL fetches); do not require UTF-8 charset in headers so non-UTF-8 pages (e.g., Arabic `windows-1256`) pass raw bytes to `trafilatura` for charset detection.
  - Validate `Content-Length <= max_url_bytes` before streaming (`VALIDATION_ERROR` on excess).
  - Accept empty/`identity`, `gzip`/`x-gzip`, or `deflate` `Content-Encoding` (reject chained/unsupported encodings like `gzip, gzip` or `br` with `FETCH_FAILED`).
  - **Crucial `httpx` eager-vs-streaming detail:** When `hasattr(response, "_content")` is `True` (eager `httpx.MockTransport` responses), `httpx` has already decompressed `_content`, so iterate `response.aiter_bytes()` and enforce `len(body) <= max_url_bytes`. On streaming responses (`hasattr(response, "_content")` is `False` — real network, `ASGITransport`, `AsyncByteStream`), iterate `response.aiter_raw()`, enforce wire bytes `<= max_url_bytes`, and feed chunks through `zlib.decompressobj` (`16 + MAX_WBITS` for gzip; `MAX_WBITS` with raw `-MAX_WBITS` fallback on first chunk for deflate) passing `max_length = remaining + 1` so decompression bombs fail immediately with `VALIDATION_ERROR` without allocating unbounded RAM. Map `zlib.error` / incomplete streams to `FETCH_FAILED("Response decoding failed", retryable=False)`.

### HTML extraction & bounds (`adapters/ingestion/url_parser.py`)

```mermaid
flowchart TD
    A["Raw HTML bytes"] --> B["Empty check -> EMPTY_CONTENT"]
    B --> C["load_html(raw) in asyncio.to_thread -> None => PARSE_FAILED"]
    C --> D["Count DOM nodes <= max_html_elements -> VALIDATION_ERROR"]
    D --> E["trafilatura.extract(tree, markdown, with_metadata=False, deduplicate=False)"]
    E -->|None or blank| F["EMPTY_CONTENT (SPA / boilerplate-only)"]
    E -->|Markdown| G["Optional # title prepend if no H1"]
    G --> H["sanitize_markdown + max_extracted_chars check -> VALIDATION_ERROR"]
    H --> I["ParsedDocument(text, page_count=None, images=())"]
```

- **Off-loop parsing:** Execute `_parse_sync(raw, source)` via `await asyncio.to_thread(...)`.
- **DOM & security guards:** `trafilatura.utils.load_html` uses a fresh per-call `lxml.html.HTMLParser` (thread-safe, does not expand XML DTD/XXE/billion-laughs entities). Reject `load_html(raw) is None` (e.g., non-HTML binary bytes or malformed inputs) with `IngestionError(PARSE_FAILED, retryable=False)`. Reject DOM trees exceeding `max_html_elements` (default `200_000`, checked with early-exit `enumerate(tree.iter(), start=1)`) with `IngestionError(VALIDATION_ERROR, retryable=False)`.
- **Extraction config:** Build a fresh per-call `trafilatura.settings.use_config()` with `MAX_FILE_SIZE` set above `len(raw)` and `MIN_FILE_SIZE=1`, `MIN_OUTPUT_SIZE=1` so valid short FAQ pages are not silently dropped. Call `trafilatura.extract` with `url=source.ref`, `output_format="markdown"`, `include_formatting=True`, `include_tables=config.include_tables`, `include_links=config.include_links`, `include_images=config.include_images`, `include_comments=config.include_comments`, `favor_recall=config.favor_recall`, `favor_precision=config.favor_precision`, `with_metadata=False`, `deduplicate=False`.
- **Title prepend & sanitization:** If `config.prepend_title` is `True` and extracted Markdown lacks a level-1 `# ` heading, extract title via `extract_metadata(tree, default_url=source.ref, extensive=False).title` (sanitizing whitespace/control chars) and prepend `# {title}\n\n` when non-empty and not duplicating the first line. Pass output through shared `sanitize_markdown` (`_markdown.py`), reject blank results with `EMPTY_CONTENT`, reject `len(cleaned) > config.max_extracted_chars` with `VALIDATION_ERROR`, and return `ParsedDocument(text=cleaned, page_count=None, page_routes=(), images=())`.

## 4. Delivery roadmap

### Slice 1 — URL-safe `HttpSourceFetcher` & settings (`ahmedhasan/task-2.8/implement-web-URL-trafilatura`)

- [x] **Done** · **Depends on:** None · **Satisfies:** `AC-2`, `AC-3`, `AC-4`, `AC-6 (partial)`
- **Scope:** Add `UrlParserConfig` (`_url_config.py`), `IngestionUrlSettings` + `IngestionFetchSettings` URL fields in `settings.py` and `config/default.yaml`; extend `HttpSourceFetcher` for `SourceType.URL` with separate URL host/HTTPS rules, manual SSRF-validated redirect loop, HTML content-type acceptance across charsets, and bounded streaming `gzip`/`deflate` decompression.
- **Exports / reuses:** `UrlParserConfig` and `SourceType.URL` fetch path reused by Slices 2 and 3.
- **Areas:** `src/felops/adapters/ingestion/_url_config.py`, `src/felops/adapters/ingestion/fetcher.py`, `src/felops/app/settings.py`, `config/default.yaml`, `tests/unit/services/test_ingestion_pipeline.py`, `tests/unit/app/test_settings.py`.
- **Verification:** Offline unit tests for URL fetch happy path, host-policy isolation from file `allowed_hosts`, HTTPS-only & `url_require_https`, redirect chains/relative `Location`/loops/hop caps/SSRF redirect hop rejection/`https -> http` downgrade blocking, streaming `gzip`/`deflate` + decompression bomb rejection + corrupt stream rejection, non-HTML rejection, and settings YAML/env/validator tests (updating `test_http_source_fetcher_rejects_unsupported_source_type_before_network` to `SourceType.TEXT`); `ruff`, `lint-imports`, `pytest -m "not live"`.
- **Session notes:** Implemented Slice 1 with IP-literal SSRF pre-checks in `HttpSourceFetcher._resolve` and verified `uv run ruff check .`, `uv run lint-imports` (5 kept), `uv run pytest -m "not live"` (1804 passed, 33 skipped, 16 deselected), and `bash bin/check-agent-workflow.sh`.

### Slice 2 — `TrafilaturaUrlParser` adapter & dependency pin (`ahmedhasan/task-2.8/implement-web-URL-trafilatura`)

- [x] **Done** · **Depends on:** Slice 1 · **Satisfies:** `AC-1 (partial)`, `AC-5`, `AC-6`
- **Scope:** Pin `trafilatura==2.4.0` in `pyproject.toml`, update `uv.lock`, and forbid `trafilatura`/`courlan`/`htmldate` outside `adapters/` in `import-linter`; implement `TrafilaturaUrlParser` behind `DocumentParser` with off-loop `asyncio.to_thread`, DOM cap, boilerplate-stripped EN/AR Markdown extraction, optional `# <title>` prepend, shared `sanitize_markdown`, and lazy exports in `adapters/ingestion/__init__.py`.
- **Exports / reuses:** `TrafilaturaUrlParser` wired into `app/container.py` in Slice 3.
- **Areas:** `pyproject.toml`, `uv.lock`, `src/felops/adapters/ingestion/url_parser.py`, `src/felops/adapters/ingestion/__init__.py`, `tests/unit/adapters/test_url_parser.py`.
- **Verification:** Offline unit & security tests covering EN & AR HTML (headings, lists, GFM tables, boilerplate removal), non-UTF-8 `windows-1256` Arabic HTML, `# <title>` prepend vs existing `<h1>`, `include_links`/`include_images` toggles, XXE/DTD & billion-laughs safety, non-HTML binary → `parse_failed`, SPA/empty HTML → `empty_content`, DOM cap & char cap → `validation_error`, deterministic content hashes across workspaces (`deduplicate=False`), and off-loop execution; `ruff`, `lint-imports`, `pytest -m "not live"`.
- **Session notes:** Pinned `trafilatura==2.4.0` (Apache-2.0), updated `uv.lock`, implemented `TrafilaturaUrlParser` and lazy exports, and verified `uv run ruff check .`, `uv run lint-imports` (5 kept), `uv run pytest -m "not live"` (1816 passed, 33 skipped, 16 deselected), and `bash bin/check-agent-workflow.sh`.

### Slice 3 — Container wiring, fixtures, mock backend, E2E tests & living docs (`ahmedhasan/task-2.8/implement-web-URL-trafilatura`)

- [x] **Done** · **Depends on:** Slice 2 · **Satisfies:** `AC-1`, `AC-7`
- **Scope:** Wire `TrafilaturaUrlParser`, URL fetch settings, and per-type byte/char limits in `app/container.py` (with upfront config validation and deferred import); add EN & AR HTML KB fixtures and serve `.html` as `text/html; charset=utf-8` in `mocks/mock_backend/app.py`; add `INGESTION__FETCH__URL_ALLOW_PRIVATE_HOSTS=["mock-backend"]` to `docker/docker-compose.yml`; add E2E API integration tests and container lazy-import tests; update `docs/project-context.md`, Design §3/§5/§8.5, and this plan's status.
- **Areas:** `src/felops/app/container.py`, `mocks/mock_backend/app.py`, `fixtures/kb/en/sample-page.html`, `fixtures/kb/ar/sample-page.ar.html`, `docker/docker-compose.yml`, `tests/integration/test_url_ingestion.py`, `tests/unit/api/test_container.py`, `tests/unit/mocks/test_mock_backend.py`, `docs/project-context.md`, `docs/new_version/ai_system_design_and_architecture.md`.
- **Verification:** End-to-end API integration tests (`POST /workspaces/{id}/knowledge-sources` with `type: "url"` → `GET` returns `ready` with `chunks >= 1` for EN & AR pages, workspace isolation, redirect + gzip E2E, SSRF/non-HTML/SPA/corrupt/oversized failure paths), subprocess lazy-import check confirming `trafilatura`/`courlan`/`htmldate` stay unloaded until ingestion is enabled, full CI suite (`uv run ruff check .`, `uv run lint-imports`, `uv run pytest -m "not live"`, Compose config check, `bash bin/check-agent-workflow.sh`), and fresh-eyes review.
- **Session notes:** Wired `TrafilaturaUrlParser` and URL fetch/limit settings in `app/container.py`, added EN/AR `.html` KB fixtures + `mock_backend` support + Compose URL private-host override, added E2E/container/mock tests, updated `docs/project-context.md` and Design §3/§5/§8.5, and verified all 5 CI checks (`ruff`, `lint-imports` 5 kept, `pytest -m "not live"` 1826 passed / 33 skipped / 16 deselected, Compose config check, `check-agent-workflow.sh`).

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **SSRF bypass via HTTP redirects or DNS rebinding:** Mitigated by keeping `httpx` `follow_redirects=False`, manually validating scheme/host/DNS-pinned IPs on every hop, blocking `https -> http` downgrades, and keeping `url_allow_private_hosts` empty by default in production.
  - **Decompression bombs or pathological HTML DOM trees:** Mitigated by enforcing `max_url_bytes` on both raw wire bytes and streaming `zlib.decompressobj` output (`max_length = remaining + 1`), rejecting chained encodings, and capping DOM nodes at `max_html_elements` (`200_000`) before extraction.
  - **JS-rendered SPAs or WAF-blocked websites returning empty/403 pages:** Mitigated by sending clean browser-compatible `Accept`/`User-Agent` headers and mapping empty shells to explicit `empty_content` (`retryable=False`) and 429/5xx to `fetch_failed` (`retryable=True`); headless browser rendering remains explicitly out of scope for V1.
  - **Cross-workspace deduplication bleed or daily hash drift:** Mitigated by passing `deduplicate=False` and `with_metadata=False` to `trafilatura.extract` and testing identical-URL multi-workspace ingestion explicitly.
  - **Unintended `uv.lock` churn:** Regenerate `uv.lock` intentionally only in Slice 2 when pinning `trafilatura==2.4.0`.
- **Deploy order:** Rebuild `api` container (picks up `trafilatura==2.4.0` wheel and updated `config/default.yaml` / Compose URL private-host dev override) → deploy. No Postgres, Qdrant, or Backend changes required.
- **Rollback:** Clean `git revert` of the Task 2.8 PR; no schema or persistent data rollback required.
