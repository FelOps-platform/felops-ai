# Implementation plan: Catalog sync (Task 2.10)

- **Status:** Done ([#158](https://github.com/FelOps-platform/felops-ai/pull/158))
- **Created:** 2026-12-11 · **Task:** 2.10 · **Brief:** [brief.md](brief.md) · **Issue:** [#142](https://github.com/FelOps-platform/felops-ai/issues/142)

## 1. Goal & key decisions

Replace the boot-time seed as the registry's only catalog source: pull the full Backend snapshot at startup (`GET /catalog?full=true`), accept full pushes at runtime (`PUT /catalog`), and keep serving the seed whenever either path fails, so freshness improves without a new hard dependency on the Backend being reachable.

- **Owning docs:** [Design §4.1, §4.3 & §5](../../new_version/ai_system_design_and_architecture.md), [Contract §7](../../new_version/ai-service-contract.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0005](../../adr/ADR-0005-backend-catalog-and-effective-tools.md), [Task 2.4 plan](../2.4-graph-v2/plan.md).
- **Code blueprints:** `src/felops/ports/tools.py` (`ToolRegistryPort`), `src/felops/services/tool_registry.py` (seed loading and `apply_catalog` today), `src/felops/adapters/connector/backend.py` (owned-client and token pattern to mirror), `src/felops/api/deps.py` (`verify_backend_identity`, `get_tool_registry`).

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Pull seam | Add `CatalogSource.fetch_catalog()` plus `CatalogFetchError` in `ports/tools.py` | The sync service depends on a protocol returning a validated `CatalogSnapshot`; only the adapter touches `httpx`, keeping `services/` within its import contract. |
| Registry surface for sync | Widen `apply_catalog` to accept a mapping or a `CatalogSnapshot`; add `subagent_ids` and `predefined_tool_ids` to `ToolRegistryPort` | Pushes and pulls report which predefined (`P`) ids a snapshot misses without the service importing concrete manifests or the registry class. |
| Snapshot consistency | Pin one snapshot reference at the start of `effective_for`/`recompute`/`validate_args` | A push swapping the copy mid-call cannot leak a mix of old and new entries into a single read; the swap itself is one assignment after validation. |
| Sync orchestration | Own it in `services/catalog_sync.py` (`find_missing_predefined_tools`, `warn_missing_predefined_tools`, `apply_catalog_update`, `sync_catalog_on_startup`) | One testable place decides warn-vs-reject and fail-soft, shared by the push route and the lifespan instead of duplicated logic in both. |
| Startup client | `BackendCatalogClient` in `adapters/connector/catalog.py`, lazily owning its `httpx.AsyncClient`, bounded retries on transient failures only | Mirrors `BackendConnector` ownership; non-transient `4xx` (`408`/`429` retry) and invalid snapshots fail fast as non-retryable `CatalogFetchError` instead of burning startup time. |
| Push endpoint shape | Global `PUT /catalog` in `api/routes/catalog.py` with schemas in `api/schemas/catalog.py`, guarded by `verify_backend_identity` before JSON decoding | The catalog is global (no workspace id), auth runs before reading/decoding the request body (`500` when unset, `401` on mismatch), and `get_tool_registry` yields `503 tool_registry_not_configured` when unconfigured. |
| Wiring point | Build `Container.catalog_source` late from the validated connector config; run sync in `lifespan` before `yield` and close the client on shutdown | No source exists when `BACKEND__URL` is unset (seed-only boot, as today); injecting only `connector` when `BACKEND__URL` is set still builds `BackendCatalogClient` unless `catalog_source` is also injected. |

## 2. Contracts & pre-deploy prerequisites

### Endpoints

- **Auth & scope:** `PUT /catalog` is global and carries `Authorization: Bearer <BACKEND_IDENTITY_TOKEN>` via `verify_backend_identity`; the startup pull carries the AI identity token to the Backend (Contract §7).

| Method & Path | Contract § | Success | Errors |
| --- | --- | --- | --- |
| `PUT /catalog` (AI Service) | §7 | `200` with `{"applied": true}` | `401`, `422` redacted, `500` when `AUTH__BACKEND_IDENTITY_TOKEN` is unset, `503 tool_registry_not_configured` |
| `GET /catalog?full=true` (Backend, outbound) | §7 | `200` with the full tool list | Transient failures (network/timeout, `408`/`429`, `5xx`) retried bounded; non-transient `4xx`/invalid snapshot non-retryable |

- **Contract alignment note:** The AI side follows Contract §7 and `docs/new_version/` is not edited here. The Backend gap is recorded under **Risks** below for the consolidated contract-sync PR.

### Dependencies & pre-deploy

- **New packages:** None. The client reuses the pinned `httpx` already used by `BackendConnector` and the existing `CatalogSnapshot`/`ToolSpec` schema, whose eight fields per tool include the `result_summary`/`effect_summary` templates.
- **Pre-deploy:** No config keys, migrations, or Backend changes are required from this repo. Environments expecting sync set `BACKEND__URL` plus both identity tokens as they already do for tool execution and authenticated routes; the seed catalog copied into the image by task 2.4 remains the fallback.

## 3. Technical design & invariants

### Ports and registry (`ports/tools.py`, `services/tool_registry.py`)

- **New port surface:** `CatalogFetchError` (message, `retryable`, `status_code`) and the `CatalogSource` protocol sit beside `ToolRegistryPort`, which gains `apply_catalog(payload: Mapping | CatalogSnapshot)`, a `subagent_ids` property, and `predefined_tool_ids(sub_agent_id) -> frozenset[str] | None` (`None` for an unknown sub-agent).
- **Validate-then-swap:** `apply_catalog` validates the snapshot and every tool's JSON Schema (existing `_validate_schemas`) before assigning `self._catalog`; any failure raises and leaves the serving copy untouched, which is what makes both the `422` push path and the fail-soft pull safe.
- **Pinned reads:** `effective_for`, `recompute`, and `validate_args` bind the current snapshot to a local reference on entry and read only that reference, so a concurrent `apply_catalog` swap is either wholly before or wholly after a given read.
- **Coverage accessors:** `subagent_ids` exposes the registered manifest ids and `predefined_tool_ids` returns that sub-agent's `P_s`, giving `catalog_sync` everything it needs through the port — no service imports `adapters/` or reads manifest files itself.

### Sync service (`services/catalog_sync.py`)

- **`find_missing_predefined_tools`:** Walks `subagent_ids` × `predefined_tool_ids` against the serving snapshot and returns the `P` ids with no catalog entry.
- **`warn_missing_predefined_tools`:** Logs missing `P` ids and deprecated `P` ids as warnings; it never raises and never rejects a snapshot, because a deprecated tool dropping out of `E_s` is normal catalog evolution (diagnostics for users belong to task 4.10).
- **`apply_catalog_update`:** Applies a validated snapshot through the port, then warns about missing/deprecated `P` ids; used by the push route so push and pull share one apply path.
- **`sync_catalog_on_startup`:** Fetches via `CatalogSource`, applies, and warns exactly like a push; on `CatalogFetchError` (or any fetch/validation failure) it logs and returns leaving the seed copy serving — boot never waits on retries beyond the client's bounded transient policy.

### Backend client (`adapters/connector/catalog.py`)

```mermaid
flowchart TD
    L["lifespan before yield"] --> S["sync_catalog_on_startup"]
    S -->|fetch_catalog| C["BackendCatalogClient<br/>GET /catalog?full=true"]
    C -->|valid snapshot| A["apply_catalog_update<br/>swap + warn on P ids"]
    C -->|transient failure| R["bounded retries"]
    R -->|exhausted / non-transient 4xx / invalid| F["log, keep seed copy"]
    P["Backend PUT /catalog"] --> V["verify_backend_identity"]
    V --> A
```

- **`BackendCatalogClient`:** Implements `CatalogSource` from the validated connector config (base URL + AI identity token, the same config `BackendConnector` receives). The `httpx.AsyncClient` is created lazily on first fetch and owned by the client, with a `close()` the lifespan calls on shutdown; constructing the container never opens sockets.
- **Retry classification:** Network/timeout, `408`/`429`, and `5xx` server-side transient statuses retry a bounded number of times; non-transient `4xx` responses and snapshots that fail `CatalogSnapshot` validation raise `CatalogFetchError(retryable=False)` immediately. Errors carry no token or payload echo.
- **Validation:** The `?full=true` body is validated as a `CatalogSnapshot` (snapshot shape) in the adapter, and `ToolRegistry.apply_catalog` validates every tool's JSON Schema before swapping; on startup pull, a failure at either stage fails soft and keeps the seed catalog serving.

### Push endpoint (`api/schemas/catalog.py`, `api/routes/catalog.py`)

- **Thin transport:** The route is global (`PUT /catalog`, no workspace path), checks `verify_backend_identity` and `get_tool_registry` before reading or decoding the JSON body, parses and validates `CatalogPushRequest`, applies the snapshot through `apply_catalog_update`, and returns `200 {"applied": true}`.
- **Failure mapping:** Unset `AUTH__BACKEND_IDENTITY_TOKEN` returns `500`, auth mismatch returns `401` with `WWW-Authenticate: Bearer`, and an unconfigured registry answers `503 tool_registry_not_configured`; malformed JSON, invalid payload shape, or snapshot/JSON Schema failures answer `422` with redacted location/code/static-message details only (no submitted values, `$ref` URLs, duplicate `tool_id`s, or token material are echoed in responses or logs), and the registry's validate-then-swap guarantees the prior copy is intact.
- **Idempotence:** Delivery is at-least-once (Contract §7), so re-applying the same snapshot is a no-op swap that still returns `applied: true`.

### Wiring (`app/container.py`, `api/main.py`)

- **Late source construction:** `Container` gains `catalog_source`, built in `init_container` after connector-config validation from that same validated config, and left `None` when `BACKEND__URL` is unset. Because `connector_config` is resolved whenever `BACKEND__URL` is set and either `connector` or `catalog_source` is omitted, injecting only `connector` still validates `AUTH__AI_IDENTITY_TOKEN` and builds `BackendCatalogClient` unless `catalog_source` is also injected.
- **Lifespan order:** After the container is built and `app.state` is populated, `lifespan` awaits `sync_catalog_on_startup(catalog_source, tool_registry)` when both are present, strictly before `yield`; shutdown registers the client's `close()` alongside the other adapters'. Seed-only deployments behave exactly as they do today.

## 4. Delivery roadmap

### Slice 1 — Ports, pinned registry reads & sync service

- [x] **Done (#158)** · **Depends on:** None · **Satisfies:** `AC-4 (registry half)`, `AC-6 (warnings)`, `AC-7`
- **Scope:** Add `CatalogFetchError`/`CatalogSource` and widen `ToolRegistryPort`; implement pinned-snapshot reads, snapshot-accepting `apply_catalog`, `subagent_ids`, and `predefined_tool_ids` in `ToolRegistry`; add `services/catalog_sync.py` with find/warn/apply/startup-sync helpers.
- **Areas:** `src/felops/ports/tools.py`, `src/felops/services/tool_registry.py`, `src/felops/services/catalog_sync.py`, `tests/unit/services/test_tool_registry.py`, `tests/unit/services/test_catalog_sync.py`.
- **Verification:** Unit tests for per-call pinned reads and sequential swaps, validate-then-swap leaving the prior copy intact, missing/deprecated `P` reporting without raising, and fail-soft startup sync against a fake source; `uv run ruff check .`, `uv run lint-imports`.

### Slice 2 — Backend catalog client & `PUT /catalog` endpoint

- [x] **Done (#158)** · **Depends on:** Slice 1 · **Satisfies:** `AC-1`, `AC-4`, `AC-5`
- **Scope:** Implement `BackendCatalogClient` (lazy owned client, `GET /catalog?full=true` with the AI identity token, bounded transient retries including `408`/`429`, non-retryable non-transient `4xx`/invalid snapshots); add the global `PUT /catalog` route and schemas with Backend-identity auth before JSON decoding (`500` when unset, `401` on mismatch), `200 {"applied": true}`, `503` when unconfigured, and redacted `422` on invalid JSON/payloads/schemas.
- **Areas:** `src/felops/adapters/connector/catalog.py`, `src/felops/api/schemas/catalog.py`, `src/felops/api/routes/catalog.py`, `src/felops/api/main.py` (router registration), `tests/unit/adapters/test_backend_catalog_client.py`, `tests/unit/api/test_catalog.py`.
- **Verification:** Mock-transport tests for retry classification, lazy client creation, and token use; API tests for applied pushes, duplicate pushes, auth-before-JSON-decoding (`401`/`500`), `422`/`503` mapping, prior-catalog-intact on rejection, and redaction; `uv run ruff check .`, `uv run lint-imports`, `bash bin/check-agent-workflow.sh`.

### Slice 3 — Startup wiring, integration tests & living docs

- [x] **Done (#158)** · **Depends on:** Slice 2 · **Satisfies:** `AC-2`, `AC-3`, `AC-6`, `AC-8`
- **Scope:** Wire `Container.catalog_source` from the validated connector config, run fail-soft sync in `lifespan` before `yield`, close the client on shutdown; add in-process mock-backend `ASGITransport` lifespan and push coverage for startup initialization and push updates; assert every `P` id in `config/subagents/*.json` exists in the catalog; update this plan's status, `docs/project-context.md`, and `docs/tree.txt`.
- **Areas:** `src/felops/app/container.py`, `src/felops/api/main.py`, `tests/unit/adapters/test_backend_catalog_client.py`, `tests/unit/api/test_catalog.py`, `tests/unit/api/test_container.py`, `tests/unit/services/test_catalog_sync.py`, `docs/project-context.md`, `docs/tree.txt`, `docs/work/2.10-catalog-sync/`.
- **Verification:** In-process mock-backend tests proving the catalog is initialized from `GET /catalog?full=true` at startup (and that the real `httpx.AsyncClient` closes on shutdown), that a down/invalid Backend still boots on the seed, and that pushed snapshots update later reads; full offline suite (`uv run pytest -m "not live"`), `uv run ruff check .`, `uv run lint-imports`, `bash bin/check-agent-workflow.sh`.

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **Cross-service contract mismatch:** This follows the AI repo contract §7 (`PUT /catalog`, `GET /catalog?full=true`, 8 fields including templates); Backend PR #13 currently exposes `GET /internal/catalog` with 7 fields omitting templates — flagged for the post-Phase-2 consolidated contract-sync PR per team convention. Until that lands, the mock Backend implements the §7 shape for local verification and fail-soft startup keeps the seed serving against a real Backend that still mismatches.
  - **At-least-once push ordering gap (no catalog version/ETag yet):** Contract §7 does not yet carry a monotonic catalog version or ETag on `PUT /catalog`, so concurrent or delayed duplicate pushes are applied last-writer-wins; tracked alongside the Backend PR #13 contract-sync PR for a future monotonic version/ETag guard.
  - **A bad push corrupting the serving catalog:** Mitigated by validate-then-swap in the registry — payload and every JSON Schema are checked before the single assignment, so rejection leaves the prior snapshot wholly intact.
  - **Torn reads during a concurrent push:** Mitigated by pinned snapshot references in `effective_for`/`recompute`/`validate_args`; a read sees exactly one snapshot generation.
  - **Backend slow or down at boot delaying readiness:** Mitigated by bounded transient retries inside the client, fast failure on non-transient `4xx`/invalid snapshots, and fail-soft fallback to the seed — startup never blocks unboundedly on sync.
  - **Predefined tools silently vanishing from effective sets:** Mitigated by startup/push warnings naming missing and deprecated `P` ids and by the `P`-coverage test; user-facing `config:validate` diagnostics still belong to task 4.10.
  - **Token or payload leakage through sync errors:** Mitigated by redacted `422` details and fetch errors that carry status/retryability only; the AI token is sent solely as the Authorization header to the configured Backend base URL.
- **Deploy order:** Ship the AI Service (seed fallback makes this safe before any Backend change) → confirm `BACKEND__URL` and both identity tokens are set where sync is expected → Backend pushes take effect on the next `PUT /catalog` or restart. No database migration and no new packages.
- **Rollback:** Clean `git revert` of this task's PR restores seed-only catalog behavior (tasks 2.1/2.4); the catalog copy is in-process, so there is no persisted state to migrate back — the seed file simply serves again.
