# Implementation plan: Backend webhook sender (Task 3.10)

- **Status:** Done
- **Created:** 2026-12-17 · **Task:** 3.10 · **Brief:** [brief.md](brief.md) · **Issue:** [#41](https://github.com/FelOps-platform/felops-ai/issues/41)

## 1. Goal & key decisions

Add the REST `BackendWebhookSender` adapter implementing `EventSender` (`ports/events.py`) plus
`MessageService` hook points and container wiring so every Contract §9 webhook (`job.completed`,
`approval.required`, `ingestion.status`, with `usage.recorded` accepted for Task `5.4`) is delivered
to the Backend `POST /webhooks/ai` sink fail-soft.

- **Owning docs:** [Execution Plan Task 3.10](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [Contract §2, §5.1, §6.2 & §9](../../new_version/ai-service-contract.md), [Design §7.1, §7.2 & §8](../../new_version/ai_system_design_and_architecture.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0002](../../adr/ADR-0002-workspace-isolation.md).
- **Code blueprints:** `src/felops/adapters/connector/backend.py` (wire ID coercion, headers, lazy `httpx.AsyncClient`, close) and `src/felops/adapters/connector/catalog.py` (retry/timeout/sanitized logging pattern), `src/felops/ports/jobs.py` (Protocol style), `src/felops/services/message_service.py` (`_publish_event`, `_flush_buffered`, `run_graph_job`), `src/felops/services/knowledge_sources.py` (`_run` final update), `src/felops/app/container.py` + `src/felops/api/main.py` (wiring and LIFO teardown).
- **External assumptions:** The Backend's `POST /webhooks/ai` handler accepts the existing Contract §9 envelope, authenticates with the AI identity bearer token, returns `2xx` on success, and deduplicates by `event_id`; the mock sink already does this. The real Backend handler should accept `job.completed` with `status: "done"` or `"failed"` plus optional `error`, and nullable `conversation_id`/`job_id` on `ingestion.status` (coordination note below; contract file left untouched).

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Port & adapter boundary | Unified `EventSender` Protocol in `src/felops/ports/events.py` (`async send(event) -> bool | None`); `BackendWebhookSender` in `src/felops/adapters/connector/webhook.py`, exported from `adapters/connector/__init__.py` | Reuses Task `3.11`'s `EventSender` seam cleanly across both `MessageService` and `KnowledgeSourceService`, keeps services free of `httpx`/adapters, and satisfies `import-linter` layers. |
| Wire serialization | Pure `WEBHOOK_EVENT_TYPES` + `serialize_webhook_payload(envelope)` in `src/felops/domain/events.py`; shared `to_wire_id` moved from `backend.py` into `src/felops/domain/workspace.py` (preserving >4,300-digit numeric strings as strings) | Single tested Contract §9 wire shape and ID coercion for connector, sender, and services; non-webhook event types raise `ValueError` and huge numeric IDs never crash serialization. |
| `job.completed` outcomes | Emit after every persisted terminal transition: `data={"status": "done"}` for `done` and `data={"status": "failed", "error": "<code>"}` for `failed`; silent runs and failures allocate monotonic `seq` via `EventBus.next_seq()` (with `seq=0` fallback only when `EventBus` is unavailable) while SSE history stays unchanged | "Done when: Sink receives" requires silent `human_control` completions too; monotonic per-conversation `seq` avoids out-of-order `seq=0` deliveries while failed/cancelled runs project cleanly. |
| Approval hook ordering | Send `approval.required` from awaited `_flush_buffered()` after `waiting_approval` + `approval_id` persist and after EventBus publish, reusing the published envelope (falling back to `EventBus.next_seq()`, or `seq=0` only when `EventBus` is unavailable) | Matches Contract §5.1 data keys and guarantees Backend never sees an approval it cannot find in the DB. |
| Resume dedupe | Paused job finalized silently by `resume_approval()` sends no webhook, and unstarted pre-`202` resume aborts skip `job.completed`; only an active resume job's `run_graph_job` completion emits | Avoids duplicate `job.completed` for one paused conversation turn and prevents false completion webhooks when `resume_approval()` aborts before returning `202`. |
| Ingestion hook | Reuse Task `3.11`'s `KnowledgeSourceService._emit_status` (`EventSender`), emitting `processing` asynchronously from `_run()` and checking `latest is not None and latest.job_id == job_id` before terminal `ingestion.status` | Keeps `POST /knowledge-sources` (`202`) non-blocking during webhook retries, prevents phantom webhooks on deleted/superseded sources, and wires `BackendWebhookSender` into the persisted lifecycle. |
| Delivery policy | Per-attempt timeout default `min(backend.timeout, 3.0)` (configurable `webhook_timeout` in `(0, 30.0]`), `max_attempts=3`, exponential backoff `retry_interval * 2**(attempt-1)` (default `0.25s`), honor numeric `429` `Retry-After` capped at `5.0s`, retry `408`/`429`/`5xx`/transport/timeout, reject URL query strings/fragments in `BackendConnectorConfig`, fail-soft `False`, log `401`/`403` at ERROR and other errors at WARNING (with `felops` `INFO` logging in `lifespan`); never swallow `CancelledError` | Bounded inline latency, clean config URLs, `429` respect without unbounded stalls, visible Docker INFO logs, and no job failure from a bad sink; no token or payload logging. |
| Cancellation-path completion | Preserve `pending_approval_webhook` / `pending_terminal_webhook` across `CancelledError` and await shielded DB transitions + webhook sends with a `1.5s` timeout cap | Preserves fail-soft cancellation and bounds shutdown latency even if the sink stalls or cancellation hits mid-flush. |
| Wiring & lifecycle | Auto-build sender from validated connector config when `BACKEND__URL` + `AUTH__AI_IDENTITY_TOKEN` are set; allow `init_container(event_sender=...)`; create HTTP client lazily on first send; append sender to lifespan close tuple so shutdown order is `message_service → event_bus → knowledge_sources → embedding → vector_store → connector → catalog_source → event_sender → postgres` | Keeps startup client-count behavior unchanged, unifies `KnowledgeSourceService` and `MessageService` on `Container.event_sender`, and closes sender before Postgres. |

## 2. Contracts & pre-deploy prerequisites

### Endpoints

- **Auth & scope:** Outbound only — the AI Service sends `Authorization: Bearer <AUTH__AI_IDENTITY_TOKEN>` to the Backend. No new inbound routes. The existing `/workspaces/{workspace_id}/...` API surface is unchanged.

| Method & Path (outbound) | Contract § | Success | Errors |
| --- | --- | --- | --- |
| `POST {BACKEND__URL}/webhooks/ai` | §2, §9 | Any `2xx` (mock returns `202 {"received": true, "duplicate": bool}`) | Transient retried then fail-soft; `408`, `429`, `5xx`, transport/timeout retried; other `4xx` fail immediately |

### New payload & error contracts

The Contract §9 envelope is unchanged and `docs/new_version/ai-service-contract.md` is **not edited**.

| Surface | Schema / Bounds | Notes |
| --- | --- | --- |
| `job.completed` webhook `data` | `{"status": "done"}` or `{"status": "failed", "error": "internal_error" \| "cancelled"}` | Failure outcome shape is not spelled out in Contract §9; flagged for Backend coordination. |
| `approval.required` webhook `data` | Existing Contract §5.1 keys: `approval_id`, `action`, `integration`, `params`, `params_hash`, `effect_summary`, `expires_at` | Exactly matches the SSE `approval.required` envelope. |
| `ingestion.status` webhook `data` | `source_id` (integer), `agent_id` (integer), `status` (`processing` \| `ready` \| `failed`), `chunks`, `error` (string or `null`) | Envelope `conversation_id` is `null`, `job_id` is the ingest `job_id` (or `null` if blank), and `seq=0`. |
| `usage.recorded` | Accepted by `WEBHOOK_EVENT_TYPES` and serialization | Emission belongs to Task `5.4`. |
| Wire envelope IDs | Numeric `workspace_id`, `agent_id`, `conversation_id`, `job_id`, `data.source_id`, `data.agent_id` coerced to integers; non-numeric stay strings; blank `conversation_id`/`job_id` become `null` | Matches `BackendConnector` wire behavior and mock sink schema. |

### Dependencies & pre-deploy

- **New packages:** None (`httpx`, `pydantic`, `asyncio` already pinned).
- **Pre-deploy:**
  - New `BackendSettings` fields in `src/felops/app/settings.py` and defaults in `config/default.yaml`: `webhook_timeout: 3.0` (`gt=0, le=30.0`), `webhook_max_attempts: 3` (`ge=1`), `webhook_retry_interval: 0.25` (`ge=0`). Env overrides: `BACKEND__WEBHOOK_TIMEOUT`, `BACKEND__WEBHOOK_MAX_ATTEMPTS`, `BACKEND__WEBHOOK_RETRY_INTERVAL`. `BackendConnectorConfig` also rejects URLs containing query parameters or fragments, and `429` `Retry-After` delays are capped at `5.0s`.
  - Backend-side coordination: the Backend `POST /webhooks/ai` handler should accept `job.completed` with `status: "done" | "failed"` and optional `error`, and nullable `conversation_id`/`job_id` for `ingestion.status`. The Backend's copy of the shared contract may later document `job.completed`'s `data` keys; this repo's contract copy is untouched.
  - No SQL migrations, Compose service changes, or `.env.example` additions. `lifespan` calls `_configure_logging()` so `felops.*` `INFO` logs emit under bare `uvicorn` in Docker without polluting `pytest` `caplog`.

## 3. Technical design & invariants

### Data, workspace scope & storage

- **State & storage:** No new persistence. Webhook envelopes are built in memory from the job/source records; the `EventEnvelope` includes a generated `event_id`, `seq`, UTC `ts`, and workspace scope. `usage.recorded` requires no storage here.
- **Workspace scope:** Envelopes use the same `workspace_id`/`agent_id`/conversation/job scope as the SSE event. Ingestion envelopes use the source record's `workspace_id` and `agent_id` and omit conversation/job (`null` on the wire). Logs include only `event_id`, `event_type`, `workspace_id`, status/attempt/elapsed/reason metadata.
- **Redaction & I/O:** The sender never logs the bearer token, payload `data`, `params`, or response bodies; exception logs use `type(exc).__name__` only. Outbound calls use a lazy-owned `httpx.AsyncClient` with `base_url`, `Accept: application/json`, JSON body, per-attempt timeout, and bounded retries; injected clients are left open on `close()`.
- **Fail-soft:** `EventSender.send` returns `False` (or `None` for test fakes) on delivery failure; service call sites also catch non-`CancelledError` exceptions from injected senders. `asyncio.CancelledError` always propagates.

### Service hook points

- **`MessageService` (`run_graph_job`):**
  - `_publish_event` returns the published `EventEnvelope` (or `None` on bus failure); `_emit_trace_event_to_bus` optionally captures published envelopes while still returning whether `message.final` was published.
  - `_flush_buffered()` is async: flushes buffered approval events to the bus, captures the `approval.required` envelope (falling back to `EventBus.next_seq()`, or `seq=0` only when `EventBus` is unavailable), tracks `pending_approval_webhook`, and awaits `_send_webhook(event_sender, approval_envelope)`.
  - DONE: after `_transition_job_record(..., DONE)` succeeds, publish SSE `job.completed` only when `final_published` (unchanged behavior) and always send `job.completed` webhook using the published envelope or `EventBus.next_seq()` (falling back to `seq=0` only when `EventBus` is unavailable); failed transition sends neither.
  - FAILED (exception): publish `error` SSE unchanged; only if the shielded/awaited `FAILED` transition succeeds send `job.completed` with `status: "failed"`, `error: "internal_error"`.
  - CANCELLED: preserve `pending_approval_webhook` / `pending_terminal_webhook` across `CancelledError` and await shielded DB transitions and webhook sends within `1.5s`.
  - `resume_approval()`: unstarted pre-`202` resume aborts finalize silently without emitting `job.completed`.
- **`MessageService` construction:** optional `event_sender: EventSender | None = None` passed to both interactive and resume `run_graph_job` tasks.
- **`KnowledgeSourceService`:** Task `3.11`'s `sender: EventSender | None = None` receives `Container.event_sender`; `processing` is emitted asynchronously inside `_run()` (so `202` returns immediately), and `_finish_attempt` verifies the record is neither deleted nor superseded before `_emit_status`.
- **`init_container` & `lifespan`:** resolves `connector_config` when any of connector/catalog/event sender is missing and `BACKEND__URL` is set; builds `BackendWebhookSender` with settings; wires it into `MessageService`, `KnowledgeSourceService`, and `Container.event_sender`; supports explicit `event_sender` override. `lifespan` calls `_configure_logging()` before startup and registers close callbacks so the sender closes after catalog source and before Postgres (which is pushed first and runs last).

## 4. Delivery roadmap

### Slice 1 — Domain serialization, port, adapter & settings (`seif/feat/3.10-backend-webhook-sender`)

- [x] **Done (#168)** · **Depends on:** None · **Satisfies:** `AC-4`, `AC-7`
- **Scope:** `to_wire_id` in `domain/workspace.py`; `WEBHOOK_EVENT_TYPES` + `serialize_webhook_payload` in `domain/events.py`; `EventSender` in `ports/events.py`; `BackendWebhookSender` with retries/timeout/logging/close/validation; `BackendSettings` webhook fields + `config/default.yaml`; adapter export; domain and adapter tests including mock-backend sink round-trip.
- **Exports / reuses:** `to_wire_id`, `serialize_webhook_payload`, `WEBHOOK_EVENT_TYPES`, `EventSender`, `BackendWebhookSender`.
- **Areas:** `src/felops/domain/`, `src/felops/ports/`, `src/felops/adapters/connector/`, `src/felops/app/settings.py`, `config/default.yaml`, `tests/fakes/webhooks.py`, `tests/unit/domain/test_webhook_payload.py`, `tests/unit/adapters/test_backend_webhook_sender.py`.
- **Verification:** `tests/unit/domain/test_webhook_payload.py` (ID coercion, allow-list, envelope fields, null optionals) and `tests/unit/adapters/test_backend_webhook_sender.py` (headers/path, 2xx, retries/backoff, permanent errors, timeout, cancellation, sanitized logs, lazy client/close, mock sink acceptance/dedupe) pass.

### Slice 2 — Service hooks, wiring, lifecycle & work record (`seif/feat/3.10-backend-webhook-sender`)

- [x] **Done (#168)** · **Depends on:** Slice 1 · **Satisfies:** `AC-1`, `AC-2`, `AC-3`, `AC-5`, `AC-6`, `AC-7`
- **Scope:** `MessageService` completion/pause/cancel/failure hooks and resume propagation; `KnowledgeSourceService` final status hook; container construction/overrides and lifespan close ordering; `test_backend_webhooks.py`, knowledge-source webhook tests, approval-resume dedupe test, container/settings tests, mock-backend end-to-end service tests; brief/plan and `docs/project-context.md`.
- **Areas:** `src/felops/services/message_service.py`, `src/felops/services/knowledge_sources.py`, `src/felops/app/container.py`, `src/felops/api/main.py`, `tests/unit/services/`, `tests/unit/api/`, `docs/work/3.10-backend-webhook-sender/`, `docs/project-context.md`.
- **Verification:** targeted service, domain, adapter, settings, and Linux `tests/unit/api/test_container.py` suites pass (historically Windows host App Control blocked `psycopg` `pq` DLL on `test_container.py`, now verified portably on Linux); `ruff` and import contracts pass; mock sink receives and dedupes all three live webhooks.

### Slice 3 — Review hardening & live E2E QA (`#168`)

- [x] **Done (#168)** · **Depends on:** Slice 2 · **Satisfies:** `AC-1`, `AC-2`, `AC-3`, `AC-4`, `AC-5`, `AC-6`, `AC-7`
- **Scope:** Enforce `webhook_timeout` `gt=0, le=30.0`, rename `_DEFAULT_ATTEMPT_TIMEOUT_SECONDS`, honor `429` `Retry-After` capped at `5.0s`, reject URL query/fragments in `BackendConnectorConfig`, preserve >4,300-digit numeric IDs in `to_wire_id`, allocate monotonic `EventBus.next_seq()` (with `seq=0` fallback only when `EventBus` is unavailable), emit `processing` asynchronously from `KnowledgeSourceService._run()`, preserve `pending_approval_webhook`/`pending_terminal_webhook` across cancellation with `1.5s` cap, skip `job.completed` on unstarted pre-`202` resume aborts, configure `felops` `INFO` logging in `lifespan`, and align SDD docs (`project-context.md`, `tree.txt`, `brief.md`, `plan.md`).
- **Areas:** `src/felops/domain/workspace.py`, `src/felops/adapters/connector/`, `src/felops/app/settings.py`, `src/felops/api/main.py`, `src/felops/services/`, `tests/unit/`, `docs/`.
- **Verification:** unit tests for overlong IDs, URL validation, `429` `Retry-After`, timeout bounds, `EventBus.next_seq()`, non-blocking ingestion `processing`, cancellation preservation, container `webhook_timeout` wiring, and `_configure_logging()`, plus `ruff` and `bin/check-agent-workflow.sh` pass.

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **Inline webhook latency slows shutdown or job teardown:** Bounded attempts (default 3), `min(backend.timeout, 3s)` default per-attempt timeout (`webhook_timeout` bounded to `<= 30.0s`), exponential `0.25s`/`0.5s` backoff, `429` `Retry-After` capped at `5.0s`, and a `1.5s` cap on cancellation-path webhook sends.
  - **Backend rejects failed `job.completed` shape or null ingestion IDs:** Sender is fail-soft and logs only sanitized metadata; documented as a Backend coordination item before real Backend rollout.
  - **Auth misconfiguration (`401`/`403`):** Logged at ERROR with event metadata only, no retries, no token leakage.
  - **Duplicate completions on approval resume:** Only the resume job's `run_graph_job` emits `job.completed`; the silently finalized paused job never calls the hook.
- **Deploy order:** Standard deploy; optionally configure the Backend handler before enabling production traffic, and add the three `BACKEND__WEBHOOK_*` env keys only if tuning defaults. No data migration.
- **Rollback:** Clean `git revert`; stored Backend webhooks remain deduped by `event_id`, and removing the hooks restores prior SSE-only behavior without schema changes.
