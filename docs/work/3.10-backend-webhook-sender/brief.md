# Feature brief: Backend webhook sender (Task 3.10)

- **Status:** Done
- **Created:** 2026-12-17 · **Plan:** [plan.md](plan.md) · **Issue:** [#41](https://github.com/FelOps-platform/felops-ai/issues/41)

## Context & goal

The AI Service already publishes Contract §9 events over SSE, but the Backend receives no
`job.completed`, `approval.required`, or `ingestion.status` webhooks at `POST /webhooks/ai`. Without
them the Backend cannot project job outcomes, show the approval queue, or show knowledge-source
ingestion results from its own data.

Delivering every Contract §9 webhook (with the `usage.recorded` transport seam ready for Task `5.4`)
completes the Backend integration boundary so the mock and real Backend sinks receive the same
validated envelopes the API and SSE surfaces already produce.

- **Product constraints:**
  - **Workspace isolation:** webhook envelopes carry the same `workspace_id`, `agent_id`,
    `sub_agent_id`, `conversation_id`, and `job_id` scope as the corresponding SSE event (or
    nullable conversation/job IDs for ingestion), never cross-workspace data.
  - **No duplicate completions:** pausing for approval emits no `job.completed`; the silently
    finalized paused job in an approval resume emits no duplicate `job.completed` (the resume job
    emits its own completion).
  - **Fail-soft delivery:** a webhook failure must never fail a job turn, block an approval pause,
    or flip an ingested source's stored status.
  - **No secrets in logs:** the AI identity token and webhook payload bodies (including approval
    `params`) are never logged.

## Non-goals

- **`usage.recorded` emission and token/cost accounting:** Owned by Task `5.4`; Task `3.10` only
  provides the sender and serialization seam for it.
- **Durable outbox, replay, or background queue for webhooks:** Deliveries happen inline in the
  owning background task with bounded retries; durable event storage is Task `4.4`.
- **Backend-side webhook handler changes:** Owned by the Backend repository; this task flags the
  handler expectations needed for `job.completed` failures and nullable ingestion IDs.
- **Postgres persistence of knowledge sources or ingestion jobs:** Owned by Task `3.11`.
- **Editing `docs/new_version/ai-service-contract.md`:** Shared with the Backend; left unchanged.

## User flows

1. **Completed turn:** A customer message finishes successfully; after the job transitions to
   `done`, the Backend webhook sink receives one `job.completed` webhook with `status: "done"`.
2. **Silent terminal turn:** A `human_control` (or other silent) turn finishes without SSE output;
   the job transitions to `done` and the Backend still receives one `job.completed` webhook.
3. **Failed or cancelled turn:** The graph fails or the background task is cancelled; after the
   job transitions to `failed`, the Backend receives one `job.completed` webhook with `status:
   "failed"` and the sanitized error code.
4. **Approval pause:** The run hits `requires_approval`; `waiting_approval` and the `approval_id`
   are persisted, SSE publishes `approval.required`, and the Backend receives one
   `approval.required` webhook with the exact Contract §5.1 data keys.
5. **Approval decision and resume:** The Backend posts a decision; the resume job runs to
   completion and emits its own `job.completed` webhook while the paused job is finalized silently
   without a second completion webhook.
6. **Knowledge ingestion finishes:** Ingestion completes or fails, the source record is updated,
   and the Backend receives one `ingestion.status` webhook with the wire-format counts and error
   code.

## Acceptance criteria

- [x] **AC-1 (`job.completed` terminal outcomes):** Every job that transitions to a terminal status
  emits exactly one `job.completed` webhook after the transition persists: `data={"status": "done"}`
  for `done` (including silent runs with no SSE `job.completed` event, allocating monotonic
  sequence numbers via `EventBus.next_seq()` with `seq=0` fallback only when `EventBus` is
  unavailable) and `data={"status": "failed", "error": "<sanitized code>"}` for `failed`
  (`internal_error` or `cancelled`). A failed/denied DB transition suppresses the webhook, and
  pausing for approval emits no `job.completed` webhook.
- [x] **AC-2 (Approval pause webhook):** On a LangGraph approval interrupt, the `approval.required`
  webhook is sent only after `waiting_approval` and `approval_id` are stored and after the
  `approval.required` SSE event is published, reusing its monotonic `EventBus` envelope (or
  allocating via `EventBus.next_seq()`, falling back to `seq=0` only when `EventBus` is
  unavailable) with data keys `approval_id`, `action`, `integration`, `params`, `params_hash`,
  `effect_summary`, and `expires_at`.
- [x] **AC-3 (Ingestion status webhook):** `KnowledgeSourceService` (Task `3.11`) emits
  `ingestion.status` (`processing` asynchronously from the background ingestion task `_run()` so
  `POST /knowledge-sources` (`202`) never blocks on webhook retries, plus terminal `ready` /
  `failed`) through `EventSender` with integer `source_id` and `agent_id`, `status`, `chunks`,
  `error` (nullable error code), monotonic/fallback envelope `seq`, default `sub_agent_id`,
  `conversation_id` serialized as `null`, and the ingest `job_id` (blank -> `null`); cancellation
  or deleted/superseded source during ingestion sends none.
- [x] **AC-4 (Contract §2/§9 transport):** The Backend webhook sender posts to
  `{BACKEND__URL}/webhooks/ai` with `Authorization: Bearer <AUTH__AI_IDENTITY_TOKEN>`, treats any
  `2xx` as success, sends the Contract §9 envelope with numeric IDs coerced to integers and blank
  optional IDs as `null`, retries only transient failures (`408`, `429`, `5xx`, transport errors,
  per-attempt timeouts) with bounded attempts and exponential backoff, returns `False` instead of
  raising on delivery failure, propagates cancellation, logs only sanitized metadata, and closes
  its owned HTTP client.
- [x] **AC-5 (Wiring, settings and lifecycle):** `BackendWebhookSender` is created only when
  `BACKEND__URL` and `AUTH__AI_IDENTITY_TOKEN` are configured (or injected explicitly via
  `event_sender`), is passed to both `MessageService` and `KnowledgeSourceService`, exposes
  validated `webhook_timeout`, `webhook_max_attempts`, and `webhook_retry_interval` settings with
  defaults in `config/default.yaml`, and is closed during lifespan teardown before Postgres.
- [x] **AC-6 (Sink receives & fail-soft isolation):** The mock Backend webhook sink receives and
  deduplicates by `event_id` the `job.completed`, `approval.required`, and `ingestion.status`
  webhooks produced through the sender, and sender exceptions or failures never change job status,
  SSE history, approval pause persistence, or stored ingestion results.
- [x] **AC-7 (Interfaces, layers and docs):** The `EventSender` port lives in `ports/events.py`
  using only `domain/` types, the adapter lives in `adapters/connector/`, and the work record, plan,
  and `docs/project-context.md` reflect the delivered state and the Backend handler coordination
  note.

## References

- [Execution Plan — Task 3.10](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [Issue #41](https://github.com/FelOps-platform/felops-ai/issues/41)
- [AI Service Integration Contract §2, §5.1, §6.2, §8 & §9](../../new_version/ai-service-contract.md)
- [AI System Design & Architecture §7.1, §7.2 & §8](../../new_version/ai_system_design_and_architecture.md)
- [ADR-0001 Ports-and-adapters layering](../../adr/ADR-0001-ports-and-adapters-layering.md)
- [ADR-0002 Workspace isolation](../../adr/ADR-0002-workspace-isolation.md)
- [Task 3.2 brief](../3.2-approval-gate/brief.md) and [Task 3.2 plan](../3.2-approval-gate/plan.md)
- [Task 3.4 brief](../3.4-approval-decision-endpoint/brief.md) and [Task 3.4 plan](../3.4-approval-decision-endpoint/plan.md)

## Open decisions

None.
