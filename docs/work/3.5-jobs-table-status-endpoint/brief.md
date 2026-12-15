# Feature brief: Jobs table, status endpoint & approval lookup (Task 3.5)

- **Status:** Done
- **Created:** 2026-12-15 · **Plan:** [plan.md](plan.md) · **Issue:** [#36](https://github.com/FelOps-platform/felops-ai/issues/36) · **PR:** [#163](https://github.com/FelOps-platform/felops-ai/pull/163)

## Context & goal

Jobs need durable workspace-scoped status so the Backend can check whether a turn is queued, running, paused for approval, complete, or failed, including after service restarts. Persisting jobs also provides an approval ID lookup for Task `3.4`, makes interactive idempotency durable, and lets the service keep conversations locked while an approval is waiting.

Task `3.5` adds the jobs persistence and repository boundary, enforces allowed job transitions and conversation concurrency, and exposes `GET /workspaces/{workspace_id}/jobs/{job_id}` with the status response defined by Contract §8. The implementation in PR `#163` has been reviewed and fixed in the workspace, and Wave 4 live verification has passed.

- **Product constraints:**
  - **Workspace isolation:** A job can only be read, transitioned, or found by approval ID within its workspace. An unknown, malformed, or other-workspace job ID is reported as not found.
  - **Durable conversation lock:** A new interactive turn is blocked while its conversation has an active (`queued` or `running`) interactive or resume job, or any `waiting_approval` job regardless of job type, including across service restarts. A Task `3.4` resume job can run while the original job is waiting for approval.
  - **Pause ordering:** Persist `waiting_approval` and its `approval_id` before publishing `approval.required`, so event consumers never observe a pause before the job status reflects it.
  - **Status-only endpoint:** The status endpoint returns exactly the job status and requires Backend bearer authentication.

## Non-goals

- **Approval decision and resume endpoint:** Owned by Task `3.4`.
- **Tool executor idempotency ledger:** Owned by Task `3.6`.
- **Outbound webhooks:** Owned by Task `3.10`.
- **Ingestion status machine:** Owned by Task `3.11`.
- **Postgres events table and trace endpoint:** Owned by Task `4.4`.
- **Startup recovery of orphaned queued and running jobs:** Owned by Task `5.8`.
- **Shared Backend contract changes:** No edits to `ai-service-contract.md` are required.

## User flows

1. **Submit an interactive turn:** The request requires a non-blank `Idempotency-Key` header; a missing or blank header returns `400`. The service creates a workspace-scoped job and returns its ID, and repeating the same workspace key returns the existing job ID.
2. **Prevent overlapping conversation turns:** A new interactive turn receives `409` with the existing job ID whenever the conversation has an active (`queued` or `running`) interactive or resume job, or any `waiting_approval` job regardless of job type. The same key or conversation in another workspace remains isolated.
3. **Check job status:** The Backend calls `GET /workspaces/{workspace_id}/jobs/{job_id}` with bearer authentication and receives exactly `{"status": "..."}`. Invalid, unknown, and cross-workspace IDs receive `404 job_not_found`.
4. **Pause for approval:** When graph execution pauses for approval, the service persists `waiting_approval` with the approval ID before emitting `approval.required`. The paused job stays available after cancellation or graceful shutdown, and the conversation remains locked.
5. **Resume an approval:** Task `3.4` finds the paused job by approval ID, verifies it is waiting, then creates a resume job. The resume can proceed while the original job remains paused; the original job is finalized through a valid transition after the decision completes.

## Acceptance criteria

- [x] **AC-1 (Durable jobs):** Jobs are persisted in Postgres with workspace, conversation, agent, type, status, request, idempotency and approval identifiers, error, and lifecycle timestamps. The service uses the same repository behavior when Postgres is not configured.
- [x] **AC-2 (Workspace idempotency):** An interactive request requires a non-blank `Idempotency-Key` header; a missing or blank header returns `400`. The key is persisted per workspace, and repeating it returns `202` with the stored `job_id`. The same key is independent in another workspace; non-interactive or resume jobs may use a `NULL` repository key.
- [x] **AC-3 (Conversation concurrency and resume):** An interactive request is rejected with `409 {"job_id": "..."}` if the same workspace conversation has an active (`queued` or `running`) interactive or resume job, or any waiting-approval job regardless of type, including after a restart. A resume job is allowed while the prior job is waiting for approval, subject to active-job and checkpoint safeguards.
- [x] **AC-4 (Authenticated status lookup):** `GET /workspaces/{workspace_id}/jobs/{job_id}` requires Backend bearer authentication, returns exactly `{"status": "..."}` for a job in that workspace, and returns `404 job_not_found` for an unknown, non-UUID, or cross-workspace ID. Missing or invalid authentication returns `401` or `500` as appropriate.
- [x] **AC-5 (Valid transitions):** Job status changes follow the allowed transition rules; approval IDs are required only for `waiting_approval`, errors are accepted only for `failed`, terminal transitions set `finished_at`, duplicate approval IDs are rejected, and cross-workspace transitions cannot affect another job.
- [x] **AC-6 (Approval pause ordering and lookup):** A paused job is stored as `waiting_approval` with its approval ID before `approval.required` is emitted. Approval lookup resolves the corresponding job across statuses so callers can verify that it is currently waiting.
- [x] **AC-7 (Cancellation safety and shared runner):** Cancellation and graceful shutdown preserve a job already waiting for approval; genuine cancellation of other work transitions it to `failed` with a cancellation error. Streaming execution uses one runner for initial and resumed graph jobs and does not publish completion while paused.
- [x] **AC-8 (Offline verification):** The offline contract and unit suite, Ruff, and all seven import-layer contracts pass.
- [x] **AC-9 (Live verification):** Wave 4 live Postgres verification passed, including applying `0002_jobs.sql` after the `prepare_threshold=None` / `prepare=False` fixes; DeepSeek and Mock Backend checks passed; all 4 tests in `tests/integration/test_jobs_live.py` passed; and the live uvicorn server passed the `SIGTERM` restart smoke test.

## References

- [Execution Plan — Task 3.5](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [Issue #36](https://github.com/FelOps-platform/felops-ai/issues/36)
- [PR #163](https://github.com/FelOps-platform/felops-ai/pull/163)
- [AI System Design & Architecture §2.2, §2.3, §4.3 & §5](../../new_version/ai_system_design_and_architecture.md)
- [AI Service Integration Contract §2, §3.1, §5.1, §5.2, §8 & §9](../../new_version/ai-service-contract.md)
- [ADR-0001 Ports-and-adapters layering](../../adr/ADR-0001-ports-and-adapters-layering.md)
- [ADR-0002 Workspace isolation](../../adr/ADR-0002-workspace-isolation.md)
- [ADR-0008 Shared Postgres pool, migrations, and checkpointer](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md)
- [ADR-0009 Two-node approval gate and interrupt](../../adr/ADR-0009-two-node-approval-gate-interrupt.md)
- [Task 3.1 brief](../3.1-postgres-checkpointer/brief.md) and [Task 3.2 brief](../3.2-approval-gate/brief.md)

## Open decisions

None.
