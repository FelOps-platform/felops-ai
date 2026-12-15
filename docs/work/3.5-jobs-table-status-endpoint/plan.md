# Implementation plan: Jobs table, status endpoint & approval lookup (Task 3.5)

- **Status:** Done
- **Created:** 2026-12-15 · **Task:** 3.5 · **Brief:** [brief.md](brief.md) · **Issue:** [#36](https://github.com/FelOps-platform/felops-ai/issues/36) · **PR:** [#163](https://github.com/FelOps-platform/felops-ai/pull/163)

## 1. Goal & key decisions

Persist workspace-scoped jobs, provide approval-ID lookup and an authenticated status endpoint, and preserve the conversation lock and event ordering around approval pauses. PR `#163` has been reviewed and fixed in the workspace, and Wave 4 live verification has passed.

- **Owning docs:** [Execution Plan Task 3.5](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [Design §2.2, §2.3, §4.3 & §5](../../new_version/ai_system_design_and_architecture.md), [Contract §2, §3.1, §5.1, §5.2, §8 & §9](../../new_version/ai-service-contract.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0002](../../adr/ADR-0002-workspace-isolation.md), [ADR-0008](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md), [ADR-0009](../../adr/ADR-0009-two-node-approval-gate-interrupt.md).
- **Code blueprints:** `src/felops/domain/job.py`, `src/felops/ports/jobs.py`, `src/felops/adapters/postgres/jobs.py`, `src/felops/adapters/postgres/sql/0002_jobs.sql`, `src/felops/services/jobs.py`, `src/felops/services/message_service.py`, `src/felops/api/routes/jobs.py`.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Workspace-scoped repository | Define `JobRepository` in `ports/jobs.py` with `create`, `get`, `find_by_approval_id`, and `transition`; implement Postgres and in-memory adapters | Keeps persistence swappable and prevents job operations from crossing the service's workspace boundary. |
| Approval lookup semantics | `find_by_approval_id()` finds a matching job in any status; callers check that `job.status is WAITING_APPROVAL` before acting | Separates correlation from lifecycle validation and avoids presenting stale approval IDs as active pauses. |
| Status machine | Use `queued`, `running`, `waiting_approval`, `done`, and `failed`, with explicit allowed source states; `queued` is never a transition target | Prevents invalid lifecycle changes and makes terminal timestamps and failure details predictable. |
| Approval ID validation | Require a non-blank approval ID if and only if the target status is `waiting_approval`; allow an error only for `failed` | Keeps pause metadata and failure information aligned with the transition being made. |
| Conversation uniqueness | Enforce workspace/conversation partial unique indexes and use a transaction-scoped advisory lock when creating interactive and resume jobs | Serializes concurrent creation and preserves the interactive lock while permitting a resume beside its paused source job. |
| Paused interactive lock | An active (`queued` or `running`) interactive or resume job, or any `waiting_approval` job regardless of type, blocks a new interactive job; a resume may coexist with a waiting-approval job if no queued or running job is active | Maintains one open interactive turn while allowing Task `3.4` to resume an approval checkpoint. |
| In-memory parity | Mirror Postgres validation, locking, approval uniqueness, metadata hydration, and finished timestamps in `InMemoryJobRepository` | Keeps unconfigured and test environments behaviorally aligned with the durable adapter. |
| Approval event ordering | Buffer pre-interrupt approval trace events and the holding final message in the shared graph runner; transition the job to `waiting_approval` before publishing them | Makes the persisted status authoritative before an SSE or webhook consumer observes the approval request. |
| Shared streaming runner | Use `run_graph_job()` for both initial execution and the Task `3.4` resume path | Centralizes interrupt detection, event delivery, cancellation handling, and completion behavior. |
| Status response | Return only `JobStatusResponse` with the Contract §8 `status` field after bearer authentication and clean path-ID validation | Preserves the shared HTTP contract and hides all other job state from this endpoint. |

## 2. Contracts & pre-deploy prerequisites

### Repository and HTTP contracts

The repository is internal to the AI Service. The status response and message submission behavior follow the existing Backend contract; no shared contract document edits are required.

| Interface | Input & output | Behavior & error handling |
| --- | --- | --- |
| `JobRepository.create()` | Workspace context, `job_type`, conversation and agent IDs, request, optional idempotency key; returns `(Job, created)` | Persists a new job or returns the existing workspace-scoped idempotent job; rejects conflicting active conversation jobs with `ActiveJobExists`. The key is optional for non-interactive and resume jobs. |
| `JobRepository.get()` | Workspace context and job ID; returns `Job` or `None` | Never returns a job from another workspace. |
| `JobRepository.find_by_approval_id()` | Workspace context and approval ID; returns `Job` or `None` | Matches any lifecycle status; a caller that resumes must verify `WAITING_APPROVAL`. |
| `JobRepository.transition()` | Workspace context, job ID, target status, optional error and approval ID; returns whether a job was updated | Validates the transition, preserves workspace isolation, and raises `DuplicateApprovalId` or `ActiveJobExists` on the corresponding uniqueness conflict. |
| `GET /workspaces/{workspace_id}/jobs/{job_id}` | Backend bearer token and path job ID; `200 {"status": "..."}` | Requires Backend auth; malformed, missing, and cross-workspace jobs return `404 job_not_found`; auth failures return `401` or `500` per the existing auth dependency. |
| `POST .../messages` idempotency and busy response | Required, non-blank `Idempotency-Key` header | A missing or blank header returns `400`; duplicate keys return `202` with the stored `job_id`; active conversation conflict returns `409` with `job_id`, with a detail-only fallback when no persisted job ID is available. The HTTP header is required even though the repository key is optional for non-interactive and resume jobs. |

### Dependencies & pre-deploy

- **Schema:** Apply additive migration `0002_jobs.sql` before relying on Postgres job persistence.
- **Packages:** No package changes are required.
- **Backend contract:** No edits to `docs/new_version/ai-service-contract.md` or the Backend's copy are required.
- **Verification:** Offline checks are complete. In Wave 4, `0002_jobs.sql` applied cleanly after fixing `prepare_threshold=None` in `pool.py` and `prepare=False` in `migrations.py`; DeepSeek and Mock Backend checks passed; `tests/integration/test_jobs_live.py` passed 4/4; and the live uvicorn server passed the `SIGTERM` restart smoke test.

## 3. Technical design & invariants

### Domain lifecycle and repository port

- **Job model and statuses (`src/felops/domain/job.py`):** `JobStatus` is `queued`, `running`, `waiting_approval`, `done`, or `failed`; `JobType` is `interactive`, `resume`, or `ingest`. The allowed transitions are `queued → running`, `running → waiting_approval | done | failed`, and `waiting_approval → done | failed`; `queued → failed` is also allowed for cancellation or setup failure. No transition targets `queued`.
- **Transition validation:** `validate_transition(to, approval_id, error=None)` requires a non-blank string approval ID exactly when `to` is `WAITING_APPROVAL` and rejects a non-`None` error unless `to` is `FAILED`. `finished_at` is set on `done` and `failed` and retained for non-terminal transitions.
- **Domain conflicts:** `ActiveJobExists(job_id)` reports an open conversation job; `DuplicateApprovalId(approval_id)` reports an approval binding conflict.
- **Request metadata:** `hydrate_job_metadata(request)` safely extracts `locale`, `sender`, and `agent_config` from persisted request JSONB for later execution.
- **Repository port (`src/felops/ports/jobs.py`):** `JobRepository` defines workspace-scoped `create(ctx, *, job_type, conversation_id, agent_id, request, idempotency_key=None) -> tuple[Job, bool]`, `get(ctx, job_id) -> Job | None`, `find_by_approval_id(ctx, approval_id) -> Job | None`, and `transition(ctx, job_id, to, *, error=None, approval_id=None) -> bool`. The port imports only domain types and has no vendor I/O.

### Postgres schema, concurrency, and in-memory parity

- **Jobs table (`src/felops/adapters/postgres/sql/0002_jobs.sql`):** Store `job_id`, `workspace_id`, `conversation_id`, `agent_id`, `job_type`, `status`, nullable `idempotency_key`, nullable `approval_id`, request JSONB, error, `created_at`, `updated_at`, and nullable `finished_at`. Check constraints restrict job types and statuses and reject blank non-null idempotency or approval keys.
- **Partial unique indexes:**
  1. `(workspace_id, idempotency_key)` where the key is not null, for workspace-scoped HTTP idempotency.
  2. `(workspace_id, approval_id)` where the approval ID is not null, for lookup and unique approval binding.
  3. `(workspace_id, conversation_id)` for queued or running interactive/resume jobs.
  4. `(workspace_id, conversation_id)` for a waiting-approval job.
  5. `(workspace_id, conversation_id)` for an interactive job in queued, running, or waiting-approval status.
- **Create serialization (`src/felops/adapters/postgres/jobs.py`):** Interactive and resume creation take a transaction-scoped advisory lock derived from workspace and conversation. Interactive creation is rejected while an active (`queued` or `running`) interactive or resume job exists, or while any waiting-approval job exists regardless of type. Resume creation is allowed alongside a waiting-approval source job but is rejected when another queued or running job is active. Unique violations are translated to the corresponding domain conflict.
- **Terminal update:** A transition to `done` or `failed` sets `finished_at` to the current time; other transitions retain its existing value. A duplicate approval binding maps to `DuplicateApprovalId`, and an active conversation uniqueness conflict maps to `ActiveJobExists`.
- **In-memory adapter (`src/felops/services/jobs.py`):** Preserve parity for transition and blank-key validation, deep-copy isolation, request metadata hydration, interactive waiting lock and resume allowance, duplicate approval detection, and terminal timestamps.

### API wiring and request behavior

- **Status route (`src/felops/api/routes/jobs.py`):** `GET /workspaces/{workspace_id}/jobs/{job_id}` uses Backend bearer authentication, validates the path ID with `clean_path_id`, and calls `jobs.get(ctx, job_id)`. It returns exactly `JobStatusResponse(status=...)`; an invalid ID, absent job, or cross-workspace ID returns `404 job_not_found`.
- **Message submission (`src/felops/api/routes/messages.py`):** Map `DuplicateIdempotencyKey` to `202` containing the stored `job_id`; map `ConversationBusy` with an existing job to Contract §3.1 `409 {"job_id": ...}`; when the conflict comes only from a checkpoint and no job record is available, return a safe detail-only `409`.
- **Container selection (`src/felops/app/container.py`):** Use an injected jobs repository when provided; otherwise select `PostgresJobRepository` when Postgres is configured and `InMemoryJobRepository` when it is not.

### Approval pause, event ordering, and cancellation

- **Unified runner (`src/felops/services/message_service.py`):** `run_graph_job()` is the streaming runner used by `MessageService._run_graph()` and intended for Task `3.4`'s resume path. It handles graph stream events, approval interrupts, transitions, event delivery, and cancellation consistently.
- **Persist before publish:** Buffer pre-interrupt `approval.required` trace events and hold the corresponding `message.final`. On `__interrupt__`, persist `WAITING_APPROVAL` and the `approval_id` first, then flush the buffered approval event and holding reply to `EventBus`. The orchestrator remains pure in accordance with ADR-0009.
- **Paused lifecycle:** A waiting job remains protected from cancellation by `MessageService.shutdown()` and from conversion to a failed job by `asyncio.CancelledError`. Suppress `job.completed` for a pause. Genuine cancellation of a non-paused job transitions it to `FAILED(cancelled)`; cancellation transitions are shielded so task cancellation does not interrupt persistence.
- **Defense in depth:** Keep `_pending_checkpoint_approval()` to detect a checkpointed approval pause when the in-memory active-job map is empty, such as after a service restart.

## 4. Delivery roadmap

### Slice 1 — Domain, repository, and persistence (`seif/feat/3.5-jobs-table-status-endpoint`)

- [x] **Done (#163)** · **Depends on:** Tasks 1.7 and 3.1 · **Satisfies:** `AC-1`, `AC-2`, `AC-3 (repository rules)`, `AC-5`, `AC-6 (lookup)`
- **Scope:** Add the job domain model, transition validation and exceptions; define the `JobRepository` port; add the Postgres `jobs` migration and adapter; implement an in-memory repository with behavioral parity.
- **Areas:** `src/felops/domain/job.py`, `src/felops/ports/jobs.py`, `src/felops/adapters/postgres/jobs.py`, `src/felops/adapters/postgres/sql/0002_jobs.sql`, `src/felops/services/jobs.py`.
- **Verification:** Repository and domain unit/contract coverage; `uv run ruff check .`, `uv run lint-imports`, and offline pytest.

### Slice 2 — API and streaming service integration (`seif/feat/3.5-jobs-table-status-endpoint`)

- [x] **Done (#163)** · **Depends on:** Slice 1 · **Satisfies:** `AC-2`, `AC-3`, `AC-4`, `AC-6`, `AC-7`
- **Scope:** Wire repository selection into the container; add the authenticated status route; map message idempotency and conversation conflicts to contract responses; consolidate graph execution and persist approval pause state before event publication; preserve paused jobs through shutdown and cancellation.
- **Areas:** `src/felops/api/routes/jobs.py`, `src/felops/api/routes/messages.py`, `src/felops/api/deps.py`, `src/felops/api/main.py`, `src/felops/app/container.py`, `src/felops/services/message_service.py`.
- **Verification:** Offline route and service tests, `uv run ruff check .`, `uv run lint-imports` (7/7 contracts), and `uv run pytest -m "not live"`.

### Slice 3 — Live Postgres, LLM, Backend, and restart verification (Wave 4)

- [x] **Done (#163)** · **Depends on:** Slice 2 · **Satisfies:** `AC-9`; live confirmation of `AC-1`–`AC-7`
- **Scope:** Run the Postgres-backed flow with DeepSeek and Mock Backend, verify approval pause state is durable before `approval.required`, check the status endpoint across a uvicorn restart, and exercise the waiting-approval lock and resume behavior against the live stack.
- **Verification:** Live Postgres applied `0002_jobs.sql` cleanly after the `prepare_threshold=None` / `prepare=False` fixes; DeepSeek and Mock Backend checks passed; `tests/integration/test_jobs_live.py` passed 4/4; the live uvicorn server passed the `SIGTERM` restart smoke test.

## 5. Downstream hand-off, risks, deploy order & rollback

### Downstream hand-off

- **Task 3.4 — Approval decision and resume:** Find the job with `find_by_approval_id()`, verify `job.status is JobStatus.WAITING_APPROVAL`, create a `JobType.RESUME` job, and reuse `run_graph_job(graph_input=Command(resume=...), event_bus=...)`. Finalize or update the original paused job through a valid transition after the decision completes.
- **Task 3.10 — Webhooks:** Do not emit `job.completed` for an approval pause; send completion only after the job reaches a terminal outcome.
- **Task 5.8 — Startup recovery:** Recover orphaned `queued` and `running` jobs on startup.
- **Task 7.10 — Idempotency-Key persistence:** Interactive HTTP idempotency is already persisted in Postgres jobs through the workspace-scoped idempotency index.

### Risks & mitigations

- **Concurrent requests create duplicate active jobs:** The advisory transaction lock and partial unique indexes serialize and constrain creation; the in-memory repository follows the same rules.
- **Approval event races durable status:** The runner buffers approval events and the holding reply until after the waiting status and approval ID are persisted.
- **Cancellation loses a durable pause:** Waiting jobs are preserved across `CancelledError` and shutdown, while state changes for genuine cancellation are shielded.
- **Workspace data leaks through lookup or conflict handling:** Every repository method scopes queries and updates by `workspace_id`; invalid and cross-workspace HTTP IDs share the not-found response.
- **In-memory and Postgres behavior diverge:** Keep contract tests against both adapters for validation, isolation, uniqueness, metadata hydration, and lifecycle timestamps.

### Deploy order & rollback

- **Deploy order:** Apply the additive `0002_jobs.sql` migration, then deploy the service code. No Backend contract deployment or package change is required.
- **Rollback:** Revert the service change while retaining the additive jobs table and indexes; do not delete job data or schema as part of rollback.
