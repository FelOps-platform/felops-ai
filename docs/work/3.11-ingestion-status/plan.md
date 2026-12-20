# Implementation plan: Ingestion status machine, retry, delete, agent purge & dedupe (Task 3.11)

- **Status:** Done (offline, live, fresh-eye review, and Task 3.10 webhook sink receipt complete via #167/#168 and Phase 3 finalization)
- **Created:** 2026-12-16 · **Task:** 3.11 · **Brief:** [brief.md](brief.md) · **Issue:** [#42](https://github.com/FelOps-platform/felops-ai/issues/42)

## 1. Goal & key decisions

Replace the in-memory source store with a workspace-scoped Postgres repository, add retry/delete/agent-purge, record one `ingest` job per attempt, skip re-embedding when a source's content hash is unchanged, and emit `ingestion.status` through the Task 3.10 webhook-sender interface.

- **Owning docs:** [Execution Plan Task 3.11](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [Design §2.2, §2.3 & §8.5](../../new_version/ai_system_design_and_architecture.md), [Contract §6.1–6.3 & §9](../../new_version/ai-service-contract.md), [ADR-0002](../../adr/ADR-0002-workspace-isolation.md), [ADR-0007](../../adr/ADR-0007-lightweight-pdf-vision-and-image-store.md), [ADR-0008](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md).
- **Code blueprints:** `src/felops/ports/jobs.py` with `adapters/postgres/jobs.py` and `services/jobs.py` for repository parity; `src/felops/services/knowledge_sources.py` for the current lifecycle; `src/felops/api/knowledge_sources.py` for the routes.
- **External assumptions:** Task 3.10 is not on this branch, so this plan pins the call shape to an async sender accepting an `EventEnvelope` and verifies with a recording fake; if Task 3.10's final name or signature differs, only the container wiring changes. The Backend must be updated in the same coordinated contract change to send `ref` on retry.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Storage authority | Add `knowledge_sources` in Postgres behind a `KnowledgeSourceRepository` port; keep an in-memory adapter for tests and Postgres-free runs | Source status must survive a restart, and the port keeps persistence swappable and workspace-scoped. |
| Dual record | `knowledge_sources` is the user-facing status; `jobs` holds one `ingest` row per accepted attempt, and the source stores its latest `job_id` | Gives the Backend a small status contract while preserving operational history and a recovery seam for Task 5.8. |
| Re-submit semantics | A `POST` for an existing `(workspace_id, source_id)` owned by the same agent is idempotent: `processing` returns the current state, while `ready`/`failed` starts a fresh attempt; a different agent gets `409 source_agent_mismatch` and a changed `type` or `name` gets `409 source_metadata_mismatch` | Makes content dedupe reachable, keeps the contract rule that a source belongs to exactly one agent, and prevents stale Qdrant payload metadata. |
| Dedupe | Compare the stored content hash and indexing fingerprint only for the same source and agent; skip embed/upsert when both match and the prior status was `ready`; no unique `content_hash` index | Avoids duplicate vectors and wasted embeddings without collapsing identical content owned by different sources or reusing vectors after a chunker/model change. |
| Retry `ref` | Make `ref` required on retry (`{ref}`, not `{ref?}`) and reject blank input with `422` | `ref` is never stored, so a retry without it cannot re-fetch a file or reconstruct text; the current optional form is unusable for the main `fetch_failed` case. |
| Delete/purge fencing | Serialize mutations per source with an `asyncio.Lock`, cancel and await the in-flight task, and guard every attempt update by `job_id` | Prevents a late ingestion from recreating a deleted source or overwriting a newer attempt. |
| Agent purge | Enumerate the agent's source rows, then cancel, clean vectors and images, and delete each row under its per-source lock | Keeps the operation workspace- and agent-scoped and idempotent without a new agent-wide vector API. |
| Webhook emission | Emit only `ingestion.status` through the Task 3.10 sender; a sender failure is logged and never rolls back the durable source status | Webhook transport and retry/backoff belong to Task 3.10; ingestion status is authoritative in Postgres. |
| `seq` for ingestion | Send `seq: 0` and an empty `conversation_id` for now; recommend making `seq` optional/nullable for non-conversation events in Contract §9 | Ingestion has no conversation, so a monotonic sequence is meaningless; `0` keeps the current envelope valid during the transition. |
| Ingest job identity | Create `JobType.INGEST` jobs with `conversation_id` set to the empty string and no conversation lock participation | The jobs port requires a value; empty is an explicit "no conversation" sentinel and the partial indexes only constrain interactive/resume jobs. |
| Job payload redaction | Persist only `source_id`, source type and name in the job request; never persist `ref` | A file `ref` is a short-lived presigned URL and must not be retained in Postgres. |
| Error contract | Reuse `source_not_found` and add `source_not_failed`, `source_agent_mismatch`, `source_metadata_mismatch` and `vector_store_unavailable` details | Keeps route errors small and machine-readable without changing the existing status response shape. |

## 2. Contracts & pre-deploy prerequisites

### Endpoints

- **Auth & scope:** Every route uses the existing Backend bearer dependency and the `/workspaces/{workspace_id}/` path; repository queries always include `workspace_id`. Path IDs are cleaned with `clean_path_id`.

| Method & Path | Contract § | Success | Errors |
| --- | --- | --- | --- |
| `POST /workspaces/{workspace_id}/knowledge-sources` | §6.1 | `202` with `source_id` and `status` | `401`, `409 source_agent_mismatch` or `source_metadata_mismatch`, `422`, `503 ingestion_not_configured` |
| `GET /workspaces/{workspace_id}/knowledge-sources/{source_id}` | §6.2 | `200` with `status`, `chunks`, `error` | `401`, `404 source_not_found`, `503` |
| `POST /workspaces/{workspace_id}/knowledge-sources/{source_id}/retry` | §6.2 | `202` with `source_id` and `processing` | `401`, `404 source_not_found`, `409 source_not_failed`, `422`, `503` |
| `DELETE /workspaces/{workspace_id}/knowledge-sources/{source_id}` | §6.3 | `204` | `401`, `502 vector_store_unavailable`, `503` |
| `DELETE /workspaces/{workspace_id}/agents/{agent_id}/knowledge-sources` | §6.3 | `204` | `401`, `502 vector_store_unavailable`, `503` |

### New payload & error contracts

| Endpoint / Event | Input fields & bounds | Response / Error details |
| --- | --- | --- |
| Retry body | Required non-blank `ref`, maximum `MAX_INGESTION_BYTES`; no other fields | `422` for a missing or blank `ref`; `409 source_not_failed` when the source is `processing` or `ready`. |
| Re-submit body | Existing `AddSourceRequest` shape; same `source_id`, agent, type and name is accepted | `409 source_agent_mismatch` when the source ID is already owned by another agent; `409 source_metadata_mismatch` when `type` or `name` differs from the stored source. |
| `ingestion.status` | `data` carries integer `source_id`, integer `agent_id`, `status`, `chunks`, and an error code or `null` | Envelope uses `seq: 0`, an empty `conversation_id`, the ingest `job_id`, and the default sub-agent; no `job.completed` is sent for ingest jobs. |
| Delete cleanup failure | Vector-store deletion is required; image deletion is best-effort | A vector-store failure returns `502 vector_store_unavailable` and keeps the source row so the delete can be retried; image failures are logged. |

### Proposed shared-contract changes (not applied here)

- **Retry `ref`:** Contract §6.2 still shows `{ "ref": "string | omitted" }`; Design §7.1 now records a required non-blank `{ref}`. Update the Contract and Backend copy together. The AI Service never stores `ref`, so a retry without it cannot re-fetch a presigned file.
- **`seq` for non-conversation events:** Contract §9 defines `seq` as monotonic per conversation and the envelope as always carrying `conversation_id`. Recommend making `seq` optional/nullable (omitted when there is no conversation) and `conversation_id` optional for events without a conversation, starting with `ingestion.status`. Until the Backend accepts that, send `seq: 0` and an empty conversation ID. The Backend copy must change with the contract.
- **Integer envelope IDs:** Contract §9 shows integer `workspace_id` and `agent_id`, while the internal `EventEnvelope` uses normalized strings. Task 3.11 does not change the envelope; Task 3.10 owns wire serialization. Task 3.11 only guarantees integer `source_id` and `agent_id` inside `data`.
- **Knowledge-source errors and validation:** Document `404 source_not_found`, `409 source_not_failed`, `409 source_agent_mismatch`, `409 source_metadata_mismatch`, and `502 vector_store_unavailable`. Require a positive numeric `agent_id` on add-source requests and reject unknown fields. Validation responses use `{"detail":[{"loc":[...],"msg":"..."}]}` and omit submitted values, especially `ref`; coordinate these details in the Backend copy.
- **Do not edit** `docs/new_version/ai-service-contract.md` in this task unless explicitly authorized; record the proposal and the Backend-copy requirement in the PR.

### Dependencies & pre-deploy

- **New packages:** None.
- **Schema:** Add additive migration `src/felops/adapters/postgres/sql/0004_knowledge_sources.sql`; startup migrations apply it before the service serves traffic.
- **Settings / Compose:** None. Keep the existing `ingestion.image_store` root and `max_concurrency` default.
- **Task 3.10:** Deploy the webhook sender before or with this task. If the sender is absent, the service still persists status and logs that the event was skipped; the sink-receipt check remains Task 3.10 verification.
- **Backend coordination:** The retry request must carry `ref` before this service rejects a missing one. The `seq` clarification needs the Backend to ignore or accept `seq: 0` for ingestion.

## 3. Technical design & invariants

### Domain, repository and Postgres schema

- **`KnowledgeSource`:** Extend the existing frozen model with `content_hash`, `index_fingerprint`, latest `job_id`, and `updated_at`. Keep `source_id`, `workspace_id`, `agent_id`, `type`, `name`, `status`, `chunks`, and `error`. Add model invariants: `ready` requires at least one chunk, a content hash and an index fingerprint; `failed` requires an error; `processing` has no error. The user-facing response still returns only `status`, `chunks` and `error`.
- **Port:** Add `KnowledgeSourceRepository` in `src/felops/ports/knowledge_sources.py` with workspace-scoped methods: `add`, `get`, `begin_attempt`, `finish_attempt`, `list_for_agent`, and `delete`.
  - `add` returns `(source, created)` and never overwrites an existing row.
  - `begin_attempt` sets `processing`, clears `chunks` and `error`, stores the new `job_id`, and keeps the prior `content_hash` and `index_fingerprint` for dedupe.
  - `finish_attempt` updates only when the stored `job_id` matches the attempt's job, which fences late or cancelled tasks.
  - `list_for_agent` returns rows for one workspace and agent only.
- **Postgres table:** `knowledge_sources` is keyed by `(workspace_id, source_id)` and stores `agent_id`, `source_type`, `name`, `status`, `chunks`, `error`, `content_hash`, `index_fingerprint`, `job_id`, `created_at`, and `updated_at`. Add a non-unique `(workspace_id, agent_id)` index for purge. Add check constraints for the status vocabulary, non-negative chunks, non-blank names, and the `ready`/`failed` invariants where practical. No unique index on `content_hash`.
- **In-memory adapter:** Keep an `InMemoryKnowledgeSourceRepository` in `services/knowledge_sources.py` or a sibling module. Mirror conflict handling, `job_id` fencing, validation, deep-copy isolation, workspace scoping, and agent listing. Replace `InMemorySourceStore` and its `update` method; keep the async method names only where they still make sense.

### Status machine, retry and fencing

- **States:** `processing → ready | failed`; `failed → processing` on retry or re-submit; `ready → processing` on re-submit. No other transitions.
- **Per-source serialization:** `KnowledgeSourceService` keeps a ref-counted `asyncio.Lock` per `(workspace_id, source_id)` for submit, retry, delete and purge, plus a task registry keyed the same way. It evicts a lock entry when its last waiter exits; `close()` cancels tasks and clears both registries. Agent purge acquires each source lock in a stable order.
- **Attempt lifecycle:** Under the lock, resolve the source, create the `ingest` job, call `begin_attempt`, emit `processing`, and spawn the background task. The task transitions the job to `running`, calls the pipeline, writes the terminal source status with `finish_attempt`, transitions the job to `done` or `failed`, and emits the terminal webhook. `begin_attempt` and `finish_attempt` are no-ops when the row or `job_id` no longer matches.
- **Submit:** A new source is inserted as `processing`; an existing `processing` source is returned unchanged and starts no second task; an existing `ready` or `failed` source starts a new attempt with the new `ref`. A different `agent_id` for the same source ID raises `SourceAgentMismatch`; a different `type` or `name` raises `SourceMetadataMismatch` so the stored Qdrant payload cannot silently go stale.
- **Retry:** Require a `failed` source and a non-blank `ref`. Cancel any registered task (normally none), delete prior extracted images, delete prior vectors, then run a fresh attempt. A `processing` or `ready` source raises `SourceNotFailed`; a vector-store cleanup failure leaves the source `failed` and returns `502 vector_store_unavailable` so the retry can be repeated.
- **Delete:** Cancel and await the task, transition the attempt job to `failed` with a `cancelled` error when it is still open, delete the source's vectors, delete its images best-effort, then delete the row. A missing row is a `204` no-op. A vector-store failure leaves the row and returns `502`. If vector cleanup fails while deleting a `processing` source, transition its source row to `failed` with `chunks=0` and `error="vector_store_unavailable"` (the job is already marked `cancelled`/failed), then return `502` so the delete can be retried.
- **Agent purge:** List the agent's sources, then repeat the single-source cleanup for each. An empty list is a `204` no-op. A vector-store failure is reported after attempting the remaining sources so a retry can finish the purge.
- **Cancellation and attempt fencing:** `_run` re-raises `CancelledError` and starts pipeline work only if `jobs.transition(RUNNING)` succeeds. If an attempt cannot be attached to a source row, its queued job is failed rather than left orphaned. `_finish_attempt` runs without the per-source lock; repository `finish_attempt` fences the terminal write by row and `job_id`, then `_finish_attempt` reloads the row and checks the `job_id` before emitting the terminal webhook. Failure cleanup also checks the current row and attempt first; delete/retry owns cancellation and fencing.
- **Dedupe seam:** `compute_index_fingerprint` covers the normalized content hash, ingestion index version, resolved chunker identity (including `chunk_size` and `chunk_overlap` when available), and embedding `model_id`. The service passes the stored fingerprint only when the prior status was `ready`; a `failed` source always re-runs. When the fingerprint matches, dedupe preserves the stored `chunks` count and avoids embedding, vector deletion, and upsert. For binary parser inputs, a bounded raw-bytes cache keyed by workspace, source, and fingerprint also checks the fetched bytes' SHA-256; matching bytes reuse the parsed result and skip parser/Vision work and `ImageStore` rewrites. A changed content hash or indexing fingerprint replaces the vectors.
- **Failure cleanup:** A `ready` source re-submitted into a failed attempt (and any `UPSERT_FAILED` attempt, including first attempts and retries) runs a 2-attempt vector cleanup retry (`_delete_vectors_with_retry`) plus best-effort image cleanup before persisting `failed`. When cleanup succeeds it writes `chunks=0` and the failure error; if Qdrant stays unreachable across retries it preserves non-zero `chunks` with `error="vector_store_unavailable"` so vectors are never silently hidden behind `chunks=0` and `retry()`/`submit()`/`delete()` clean them once Qdrant recovers. `submit()` on a previously `failed` source removes its prior images best-effort and requires vector cleanup before starting the replacement attempt, like `retry()`.
- **Batched upsert rollback:** If a later vector upsert batch fails after earlier batches succeeded, the pipeline retries `vector_store.delete` up to 2 attempts to clear partial vectors before returning `UPSERT_FAILED` (and the service verifies cleanup before persisting `failed`).
- **Image cleanup:** `ImageStore.delete_source` runs on retry, single delete and agent purge, satisfying the ADR-0007 follow-up. It is best-effort and safe when no images exist. A content change on re-submit replaces vectors but may leave stale extracted images; this is recorded as a follow-up because parsers persist images during parse. Retry and delete still clean them.

### Ingest jobs and Task 5.8 seam

- **Job creation:** Create `JobType.INGEST` with `conversation_id=""`, the source's agent, and a request containing only source metadata. Never store `ref`.
- **Transitions:** `queued → running → done | failed`. The source stores the latest job ID. Ingest jobs do not take the interactive/resume advisory lock and are excluded from conversation uniqueness by the existing partial indexes.
- **Cancellation:** Deleting or purging an in-flight source transitions its open job to `failed` with `cancelled`; a job already `done` or `failed` is left alone.
- **Webhooks:** Do not emit `job.completed` for ingest jobs. `ingestion.status` is the notification; Task 3.10 should filter ingest jobs out of `job.completed`.
- **Recovery:** A `processing` source with a `queued` or `running` ingest job is the Task 5.8 recovery input. `close()` cancels in-flight tasks and may leave those rows open for Task 5.8; it does not mark them failed. Task 3.11 does not implement startup recovery.

### API and container wiring

- **Routes (`src/felops/api/knowledge_sources.py`):** Add-source requests require a positive numeric `agent_id`; `AddSourceRequest` rejects unknown fields, and add/retry validate a non-blank `ref` at the API boundary. Retry validates the path `source_id` as numeric before calling the service. Map `SourceNotFound` to `404`, `SourceNotFailed`, `SourceAgentMismatch` and `SourceMetadataMismatch` to `409`, sanitized validation errors to `422` without echoing request values, and vector-store failures to `502`. Keep the existing `AddSourceResponse` and `SourceStatusResponse` shapes.
- **Service dependency:** `get_knowledge_sources` continues to return the service or `503 ingestion_not_configured`. `api/main.py` mounts the agent-purge router.
- **Container (`src/felops/app/container.py`):** Resolve `JobRepository` before constructing `KnowledgeSourceService`. Select `PostgresKnowledgeSourceRepository` when Postgres is configured and the in-memory adapter otherwise. Pass the resolved vector store, image store, job repository and webhook sender. Hoist the resolved image store out of the ingestion-only branch so delete/purge can use it. Keep the service `None` when ingestion is not configured.
- **Lifespan:** Keep the existing close order; `KnowledgeSourceService.close()` cancels in-flight ingestion before Postgres closes.

### Webhook emission

- **Sender seam:** Consume the Task 3.10 async sender interface (`send(event: EventEnvelope)`); inject a recording fake in tests. If Task 3.10 has not landed, use the minimal protocol in `ports/` with the same shape and adapt in the container when it does. Task 3.11 awaits only the sender's enqueue call; HTTP delivery, retry and backoff stay inside Task 3.10 so ingestion is not blocked on the network.
- **Event construction:** Build an `EventEnvelope` with `EventType.INGESTION_STATUS`, `seq=0`, empty `conversation_id`, the ingest `job_id`, and `data` containing integer `source_id`, integer `agent_id`, `status`, `chunks`, and `error`. Convert the internal string IDs to integers; if an ID is not numeric, log and skip the event rather than emit a contract-violating payload.
- **Failure policy:** Catch sender exceptions, log without the `ref`, and leave the source and job status unchanged. Emit `processing` before the pipeline and `ready`/`failed` after the terminal write.
- **Ordering:** Persist the source status first, then send the webhook. A consumer that reacts to `ready` can read the durable row immediately.

## 4. Delivery roadmap

### Slice 1 — Domain, repository and schema (`ahmedhasan/task-3.11/ingestion-status-machine`)

- [x] **Done** · **Depends on:** None · **Satisfies:** `AC-1`, `AC-7 (partial)`
- **Scope:** Extend `KnowledgeSource`; add the repository port, Postgres adapter and `0004_knowledge_sources.sql`; replace the in-memory store with a parity adapter; add repository contract tests.
- **Areas:** `src/felops/domain/knowledge_source.py`, `src/felops/ports/knowledge_sources.py`, `src/felops/adapters/postgres/knowledge_sources.py`, `src/felops/adapters/postgres/sql/0004_knowledge_sources.sql`, `src/felops/services/knowledge_sources.py`.
- **Verification:** Domain validation tests; shared repository contract run against the in-memory adapter; live Postgres round-trip, workspace isolation, `job_id` fencing and agent listing; `uv run ruff check .` and `uv run lint-imports`.

### Slice 2 — Service lifecycle, dedupe and cleanup (`ahmedhasan/task-3.11/ingestion-status-machine`)

- [x] **Done** · **Depends on:** Slice 1 · **Satisfies:** `AC-1`, `AC-3`, `AC-4`, `AC-5`, `AC-6`, `AC-7`, `AC-8`
- **Scope:** Rework `KnowledgeSourceService` for submit/retry/delete/purge, per-source locks and task registry, ingest job transitions, `ImageStore`/`VectorStore` cleanup, and the `reuse_if_fingerprint` pipeline seam. Add unit and concurrency tests, including delete during ingestion and late-update fencing.
- **Areas:** `src/felops/services/knowledge_sources.py`, `src/felops/services/ingestion/pipeline.py`, `src/felops/ports/ingestion.py`, `src/felops/ports/vector.py`, `tests/unit/services/`, `tests/fakes/`.
- **Verification:** Offline service tests with fake pipeline/vector/image/job repositories; pipeline tests proving same-fingerprint skip and changed-content replacement; cleanup and idempotency tests; `uv run pytest -m "not live"`.

### Slice 3 — API, webhooks and container (`ahmedhasan/task-3.11/ingestion-status-machine`)

- [x] **Done (Task 3.10 live sink receipt deferred to Task 3.10)** · **Depends on:** Slice 2 · **Satisfies:** `AC-2`, `AC-3`, `AC-4`, `AC-5`
- **Scope:** Add retry/delete/agent-purge routes and error mapping; wire the repository, job repository, vector/image stores and Task 3.10 sender in the container; emit `ingestion.status` with the recording-fake test.
- **Areas:** `src/felops/api/knowledge_sources.py`, `src/felops/api/main.py`, `src/felops/api/deps.py`, `src/felops/app/container.py`, `src/felops/ports/` (sender seam), `tests/unit/api/test_knowledge_sources_api.py`.
- **Verification:** Route tests for success and every error code; webhook fake captures `processing` and terminal events with `seq: 0` and integer data; sender failure does not change status; `uv run ruff check .`, `uv run lint-imports`.

### Slice 4 — Live verification and documentation (`ahmedhasan/task-3.11/ingestion-status-machine`)

- [x] **Done** · **Depends on:** Slice 3 · **Satisfies:** `AC-9`
- **Scope:** Run the Postgres-backed flow against the live stack, verify status survives a restart, retry a failed source, delete a source and purge an agent, confirm Qdrant/image cleanup, update `docs/project-context.md` and the task status, and record the contract proposals. Arrange a fresh reviewer.
- **Areas:** `tests/integration/test_knowledge_sources_live.py` (new or extended), `docs/project-context.md`, `docs/work/3.11-ingestion-status/`.
- **Verification:** Live Postgres migration applies cleanly; restart keeps `ready`/`failed` status; retry/delete/purge remove vectors and images; offline suite, ruff, lint-imports and the Compose config check pass. Mark sink receipt as Task 3.10 verification, not Task 3.11.


### Verification record (17 December 2026)

- **Offline:** `uv run ruff check .`, `uv run lint-imports` (7 contracts kept across 181 files),
  `uv run pytest -m "not live" -q` (`2556 passed, 34 skipped, 49 deselected`),
  `bash bin/check-agent-workflow.sh`, and
  `docker compose -f docker/docker-compose.yml --env-file /dev/null config --quiet` passed.
- **Live Postgres, Qdrant, TEI & DeepSeek Flash:** `tests/integration/test_knowledge_sources_live.py`
  passed (`3 passed` in `4.03s`) against isolated live Postgres 16 (migration `0004_knowledge_sources.sql`),
  live Qdrant (`localhost:6333`), live TEI BGE-M3 (`localhost:8081`), and real FastAPI lifespan restart.
  Additional isolated live E2E runs verified `0001..0003` -> `0004` upgrades from `origin/dev`,
  multi-format `fixtures/` ingestion + DeepSeek Flash RAG Q&A, chunker-config dedupe invalidation,
  failure vector cleanup, `502` delete recovery, and sanitized `422`/`400` validation.
- **Not run / owned elsewhere:** live Task 3.10 webhook sink receipt; the recording-fake sender test
  passes offline and in live ASGI runs. Fresh-eyes reviewer (Codex) flagged `B-01` (unverified cleanup on failed
  re-submit / partial upsert); `B-01` was fixed with 4 regression tests, re-verified live (`3 passed`), and signed off `PASS` on delta re-check.

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **Late ingestion recreates a deleted source:** Per-source lock, cancel-and-await, and `job_id`-guarded updates make late writes no-ops within one process. The per-source locks and task registry are process-local; the documented Compose topology runs one uvicorn worker, so horizontal scaling requires DB-backed attempt ownership or conditional vector writes. A cross-process add race may record one extra immediately failed ingest job row; it never duplicates the source.
  - **Concurrent submit/retry/delete races:** Serialize mutations per source and make delete/purge idempotent; agent purge takes locks in a stable order. The Backend is expected to stop submitting sources for an agent before deleting it; a source submitted after the purge snapshot is not part of that purge.
  - **Retry without `ref` breaks the Backend:** This is an intentional contract change; coordinate the Backend release and update Contract §6.2 and Design §7.1. Do not add a silent fallback that reuses a non-stored ref.
  - **`seq: 0` is rejected or misread:** The Backend must ignore `seq` for ingestion; propose the Contract §9 clarification. If it cannot accept `0`, use a constant positive value until the contract changes, but do not claim monotonic ordering.
  - **Task 3.10 interface drift:** Keep the sender seam narrow and adapt only the container wiring; tests use the recording fake.
  - **Webhook failure loses a notification:** The durable source row remains authoritative; the failure is logged and the Backend can reconcile with `GET`.
  - **Duplicate vectors on retry:** Delete the source's vectors before the attempt and rely on deterministic chunk IDs; the pipeline also deletes before upsert.
  - **Orphaned images on content-change re-submit:** Documented follow-up; retry, delete and purge call `ImageStore.delete_source`.
  - **In-memory and Postgres divergence:** Run the same repository contract against both adapters and cover the `job_id` fence and agent listing.
  - **Ingest jobs pollute conversation queries:** Empty `conversation_id` plus the existing partial indexes exclude ingest from interactive/resume locks; add a regression test.
  - **Migration failure blocks startup:** The migration is additive and applied by the existing runner; verify it on a clean Postgres before deploy.
- **Deploy order:**
  1. Coordinate and release the Backend retry-`ref` change and the `seq` handling.
  2. Apply additive `0004_knowledge_sources.sql` (or let startup apply it).
  3. Deploy Task 3.10's sender, then this service.
  4. Verify status persistence across a restart, retry, delete and agent purge on the live stack.
- **Rollback:** Revert the service code; keep the additive `knowledge_sources` table and `0004` migration in place. Rolling back the retry-`ref` contract requires a coordinated Backend rollback; do not delete source or job data as part of rollback.
