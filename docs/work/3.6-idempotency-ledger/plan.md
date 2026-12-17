# Implementation plan: Idempotency ledger in the executor (Task 3.6)

- **Status:** Done
- **Created:** 2026-12-17 · **Task:** 3.6 · **Brief:** [brief.md](brief.md) · **Issue:** [#37](https://github.com/FelOps-platform/felops-ai/issues/37) · **PR:** [#135](https://github.com/FelOps-platform/felops-ai/pull/135)

## 1. Goal & key decisions

Provide a durable, workspace-scoped idempotency ledger for the executor on the shared Postgres architecture so duplicate or replayed tool calls return their stored terminal execution and still emit complete tool events, without serving stale results to new turns or failing calls when the ledger is unavailable. PR `#135` has been rebased onto `dev`, reworked to follow ADR-0008 and the current executor contract, and verified across both offline CI checks and Wave 3 live end-to-end runs.

- **Owning docs:** [Execution Plan Tasks 3.6 and 7.4](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [Design §2.2, §2.3, §4 Executor, §4.3, §6.5, §8.2 & §8.4](../../new_version/ai_system_design_and_architecture.md), [Contract §1, §4.3 & §5.2](../../new_version/ai-service-contract.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0002](../../adr/ADR-0002-workspace-isolation.md), [ADR-0008](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md), [ADR-0009](../../adr/ADR-0009-two-node-approval-gate-interrupt.md).
- **Code blueprints:** `src/felops/ports/ledger.py`, `src/felops/adapters/postgres/ledger.py`, `src/felops/adapters/postgres/sql/0003_idempotency_ledger.sql`, `src/felops/services/ledger.py`, `src/felops/services/executor.py`, `src/felops/domain/tools.py`, `src/felops/app/container.py`, `src/felops/orchestrator/nodes/tool_selector.py`, `src/felops/orchestrator/nodes/executor.py`.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Shared Postgres architecture | Drop `asyncpg`; implement `PostgresLedger` in `adapters/postgres/ledger.py` on the single shared `PostgresPool` (`psycopg` v3) and create `idempotency_ledger` through numbered migration `0003_idempotency_ledger.sql` | ADR-0008 requires one driver, one pool, and one migration runner; a second pool and inline DDL cause connection-budget, timeout, and schema-drift problems. |
| Table shape | `idempotency_ledger` keyed by `(workspace_id, idem_key)` with non-blank `btrim` checks, JSONB `result`, `created_at`, and a `created_at` index | Preserves workspace isolation and first-writer identity at the database and gives future retention sweeps an index. |
| In-memory parity | Keep `InMemoryLedger` in `services/ledger.py` with the same first-writer-wins and validation behavior | Keeps offline runs and unit tests behaviorally aligned with Postgres when Postgres is not configured. |
| Call coverage | Apply ledger lookup and store to all non-preview calls, both `READ_ONLY` and `SIDE_EFFECTING` | Matches Execution Plan `3.6`/`7.4`, Issue `#37`, Design §4.3, and Contract §4.3; new turns still run live because each invocation gets a fresh key. |
| Key identity | Keep `tool_selector.compute_idem_key()` per-attempt nonce; only retries and checkpointed approval resumes carrying the same key replay | Keeps new turns fresh while protecting checkpoint replay and transport retries. HTTP redelivery remains covered by Task `3.5` job idempotency and approval resume by Task `3.4` guards. |
| Preview bypass | Preview calls (`scope.preview=True`, both mocked preview writes and live preview reads) never read from or write to the durable ledger | Preview must not pollute production replay state or mask live preview reads. |
| Replay events | On a ledger replay emit both `tool.started` and `tool.completed` through the configured emitter and any per-call emitter using `scope.initiated_by` | SSE streams, UI Trace, and Backend execution history projections rely on `tool.completed`; an eventless replay hides a completed action. |
| Concurrent cold miss | First writer wins via `INSERT ... ON CONFLICT DO NOTHING`; when `put()` returns `False`, re-read the winning row, set `call.outcome` and emit `tool.completed` from it, and mark `ToolOutcome.deduplicated=True` | Makes both callers and the database agree on the canonical result; the Backend's unique execution key remains the authoritative cross-service single-execution guard and the AI ledger is a durable first-writer-wins replay cache. |
| Terminal vs recoverable failures | Cache succeeded outcomes and terminal non-retryable Backend failures (`retryable=False`, e.g. `connector_not_connected`, `invalid_tool_call`); never cache retryable errors (`_RETRYABLE_CODES` or `retryable=True`) or transport/auth/malformed failures (`backend_unauthorized`, `invalid_backend_response`) | Matches Contract §4.3 terminal-duplicate semantics while letting recovery and provider outages retry successfully with the same key. |
| Fail-open and safe logs | Catch ledger timeout, pool, and corrupt-entry errors on lookup and store, log `type(exc).__name__` or `corrupt_ledger_entry` with no secrets or raw arguments, and continue through the normal Backend path | A ledger outage must not fail the tool call; the Backend still guards writes, and corrupt rows must be visible without leaking input data. |
| Container wiring | `Container.ledger` selects `PostgresLedger(resolved_postgres)` when Postgres is configured and `InMemoryLedger()` otherwise; inject into `Executor` with `ExecutorOptions(ledger=...)` | Without container injection the ledger is dead code; injecting through options keeps `Executor` testable and avoids a new service. |
| Replay observability | Keep `deduplicated: bool = False` on `ToolOutcome`; do not add new required event `data` keys | Gives tests and traces a clear replay marker without widening Contract §9 event payloads or breaking Backend projections. |

## 2. Contracts & pre-deploy prerequisites

### Interfaces and shared contract

The ledger is internal to the AI Service; no HTTP endpoint or shared contract document changes are required. Contract §4.3 already defines unique per-attempt keys and terminal-duplicate replay.

| Interface | Input & output | Behavior & error handling |
| --- | --- | --- |
| `IdempotencyLedger.get()` | Workspace ID and idempotency key; returns `ToolResult` or `None` | Workspace-scoped lookup; returns the stored terminal result or a miss. Unreadable stored entries raise a typed corrupt-entry error for the executor to handle fail-open. |
| `IdempotencyLedger.put()` | Workspace ID, idempotency key, terminal `ToolResult`; returns `bool` | Stores the result only when the key is unseen; returns `False` when one already existed and never overwrites it. Rejects blank keys. |
| `ExecutorOptions.ledger` and `Executor.execute()` | Optional `IdempotencyLedger`; call, workspace context, execution scope, optional emit sink | Checks and stores terminal results for all non-preview calls; replays stored results with started/completed events; reconciles concurrent writers to the winning row; fails open on ledger errors. |
| `Container.ledger` | Optional injected ledger; resolves `PostgresLedger` when Postgres is configured, otherwise `InMemoryLedger` | Passes the resolved ledger into `Executor`; startup/shutdown remains on the existing shared pool lifecycle. |
| `idempotency_ledger` table | `workspace_id`, `idem_key`, JSONB `result`, `created_at`; primary key `(workspace_id, idem_key)` | Additive migration `0003_idempotency_ledger.sql`; rejects blank workspace or key values; indexed by creation time. |

### Dependencies & pre-deploy

- **Packages:** No new packages added (`pyproject.toml` and `uv.lock` match `dev`, using existing `psycopg[binary]`, `psycopg-pool`, and checkpointer dependencies with no `asyncpg`).
- **Schema:** Apply additive migration `0003_idempotency_ledger.sql` before relying on Postgres ledger persistence.
- **Backend contract:** No edits to `docs/new_version/ai-service-contract.md` or the Backend copy are required; Contract §4.3 and §5.2 already describe this behavior.
- **Verification:** Offline checks (`ruff`, `lint-imports` 7/7, `check-agent-workflow.sh`, Docker Compose config, and `pytest -m "not live"` with `2429 passed`) and Wave 3 live verification (`test_postgres_ledger_live.py` `5/5`, `test_jobs_live.py` + `test_approval_decision_live.py` `6/6`, plus online FastAPI/DeepSeek Flash/TEI/Qdrant/Postgres/MockBackend Scenarios A–E) all passed.

## 3. Technical design & invariants

### Ledger port, domain, and adapters

- **Port (`src/felops/ports/ledger.py`):** Protocol with `get(workspace_id, idem_key) -> ToolResult | None` and `put(workspace_id, idem_key, result) -> bool`. Docstrings state workspace isolation, first-writer-wins, all non-preview call coverage, and terminal-result semantics. The port imports only domain types.
- **Postgres schema (`src/felops/adapters/postgres/sql/0003_idempotency_ledger.sql`):** Creates `idempotency_ledger` with `workspace_id TEXT NOT NULL CHECK (btrim(workspace_id) <> '')`, `idem_key TEXT NOT NULL CHECK (btrim(idem_key) <> '')`, `result JSONB NOT NULL`, `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`, and `PRIMARY KEY (workspace_id, idem_key)`. Adds `idempotency_ledger_created_at_idx` on `created_at` for retention operations. The migration runs through `run_migrations()` under the existing advisory lock and checksum tracking.
- **Postgres adapter (`src/felops/adapters/postgres/ledger.py`):** `PostgresLedger(pool: PostgresPool, *, timeout=...)` uses the shared pool with `dict_row` and `Jsonb`, wraps operations in a bounded timeout, and executes `SELECT result ... WHERE workspace_id = ... AND idem_key = ...` and `INSERT ... ON CONFLICT (workspace_id, idem_key) DO NOTHING`, returning whether a row was inserted (`rowcount == 1`). It never owns a pool or closes the shared pool.
- **Typed corrupt-entry error:** When a stored JSONB row cannot be validated as a `ToolResult`, the adapter raises a typed corrupt-entry error instead of returning an unrelated payload, so the executor can log `corrupt_ledger_entry` and fail open.
- **In-memory adapter (`src/felops/services/ledger.py`):** `InMemoryLedger` rejects blank keys, stores deep-copied results per workspace key, returns misses for unseen keys, and returns `False` without overwriting on duplicate `put()`. It offers the same observable contract as Postgres for offline runs and unit tests.
- **Retention posture:** Ledger rows are retained for retry and checkpoint-replay durability. The `created_at` index supports a later operator cleanup or retention job; this task does not add automatic expiry or in-progress claim rows. The Backend's `UNIQUE(workspace_id, idempotency_key)` remains the authoritative single-execution guard.

### Executor lookup, execution, replay, and reconciliation

- **Preflight unchanged:** Keep `validate_args(call)`, the existing retry allowlist `_RETRYABLE_CODES`, per-sink event emission protection, and the `emit=` keyword contract from the current graph executor node.
- **Scope gate:** Ledger lookup and store apply when a ledger is configured, the call is not a preview (`scope.preview` is false), and the call is a normal tool execution. Side-effect-class filtering is removed so `READ_ONLY` and `SIDE_EFFECTING` calls share the same behavior. Preview calls skip both lookup and store; mocked preview writes return before any ledger access and live preview reads call the Backend directly.
- **Lookup and replay:** Before executing, look up `(ctx.workspace_id, call.idem_key)`. On a hit, set the stored result as `call.outcome`, set `ToolOutcome(..., attempts=0, deduplicated=True)`, and emit both `tool.started` and `tool.completed` through the configured emitter and any per-call `emit` sink using `scope.initiated_by`. Do not call the Backend.
- **Terminal classification:** Store succeeded outcomes and terminal Backend errors where `error.retryable` is false and the code is not one of the retryable/transport/auth/malformed non-cacheable failures. Never store `_RETRYABLE_CODES` failures, any failure with `retryable=True`, `backend_unauthorized`, or `invalid_backend_response`. Execution exceptions and transport faults propagate through the existing error path without being stored.
- **Store and reconcile:** After a live call produces a terminal result, call `ledger.put()`. If it returns `True`, keep the live outcome. If it returns `False`, re-read the winning canonical row for the same workspace key; when found, replace `call.outcome` with the winning result, mark the outcome `deduplicated=True`, update the execution result, and emit `tool.completed` from the canonical result. If the re-read misses because of a ledger error, keep the live outcome and log safely.
- **Fail-open and diagnostics:** Wrap lookup and store in error handling for timeouts, pool/connection errors, and corrupt-entry errors. Log only `type(exc).__name__` (and an explicit `corrupt_ledger_entry` marker for unreadable rows) plus workspace-safe identifiers; never log raw arguments, results, tokens, or DSNs. Continue the call through the normal Backend path on any ledger failure. Do not let ledger failures fail a call or skip storing protection elsewhere.
- **Outcome marker:** Keep `ToolOutcome.deduplicated: bool = False` in `domain/tools.py` for replays and reconciled losers. Graph state and event payloads keep their existing Contract §9 keys; whether trace metadata surfaces the flag is left to observability without changing event schemas.

### Key identity and deduplication boundaries

- **Per-attempt key:** `tool_selector.compute_idem_key()` keeps its per-invocation nonce, so repeating "Where is my order?" on a later turn creates a new key and runs live. Storing reads is therefore safe: only an exact retry or replay of the same invocation reuses the cached read.
- **What the ledger protects:** In-process transport retries of a call, crash-and-resume replays of a checkpointed `ToolCall` (including an approval approved then replayed from its checkpoint), and identical-key redeliveries.
- **Adjacent protections:** Duplicate `POST /messages` HTTP requests are handled by the Task `3.5` jobs idempotency key and conversation lock; duplicate approval decisions are handled by Task `3.4` checkpoint consumption and busy guards; cross-service duplicate tool execution is prevented by the Backend's unique execution key even during a concurrent cold miss or after ledger loss.

### Container wiring and lifecycle

- **Resolution:** `Container` exposes `ledger: IdempotencyLedger | None = None`; `init_container()` accepts an injected ledger for tests. When no injected ledger is supplied, the container creates `PostgresLedger(resolved_postgres)` if Postgres is configured; otherwise it creates `InMemoryLedger()`.
- **Executor injection:** Construct `Executor` with `ExecutorOptions(ledger=resolved_ledger)` so the running graph's executor node uses the ledger automatically.
- **Lifecycle:** `PostgresLedger` uses the already opened shared `PostgresPool`; it creates no pool or sockets at construction. FastAPI lifespan shutdown keeps closing the pool strictly after `message_service.shutdown()`, and the ledger adapter adds no separate close step.

## 4. Delivery roadmap

### Slice 1 — Shared schema, port, and ledger adapters

- [x] **Done (#135)** · **Depends on:** Tasks `3.1` and `3.5` · **Satisfies:** `AC-1`, `AC-6 (adapter error types)`
- **Scope:** Align the branch with `dev`'s `psycopg` stack (`pyproject.toml`, `uv.lock`), add `0003_idempotency_ledger.sql`, define the `IdempotencyLedger` protocol and corrupt-entry error, implement `PostgresLedger` on the shared pool, and implement `InMemoryLedger` with behavioral parity.
- **Areas:** `pyproject.toml`, `uv.lock`, `src/felops/ports/ledger.py`, `src/felops/adapters/postgres/ledger.py`, `src/felops/adapters/postgres/__init__.py`, `src/felops/adapters/postgres/sql/0003_idempotency_ledger.sql`, `src/felops/services/ledger.py`.
- **Verification:** Adapter contract tests for workspace isolation, first-writer-wins, blank-key rejection, corrupt entries, and bounded timeout/fail-open shapes; Ruff and `lint-imports`.

### Slice 2 — Executor ledger semantics and replay behavior

- [x] **Done (#135)** · **Depends on:** Slice 1, Tasks `2.2`, `2.6`, `3.2`, `3.4` · **Satisfies:** `AC-2`, `AC-3`, `AC-4`, `AC-5`, `AC-6`
- **Scope:** Apply lookup/store to all non-preview calls, bypass previews, classify terminal versus non-cacheable failures, emit started and completed events on replay through both sinks, reconcile concurrent writers to the canonical row with `deduplicated=True`, and log ledger failures safely while failing open. Keep the current executor preflight, retry allowlist, argument validation, and per-sink event protection.
- **Areas:** `src/felops/services/executor.py`, `src/felops/domain/tools.py`, `src/felops/orchestrator/nodes/executor.py`, `src/felops/orchestrator/nodes/tool_selector.py`.
- **Verification:** Offline executor unit tests for read/write coverage, preview bypass, retryable and auth/malformed non-caching, terminal failure replay, replay events through configured and per-call emitters, concurrent winner reconciliation, and fail-open with safe log content.

### Slice 3 — Container wiring and offline verification

- [x] **Done (#135)** · **Depends on:** Slice 2 · **Satisfies:** `AC-7`, `AC-8`
- **Scope:** Wire ledger selection and `ExecutorOptions(ledger=...)` in the container, add wiring tests for Postgres versus in-memory selection, and update the project context/tree/ADR follow-up outside this document slice as assigned to their owners.
- **Areas:** `src/felops/app/container.py`, container and executor tests.
- **Verification:** Offline pytest suite, `uv run ruff check .`, `uv run lint-imports` (7/7 contracts), `bash bin/check-agent-workflow.sh`, and Compose config check.

### Slice 4 — Wave 3 live verification

- [x] **Done (#135)** · **Depends on:** Slice 3 · **Satisfies:** `AC-9`; live confirmation of `AC-1`–`AC-7`
- **Scope:** Run the live stack with Postgres, mock Backend, and the LLM; verify durable replay after restart, read and write coverage, preview bypass, transient recovery, terminal failure replay, workspace isolation, concurrent winner reconciliation, fail-open behavior, and replay events on approval resume.
- **Verification:** `DATABASE__URL=... pytest tests/integration/test_postgres_ledger_live.py` passed (`5/5`); `test_jobs_live.py` + `test_approval_decision_live.py` passed (`6/6`); full online FastAPI HTTP/SSE Scenarios A–E passed against DeepSeek Flash, TEI BGE-M3, Qdrant, Postgres (`0003_idempotency_ledger.sql`), and live `mock_backend` (fresh keys on new turns, read/write replay with `tool.*` SSE events, approval pause/resume replay, concurrent cold-miss winner reconciliation, non-cacheable `503`/`202`/`401` vs terminal `connector_not_connected`, preview isolation, and `TimeoutError` fail-open logging); all `ws_pr135_live_%` test rows cleaned up.

## 5. Downstream hand-off, risks, deploy order & rollback

### Downstream hand-off

- **Task `7.4` — Ledger redelivery and webhook retry tests:** Reuse the executor and ledger contracts to exercise all tool calls on redelivery and webhook retries without duplicates.
- **Tasks `5.8` and `7.3` — Startup recovery and crash testing:** Recovery replays must reuse checkpointed `idem_key` values so the ledger prevents duplicate side effects after restart.
- **Task `4.4` — Events table and trace:** Replay `tool.completed` events follow the same Contract §9 shape and can be projected without a new event type.
- **Observability:** `ToolOutcome.deduplicated` and safe ledger warnings provide replay visibility; a future retention job can sweep by `created_at`.

### Risks & mitigations

- **Stale data from caching reads:** New turns always mint a fresh per-attempt key, so cached reads only serve identical-key retries and replays; keep this boundary covered by tool-selector and executor tests.
- **Concurrent cold miss calls the Backend twice:** The Backend unique execution key guarantees one provider execution; the AI ledger reconciles both callers to the stored canonical result. Adding an in-progress lease is out of scope unless the Backend contract changes.
- **Permanent caching of terminal failures:** Terminal non-retryable failures replay for the same key per Contract §4.3; a new user retry receives a fresh key, and operators can rely on the creation-time index for future cleanup. Transient, auth, and malformed-response failures are never cached.
- **Ledger outage or corrupt row:** Every lookup and store fails open, logs only safe exception types or markers, and falls back to the Backend, which remains the cross-service guard; corrupt rows never cause raw payload logging.
- **Pool or migration drift:** Dropping `asyncpg`, reusing the shared pool, and using the numbered migration runner eliminate a second connection pool and schema drift; the import-layer contracts keep Postgres vendors out of services and orchestrator.
- **Replay hides execution from UI/history:** Replays emit both `tool.started` and `tool.completed` through configured and per-call sinks with the original initiator, preserving SSE and Backend execution history projections.
- **Preview pollution:** Preview calls bypass the durable ledger entirely, and tests cover both mocked preview writes and live preview reads.

### Deploy order & rollback

- **Deploy order:** Remove `asyncpg` in the dependency lock first, apply the additive `0003_idempotency_ledger.sql` migration through the existing migration runner, then deploy the service code. No Backend contract deployment is required.
- **Rollback:** Revert the service change to restore the pre-ledger executor; the table remains harmlessly additive and is not dropped as part of rollback. If Postgres is disabled, the container falls back to the in-memory ledger without dropping data. Do not delete Postgres data without explicit authorization.
