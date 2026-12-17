# Feature brief: Idempotency ledger in the executor (Task 3.6)

- **Status:** Done
- **Created:** 2026-12-17 · **Plan:** [plan.md](plan.md) · **Issue:** [#37](https://github.com/FelOps-platform/felops-ai/issues/37) · **PR:** [#135](https://github.com/FelOps-platform/felops-ai/pull/135)

## Context & goal

Tool calls can be retried or replayed after a transient transport failure, an approval resume, or a service restart. Without a durable record of completed calls, a retry could execute a side-effecting action twice, and a crash after the Backend succeeds could lose the result before the graph checkpoints it. The executor needs a workspace-scoped idempotency ledger that returns the stored terminal result for a repeated key instead of calling the Backend again, while still letting every new user turn run live.

Task `3.6` adds the ledger boundary, its Postgres and in-memory adapters on the shared Postgres pool and migration runner from ADR-0008, and the executor lookup, replay, concurrency, and fail-open behavior required by Execution Plan rows `3.6` and `7.4`, Design §4.3 and §8.2/§8.4, Contract §4.3 and §5.2, and Issue `#37`. PR `#135` has been rebased onto `dev`, reworked onto the shared pool/migration architecture, and verified offline and live.

- **Product constraints:**
  - **Workspace isolation:** A ledger entry is only visible inside the workspace that stored it; the same key in another workspace is independent.
  - **First writer wins:** Once a terminal result is stored for a workspace key, another writer can never overwrite it.
  - **All non-preview calls are keyed:** Reads and writes both use the ledger for an identical key, while preview runs never read from or write to it.
  - **Fresh new turns:** Every new tool invocation attempt receives a fresh key, so a later customer turn always runs live; only retries and replays carrying the same key reuse the stored result.
  - **Backend remains authoritative:** The Backend's unique execution key is still the cross-service single-execution guard; the AI ledger is a durable first-writer-wins replay cache that also survives restarts and reports replays as completed executions.

## Non-goals

- **Changing the shared Backend contract:** Contract §4.3 already defines per-attempt keys and terminal duplicates; no edit to `ai-service-contract.md` or the Backend copy is required.
- **Backend execution deduplication:** Owned by the Backend's executions table and `POST /internal/workspaces/{workspace_id}/tools/call`.
- **HTTP message idempotency and conversation locks:** Owned by Task `3.5` jobs.
- **Approval decision validation and checkpoint consumption:** Owned by Tasks `3.2` and `3.4`.
- **Startup recovery of orphaned jobs:** Owned by Task `5.8`.
- **Automatic ledger retention sweeps or in-progress execution leases:** Not introduced in this task; the schema records creation time for a later retention job, and the Backend guards cross-service single execution.

## User flows

1. **Retry the same tool call:** The executor receives a call whose key already has a terminal result; it returns that stored result without contacting the Backend and still emits started and completed tool events so the stream and execution history stay complete.
2. **New customer turn repeats an action:** `tool_selector` mints a fresh per-attempt key; the ledger misses and the tool runs live, returning current data instead of a stale stored result.
3. **Crash or replay after the Backend succeeded:** A checkpointed call or redelivered attempt carrying the same key finds the stored result after restart and replays it without a second Backend execution.
4. **Concurrent duplicates race:** Two workers both see an unseen key and call the Backend; the first stored result is canonical, the second worker reconciles to that stored row, and both callers and the event stream report the same outcome.
5. **Transient failure recovers:** A retryable failure, transport error, authentication error, or malformed Backend response is not stored; a later attempt with the same key reaches the Backend and can succeed.
6. **Terminal failure replays:** A terminal Backend failure such as a disconnected connector or invalid tool call is stored and replayed for the same key, matching Contract §4.3.
7. **Preview runs:** Preview reads run live and preview writes are mocked locally; neither reads from nor writes to the durable ledger.
8. **Ledger unavailable or corrupt:** A ledger timeout, pool outage, or unreadable stored entry is logged safely and the call fails open to the normal Backend path without failing the turn or exposing secrets or raw arguments.

## Acceptance criteria

- [x] **AC-1 (Durable, isolated, first-writer-wins storage):** The ledger persists workspace-scoped terminal results in Postgres through the shared pool and numbered migration runner, rejects blank workspace keys or idempotency keys, and never overwrites an existing key; the in-memory ledger has the same observable behavior when Postgres is not configured.
- [x] **AC-2 (All non-preview tool calls covered):** Both read-only and side-effecting non-preview calls with the same key return the stored terminal result without calling the Backend again. A new invocation attempt with a fresh key runs live, and preview reads or mocked preview writes never read from or write to the durable ledger.
- [x] **AC-3 (Terminal results cached, recoverable failures not):** Succeeded outcomes and terminal non-retryable Backend failures are stored and replayed for the same key. Retryable failures, transport errors, authentication failures, and malformed-response failures are not stored, so a retry with the same key reaches the Backend and can recover.
- [x] **AC-4 (Concurrent duplicate reconciliation):** When two concurrent calls race on an unseen key, the first stored result wins; the losing worker re-reads and returns the winning canonical result, records that outcome on the tool call, marks it deduplicated, and emits the completion event for that canonical result.
- [x] **AC-5 (Replay event completeness):** A ledger replay emits both `tool.started` and `tool.completed` through the configured emitter and any per-call emitter with the call's initiator, so SSE streams, UI Trace, and Backend execution history never miss a completed execution.
- [x] **AC-6 (Fail-open with safe diagnostics):** Ledger lookup or store timeouts, pool outages, and corrupt stored entries do not fail the tool call; the executor logs only a safe failure reason or exception type without secrets or raw arguments and continues through the normal Backend path.
- [x] **AC-7 (Container wiring and lifecycle):** When Postgres is configured the container uses the Postgres ledger on the shared pool and injects it into the executor; otherwise it uses the in-memory ledger. The ledger adds no second driver or pool and respects the existing pool shutdown ordering.
- [x] **AC-8 (Offline verification):** The offline unit and contract test suite, Ruff, all import-layer contracts, the Compose config check, and the agent-harness check pass.
- [x] **AC-9 (Live verification):** Wave 3 live verification against Postgres, the mock Backend, and the LLM confirms durable replay after restart, read and write coverage, preview bypass, transient-failure recovery, terminal-failure replay, workspace isolation, concurrent reconciliation, fail-open behavior, and no duplicate eventless replays.

## References

- [Execution Plan — Tasks 3.6 and 7.4](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [Issue #37](https://github.com/FelOps-platform/felops-ai/issues/37)
- [PR #135](https://github.com/FelOps-platform/felops-ai/pull/135)
- [AI System Design & Architecture §2.2, §2.3, §4 Executor, §4.3, §6.5, §8.2 & §8.4](../../new_version/ai_system_design_and_architecture.md)
- [AI Service Integration Contract §1, §4.3 & §5.2](../../new_version/ai-service-contract.md)
- [ADR-0001 Ports-and-adapters layering](../../adr/ADR-0001-ports-and-adapters-layering.md)
- [ADR-0002 Workspace isolation](../../adr/ADR-0002-workspace-isolation.md)
- [ADR-0008 Shared Postgres pool, migrations, and checkpointer](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md)
- [ADR-0009 Two-node approval gate and interrupt](../../adr/ADR-0009-two-node-approval-gate-interrupt.md)
- [Task 3.1 brief](../3.1-postgres-checkpointer/brief.md), [Task 3.2 brief](../3.2-approval-gate/brief.md), [Task 3.4 brief](../3.4-approval-decision-endpoint/brief.md) and [Task 3.5 brief](../3.5-jobs-table-status-endpoint/brief.md)

## Open decisions

None. Design choices are settled in the plan's Key decisions table.
