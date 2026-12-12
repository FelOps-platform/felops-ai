# Feature brief: Shared Postgres pool, migrations, and checkpointer (Task 3.1)

- **Status:** Done
- **Created:** 2026-12-12 · **Plan:** [plan.md](plan.md) · **Issue:** [#32](https://github.com/FelOps-platform/felops-ai/issues/32)

## Context & goal

Today the AI Service runs LangGraph on `InMemorySaver` with no Postgres driver, connection pool, or schema migration runner, so every API process or container restart drops conversation state, run-scoped `agent_config`, and paused graph runs.

Introducing a shared async Postgres connection pool, a lightweight versioned SQL migration runner, and durable LangGraph `AsyncPostgresSaver` checkpointing (carrying run-scoped `agent_config` and thread state) delivers restart durability and establishes the single Postgres foundation that unblocks Tasks `3.2`, `3.4`, `3.5`, `3.6`, `3.11`, and `4.4`.

- **Product constraints:**
  - **Self-contained recovery:** Checkpointed state carries the run's `agent_config`, `effective_tools`, messages, and trace so follow-up turns and paused resumes never depend on calling the Backend to refetch agent configuration.
  - **Workspace boundary:** Every conversation thread remains strictly scoped to `{workspace_id}:{conversation_id}` with zero cross-workspace state visibility.
  - **Zero-regression local/offline defaults:** Tests and local environments without Postgres keep working on `InMemorySaver` unless `postgres` persistence is explicitly configured or requested.

## Non-goals

- **`approval_gate` (`interrupt()` pause node & `approval.required` event):** Owned by Task `3.2`.
- **Approval decision & resume HTTP endpoint:** Owned by Task `3.4`.
- **`jobs` table, `waiting_approval` persistence, and `GET .../jobs/{id}`:** Owned by Task `3.5`.
- **Postgres executor idempotency ledger:** Owned by Task `3.6` (open PR [#135](https://github.com/FelOps-platform/felops-ai/pull/135), to be aligned onto the shared pool).
- **Ingestion status machine & Postgres source store:** Owned by Task `3.11`.
- **`events` table, durable `Last-Event-ID` replay, and `GET .../trace`:** Owned by Task `4.4`.
- **Startup crash recovery scan of `running` jobs:** Owned by Task `5.8`.
- **Postgres persistence of the global system catalog (`M8`):** Explicitly deferred for V1 per [ADR-0008](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md); Task `2.10` startup `GET /catalog?full=true` with seed fallback and `PUT /catalog` remain sufficient, and shared contract wording is flagged for Backend sync rather than edited here.

## User flows

1. **Turn persistence across restart:** A customer message completes Turn 1, the pool, graph, or API container shuts down cleanly and restarts, and Turn 2 resumes with the prior conversation messages, `agent_config`, `effective_tools`, and execution trace intact.
2. **Updated `agent_config` on follow-up turn:** On Turn 2, if no new `agent_config` is supplied, the run keeps Turn 1's persisted copy; if the Backend supplies an updated `agent_config`, the run replaces and persists the updated copy in the checkpoint.
3. **Workspace isolation:** Two different workspaces submit turns using the identical `conversation_id`, and each reads and updates only its own `{workspace_id}:{conversation_id}` checkpoint with zero cross-workspace leakage.
4. **Explicit CLI and startup migration:** Operators run `python -m felops.app.migrate` (or allow automatic startup migration) repeatedly without error; schema updates apply once under an advisory lock and fail fast if a previously applied SQL file changes.
5. **Paused graph resume after restart:** A graph run paused via `interrupt()` survives full pool and graph teardown, restarts cleanly, and resumes via `Command(resume=...)` with its checkpointed `agent_config` intact.

## Acceptance criteria

- [x] **AC-1 (Shared Postgres pool lifecycle):** `AsyncConnectionPool` is opened lazily on startup (`lifespan`), bounded by explicit pool size and timeout limits, exposes a redacted DSN only, and closes strictly AFTER `message_service.shutdown()`.
- [x] **AC-2 (Versioned SQL migrations):** Numbered SQL migrations track applied state in `felops_schema_migrations`, serialize concurrent runs via a PostgreSQL advisory lock, detect SHA-256 checksum drift by raising `MigrationChecksumError`, run each migration in its own transaction with atomic rollback on error, and run idempotently on startup and via `python -m felops.app.migrate`.
- [x] **AC-3 (Postgres checkpointer & strict msgpack serialization):** `AsyncPostgresSaver` is wired with `JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)`, runs idempotent `setup()`, and completes a full `AgentState` round-trip under `LANGGRAPH_STRICT_MSGPACK=true`.
- [x] **AC-4 (Restart durability & `agent_config` semantics):** Conversation messages, `agent_config`, `effective_tools`, and execution trace survive a full pool, process, or container restart; Turn 2 without a new `agent_config` preserves Turn 1's copy, whereas Turn 2 with an updated `agent_config` replaces and persists the new copy.
- [x] **AC-5 (Workspace isolation):** Identical `conversation_id` values under two different `workspace_id`s produce isolated `{workspace_id}:{conversation_id}` checkpoints with zero cross-workspace leakage.
- [x] **AC-6 (Pause/resume durability):** A graph paused with `interrupt()` survives full pool and graph teardown and restart, and resumes cleanly via `Command(resume=...)` with its `agent_config` intact.
- [x] **AC-7 (Backend selector & config validation):** `database.checkpointer_backend` supports `auto`, `postgres`, and `memory`: `auto` selects Postgres when `database.url` (or `DATABASE_URL`) is configured and `InMemorySaver` otherwise; `postgres` fails fast if the URL is missing or a placeholder; `memory` forces `InMemorySaver` and skips `PostgresPool` creation when `postgres` is not explicitly injected. Invalid URL schemes or pool bounds fail fast before opening sockets.
- [x] **AC-8 (Layering & secret hygiene):** `import-linter` forbids `psycopg`, `psycopg_pool`, and `langgraph_checkpoint_postgres` in `services`, `orchestrator`, `domain`, `ports`, and `api`; the DSN password (including `sslpassword=`) never appears in `repr()`, logs, or exceptions.

## References

- [Execution Plan — Task 3.1](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [Issue #32](https://github.com/FelOps-platform/felops-ai/issues/32)
- [AI System Design & Architecture §2.2, §2.3, §3, §4.3, §5 & §6.5](../../new_version/ai_system_design_and_architecture.md)
- [AI Service Integration Contract §1](../../new_version/ai-service-contract.md)
- [ADR-0001 Ports-and-adapters layering](../../adr/ADR-0001-ports-and-adapters-layering.md)
- [ADR-0002 Workspace isolation](../../adr/ADR-0002-workspace-isolation.md)
- [ADR-0008 Shared Postgres pool, migrations, checkpointer, and M8 catalog deferral](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md)
- [Pre-P3 hardening plan](../pre-p3-hardening/plan.md) (`H4`, `M8`)

## Open decisions

None.
