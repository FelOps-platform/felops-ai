# ADR-0008: Shared Postgres pool, lightweight SQL migrations, checkpointer, and M8 catalog deferral

Status: Accepted
Date: 2026-12-12
Deciders: FelOps AI Service team (Task 3.1)
Area: architecture, data, security, dependencies, deployment

## Context

Phase 3 introduces Postgres durability across the AI Service: LangGraph conversation checkpoints (Task `3.1`), durable jobs (`3.5`), the executor idempotency ledger (`3.6`), the ingestion status machine (`3.11`), and ordered conversation events (`4.4`) ([Design §2.2, §3](../new_version/ai_system_design_and_architecture.md), [Contract §1](../new_version/ai-service-contract.md)). Today the service runs exclusively on `InMemorySaver` and in-memory stores with no Postgres driver, pool, or schema migration mechanism.

Without one shared Postgres driver, connection pool lifecycle, and migration convention, parallel Phase 3 tasks risk opening competing pools (open PR [#135](https://github.com/FelOps-platform/felops-ai/pull/135) for Task `3.6` currently introduces `asyncpg`), exhausting Postgres connection budgets, or diverging on DDL ownership. At the same time, finding `M8` in the [Pre-P3 hardening plan](../work/pre-p3-hardening/plan.md) flagged a conflict to resolve alongside Task `3.1`: [Contract §1](../new_version/ai-service-contract.md) and [Design §4.3](../new_version/ai_system_design_and_architecture.md) mention a Postgres catalog copy, whereas Task `2.10` ([PR #158](https://github.com/FelOps-platform/felops-ai/pull/158)) keeps the synced catalog in memory with startup pull and seed fallback.

## Decision

- **Single async Postgres driver and shared pool (`src/felops/adapters/postgres/`):** Standardize on `psycopg[binary]==3.3.10`, `psycopg-pool==3.3.4`, and `langgraph-checkpoint-postgres==3.3.0` behind one shared `AsyncConnectionPool` wrapper in `src/felops/adapters/postgres/`. Because `langgraph-checkpoint-postgres` natively requires `psycopg` v3, standardizing all Postgres adapters on `psycopg` avoids running dual `asyncpg` and `psycopg` pools in one process. Open PR [#135](https://github.com/FelOps-platform/felops-ai/pull/135) (Task `3.6`, idempotency ledger) must align its `asyncpg` path onto this shared `psycopg` pool when rebased or merged.
- **Pool configuration and lifecycle:** Construct `AsyncConnectionPool` with `open=False` (no eager sockets on import or container construction; opened lazily during FastAPI `lifespan`) and `kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row}`.
  - `autocommit=True` is mandatory because `AsyncPostgresSaver.setup()` runs `CREATE INDEX CONCURRENTLY`, which PostgreSQL rejects inside a transaction block; multi-statement application SQL uses explicit `async with conn.transaction():`.
  - `prepare_threshold=None` disables server-side prepared statements in `psycopg` v3 (unlike `0`, which prepares on first execution) to keep transaction-pooler (PgBouncer) compatibility.
  - `row_factory=dict_row` provides consistent named-column row access across adapters.
  - Pool bounds (`min_size`, `max_size`, `connect_timeout`, `pool_timeout`, `max_idle`, `max_lifetime`) and URL scheme validation fail fast before opening sockets, and the redacted DSN exposes no password in `repr()`, logs, or exceptions.
  - In FastAPI `lifespan`, register `postgres.close` **first** on `AsyncExitStack` so LIFO teardown runs `message_service.shutdown()` (cancelling and awaiting in-flight graph tasks) strictly **before** closing the Postgres pool.
- **Lightweight forward-only SQL migrations + LangGraph-owned `setup()`:** Track FelOps-owned tables (`jobs`, `idempotency_ledger`, `knowledge_sources`, `conversations`, `conversation_jobs`, `events`) via numbered `.sql` files applied by a small runner (`conversation_messages` is intentionally excluded because Backend Postgres owns UI transcripts and LangGraph `checkpoints` owns AI cognitive message history):
  - Stores applied versions in `felops_schema_migrations` (`version`, `name`, `checksum`, `applied_at`).
  - Serializes concurrent startup or CLI runs with PostgreSQL advisory locks (`pg_advisory_lock` / `pg_advisory_unlock`).
  - Verifies SHA-256 checksums of previously applied files, raising `MigrationChecksumError` on drift.
  - Executes each migration inside an explicit transaction with atomic rollback on error.
  - Runs idempotently at startup (configurable) and via `python -m felops.app.migrate`.
  - Leaves LangGraph checkpoint tables owned by idempotent `AsyncPostgresSaver.setup()` rather than duplicating upstream DDL in custom SQL files.
- **M8 catalog persistence deferred for V1:** Do **not** add a Postgres `catalog` table in Task `3.1`. Task `2.10` (`#158`) already initializes `ToolRegistry` via startup `GET /catalog?full=true` with fail-soft fallback to the packaged seed catalog and applies live `PUT /catalog` pushes, which is sufficient for V1 single-process deployments ([ADR-0005](ADR-0005-backend-catalog-and-effective-tools.md)). Revisit only if multi-replica coordination or Backend-offline cold-start freshness becomes required. Keep [Contract §1](../new_version/ai-service-contract.md) and [Design §4.3](../new_version/ai_system_design_and_architecture.md) unchanged here and flag the wording for the consolidated Backend contract-sync PR.
- **Layering boundary (`ADR-0001`):** Enforce via `import-linter` in `pyproject.toml` that `psycopg`, `psycopg_pool`, and `langgraph_checkpoint_postgres` are forbidden in `felops.services`, `felops.orchestrator`, `felops.domain`, `felops.ports`, and `felops.api` (`API does not import Postgres vendors`).

## Alternatives considered

### Option A: Dual drivers (`asyncpg` for application repositories + `psycopg` for `langgraph-checkpoint-postgres`)

- Benefits: Slightly faster raw throughput on bespoke `asyncpg` queries and avoids rebasing PR [#135](https://github.com/FelOps-platform/felops-ai/pull/135)'s driver choice.
- Costs: Doubles connection pools, Postgres connection limits, transaction/error-handling semantics, and driver dependencies inside the API container while still requiring `psycopg` v3 for `AsyncPostgresSaver`.
- Reason selected or rejected: Rejected. One shared `psycopg_pool.AsyncConnectionPool` covers both LangGraph checkpointing and application repositories cleanly.

### Option B: Alembic + SQLAlchemy ORM/Core for migrations

- Benefits: Mature migration CLI with autogenerate, downgrade scaffolding, and wide community familiarity.
- Costs: Introduces SQLAlchemy and Alembic dependencies solely for a handful of explicit async SQL tables without using an ORM anywhere in the domain or adapter layers.
- Reason selected or rejected: Rejected. Numbered forward-only `.sql` files with advisory locking and SHA-256 verification stay minimal, transparent, and zero-ORM.

### Option C: Persist the global system catalog copy in Postgres during Task `3.1` (M8)

- Benefits: Aligns literally with early wording in [Contract §1](../new_version/ai-service-contract.md) and [Design §4.3](../new_version/ai_system_design_and_architecture.md), allowing multi-replica workers to read a shared DB copy.
- Costs: Adds schema, write-path coordination, and cache-invalidation/staleness risks without solving an active V1 problem, since Task `2.10` already pulls on startup and falls back to the packaged seed.
- Reason selected or rejected: Rejected for V1. Deferred cleanly via ADR-0008 and flagged for Backend contract alignment.

## Consequences

### Benefits

- One bounded `psycopg_pool.AsyncConnectionPool` serves LangGraph checkpoints, the Task `3.5` `jobs` repository, and the remaining upcoming Phase 3/4 repositories (`3.6`, `3.11`, `4.4`).
- Full restart durability for graph state, `agent_config`, `effective_tools`, execution trace, and paused `interrupt()` runs, while local/offline unit tests continue running on `InMemorySaver`.
- Strict `import-linter` contracts keep Postgres vendor packages isolated inside `adapters/postgres/` and `app/` wiring ([ADR-0001](ADR-0001-ports-and-adapters-layering.md)).

### Trade-offs and risks

- **PR `#135` rebase required:** Open Task `3.6` PR [#135](https://github.com/FelOps-platform/felops-ai/pull/135) uses `asyncpg` and must be updated to consume the shared `psycopg` pool and migration runner.
- **`autocommit=True` pool default discipline:** Because connections default to `autocommit=True` for `AsyncPostgresSaver.setup()`, any multi-statement application repository method must explicitly enter `async with conn.transaction():`.
- **Forward-only SQL discipline:** Numbered SQL migrations do not auto-generate down scripts; schema changes rely on additive migrations or explicit forward fixes, and modifying an already-applied SQL file fails fast via `MigrationChecksumError`.
- **Contract wording lag (M8):** `docs/new_version/ai-service-contract.md` §1 and `docs/new_version/ai_system_design_and_architecture.md` §4.3 still mention a Postgres catalog copy until updated jointly with the Backend team.

### Operations

- Migration: Set `DATABASE__URL` and optional `DATABASE__CHECKPOINTER_BACKEND` (`auto` | `postgres` | `memory`). Startup runs pending SQL migrations and `AsyncPostgresSaver.setup()` idempotently by default, or operators can run `uv run python -m felops.app.migrate` prior to rollout.
- Rollback: Application code rolls back via `git revert` (setting `DATABASE__CHECKPOINTER_BACKEND=memory` restores `InMemorySaver` and skips `PostgresPool` creation when `postgres` is not explicitly injected, allowing zero-Postgres rollback without dropping tables). Schema tables remain harmlessly additive; dropping data requires explicit authorization per `AGENTS.md`.
- Monitoring: Log migration versions applied, `checkpointer_backend` selected at startup, pool open/close lifecycle events, and redacted connection targets only (never passwords).
- Documentation: Tracked in `docs/work/3.1-postgres-checkpointer/` (`brief.md`, `plan.md`), `docs/adr/README.md`, and `pyproject.toml` `import-linter` contracts.

## Follow-ups

- [x] Complete Task `3.1` Slices 2–4: settings, shared `PostgresPool` and migration runner, `AsyncPostgresSaver` wiring, and restart/isolation/pause-resume verification.
- [x] Rebase and align open PR [#135](https://github.com/FelOps-platform/felops-ai/pull/135) (Task `3.6` idempotency ledger) onto the shared `psycopg` pool and numbered SQL migration runner.
- [ ] Flag the M8 V1 catalog persistence deferral in the consolidated Backend contract-sync PR so `ai-service-contract.md` §1 and `ai_system_design_and_architecture.md` §4.3 reflect V1 reality.
- [x] Build Task `3.5` (`jobs`) schema as numbered forward-only migration `0002_jobs.sql`.
- [x] Build Task `3.11` (`knowledge_sources`) schema as numbered forward-only migration `0004_knowledge_sources.sql` on this runner.
- [ ] Build Task `4.4` (`events`) schema as a numbered forward-only `.sql` migration on this runner.

## References

- [Execution Plan — Task 3.1](../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md) and [Issue #32](https://github.com/FelOps-platform/felops-ai/issues/32)
- [Task 3.1 brief](../work/3.1-postgres-checkpointer/brief.md) and [Task 3.1 plan](../work/3.1-postgres-checkpointer/plan.md)
- [Pre-P3 hardening plan](../work/pre-p3-hardening/plan.md) (`H4`, `M8`) and [PR #135](https://github.com/FelOps-platform/felops-ai/pull/135)
- [AI System Design & Architecture §2.2, §2.3, §3, §4.3 & §5](../new_version/ai_system_design_and_architecture.md) and [AI Service Contract §1](../new_version/ai-service-contract.md)
- [ADR-0001 Ports-and-adapters layering](ADR-0001-ports-and-adapters-layering.md), [ADR-0002 Workspace isolation](ADR-0002-workspace-isolation.md), and [ADR-0005 Backend catalog & effective tools](ADR-0005-backend-catalog-and-effective-tools.md)
