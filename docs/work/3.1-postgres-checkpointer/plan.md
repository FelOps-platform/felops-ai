# Implementation plan: Shared Postgres pool, migrations, and checkpointer (Task 3.1)

- **Status:** Done
- **Created:** 2026-12-12 · **Task:** 3.1 · **Brief:** [brief.md](brief.md) · **Issue:** [#32](https://github.com/FelOps-platform/felops-ai/issues/32)

## 1. Goal & key decisions

Introduce one shared async Postgres connection pool, a lightweight versioned SQL migration runner, and durable LangGraph `AsyncPostgresSaver` checkpointing so conversation state, run-scoped `agent_config`, `effective_tools`, and paused `interrupt()` runs survive restarts and unblock Tasks `3.2`, `3.4`, `3.5`, `3.6`, `3.11`, and `4.4`.

- **Owning docs:** [Execution Plan Task 3.1](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [Design §2.2, §2.3, §3, §4.3, §5 & §6.5](../../new_version/ai_system_design_and_architecture.md), [Contract §1](../../new_version/ai-service-contract.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0002](../../adr/ADR-0002-workspace-isolation.md), [ADR-0008](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md), [Pre-P3 hardening plan](../pre-p3-hardening/plan.md).
- **Code blueprints:** `src/felops/app/settings.py` (`Settings`, `OptionalSecretStr`, `_is_placeholder`), `src/felops/app/container.py` (`init_container`, upfront config validation), `src/felops/api/main.py` (`lifespan` and `AsyncExitStack`), `src/felops/orchestrator/graph.py` (`build_graph`, `JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)`).

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Single Postgres driver | `psycopg[binary]==3.3.10`, `psycopg-pool==3.3.4`, `langgraph-checkpoint-postgres==3.3.0` | `AsyncPostgresSaver` requires `psycopg` v3; standardizing one driver avoids dual `asyncpg` + `psycopg` pools (PR `#135` must align to this pool on rebase). |
| Pool parameters | `AsyncConnectionPool(open=False, kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})`; explicit `conn.transaction()` for multi-statement app SQL | `open=False` avoids sockets during construction; `autocommit=True` and `dict_row` are required by `AsyncPostgresSaver.setup()` (`CREATE INDEX CONCURRENTLY` and `row["v"]`); `prepare_threshold=0` keeps PgBouncer compatibility. |
| Schema & migrations | Lightweight numbered SQL runner (`felops_schema_migrations`, advisory lock, SHA-256 checksum) + LangGraph-owned `AsyncPostgresSaver.setup()` | Minimal zero-ORM migration runner for FelOps tables (`3.5`, `3.6`, `3.11`, `4.4`) while letting LangGraph own checkpoint DDL (`CONCURRENTLY` indexes included). |
| Settings resolution | `Settings` wraps per-source resolution (`_DatabaseUrlPrioritySource`) so `init > env > dotenv > yaml > file_secret`, with `DATABASE__URL` > `DATABASE_URL` within each source; `checkpointer_backend`: `auto` \| `postgres` \| `memory` | Honors FelOps `SECTION__KEY` conventions alongside Compose's `DATABASE_URL` / `DATABASE__URL` env overrides without `.env` `DATABASE__URL` clobbering OS `DATABASE_URL`; `auto` keeps zero-Postgres unit tests on `InMemorySaver`. |
| Lifespan LIFO teardown | Push `postgres.close` onto `AsyncExitStack` **first**, before adapter closes, `event_bus.close`, and `message_service.shutdown` | `AsyncExitStack` unwinds LIFO, guaranteeing `message_service.shutdown()` cancels and awaits in-flight graph tasks before the pool closes. |
| M8 catalog persistence | Defer Postgres catalog table for V1 ([ADR-0008](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md)) | Task `2.10` startup `GET /catalog?full=true` with seed fallback and `PUT /catalog` is sufficient for V1; Contract §1 and Design §4.3 wording flagged for Backend sync. |

## 2. Contracts & pre-deploy prerequisites

### Dependencies & pre-deploy

- **New packages:** `langgraph-checkpoint-postgres==3.3.0`, `psycopg[binary]==3.3.10`, `psycopg-pool==3.3.4` pinned in `pyproject.toml` and locked in `uv.lock`.
- **Pre-deploy:**
  - Add `database` defaults to `config/default.yaml` and `DatabaseSettings` to `src/felops/app/settings.py`.
  - Document `DATABASE__URL` / `DATABASE_URL` and `DATABASE__CHECKPOINTER_BACKEND` in `.env.example`.
  - `docker/docker-compose.yml` provides `postgres:16` (`pgdata` volume) and sets both `DATABASE_URL` and `DATABASE__URL` on `api` so root `.env` overrides cannot break Compose networking.
  - Optional pre-rollout CLI: `uv run python -m felops.app.migrate` (also runs idempotently on startup when `database.run_migrations_on_startup` is enabled).
  - No Backend API or shared contract doc changes (`docs/new_version/` stays untouched in Task `3.1`).

## 3. Technical design & invariants

### Settings, backend selector & redaction (`app/settings.py`)

- **`DatabaseSettings`:**
  - `Settings.settings_customise_sources` wraps `init_settings`, `env_settings`, `dotenv_settings`, and `file_secret_settings` in `_DatabaseUrlPrioritySource`, ensuring constructor kwargs > OS env > `.env` > YAML > file secrets while giving `DATABASE__URL` precedence over flat `DATABASE_URL` within each source.
  - `checkpointer_backend: Literal["auto", "postgres", "memory"] = "auto"`.
  - Bounded pool and lifecycle fields: `min_size` (`>= 1`), `max_size` (`>= min_size`), `connect_timeout` (`> 0`), `pool_timeout` (`> 0`), `statement_timeout_ms` (`> 0`), `max_idle` (`> 0`), `max_lifetime` (`> 0`), `run_migrations_on_startup: bool = True`, `setup_checkpointer_on_startup: bool = True`.
- **Fail-fast pre-socket validation:** Reject invalid URL schemes (anything other than `postgresql` or `postgres`), missing hosts, placeholder URLs/credentials, and invalid pool bounds (`max_size < min_size`) during settings/config resolution before opening sockets.
- **Backend selection:**
  - `memory` forces `InMemorySaver` and skips `PostgresPool` creation (when `postgres` is not explicitly injected), enabling zero-Postgres boot even when `DATABASE_URL` is exported.
  - `postgres` requires a valid non-placeholder `database.url`, raising `ValueError` on boot if absent.
  - `auto` selects Postgres when `database.url` is configured and `InMemorySaver` otherwise.
- **Secret hygiene (`AC-8`):** Provide a `redact_dsn()` helper that masks URL userinfo passwords plus `password=` and `sslpassword=` query parameters (`***`) before logging, error formatting, or `repr()` construction; `SecretStr` keeps credentials out of default model representations.

### Shared Postgres pool & migrations (`adapters/postgres/`, `app/migrate.py`)

- **`PostgresPool` (`adapters/postgres/pool.py`):**
  - Wraps `psycopg_pool.AsyncConnectionPool` constructed with `open=False` so creating the pool object or `Container` opens no sockets.
  - Passes `kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}` and explicit `min_size`, `max_size`, `timeout`, `max_idle`, `max_lifetime`, and `connect_timeout`.
  - Exposes `open()`, `close()`, `connection()`, `transaction()`, and `health_check()` (plus safe `repr()` showing only `redact_dsn()`).
  - Any multi-statement application SQL uses `async with pool.transaction() as conn:` (`async with conn.transaction():`).
- **Versioned SQL migrations (`adapters/postgres/migrations.py`, `adapters/postgres/sql/`):**
  - Discovers sorted `NNNN_*.sql` files from the packaged SQL directory and hashes each file with SHA-256.
  - Acquires a PostgreSQL session advisory lock (`pg_advisory_lock`) around the migration run and releases it in a `finally` block (`pg_advisory_unlock`) so concurrent API startups or CLI runs serialize cleanly.
  - Ensures `felops_schema_migrations (version INTEGER PRIMARY KEY, name TEXT NOT NULL, checksum TEXT NOT NULL, applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW())` exists.
  - Compares applied checksums against disk files and raises `MigrationChecksumError` if a previously applied migration changed.
  - Applies each pending SQL file inside its own explicit transaction (`conn.transaction()`), rolling back atomically on error before recording the version row.
  - Exposed via `uv run python -m felops.app.migrate` for CI/CD pre-deploy and repeatable startup execution (`AC-2`).

### Checkpointer & strict msgpack serialization (`adapters/postgres/checkpointer.py`, `orchestrator/graph.py`)

- **Observed installed `AsyncPostgresSaver` API (`langgraph-checkpoint-postgres==3.3.0`):**
  - Constructor: `AsyncPostgresSaver.__init__(self, conn: '_ainternal.Conn', pipe: 'AsyncPipeline | None' = None, serde: 'SerializerProtocol | None' = None) -> 'None'`
  - Setup method: `async def setup(self) -> None` (`(self) -> 'None'`)
  - Constructor notes verified from `.venv`: the first argument is named `conn` and accepts `AsyncConnectionPool` directly (raising `ValueError` only if `pipe` is also passed with a pool); `__init__` calls `asyncio.get_running_loop()`, so instantiating `AsyncPostgresSaver` must occur inside a running event loop (such as FastAPI `lifespan` or an `async` test/helper).
- **Checkpointer construction & strict msgpack (`AC-3`, `AC-4`, `AC-5`, `AC-6`):**
  - Construct `AsyncPostgresSaver(conn=pool.raw_pool, serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES))`.
  - Run `await checkpointer.setup()` idempotently on startup (when `setup_checkpointer_on_startup` is enabled) so LangGraph owns its checkpoint tables and `CREATE INDEX CONCURRENTLY` migrations (`MIGRATIONS[6..8]`).
  - Keep `thread_id = make_thread_id(workspace_id, conversation_id)` (`{workspace_id}:{conversation_id}`) on all graph calls (`AC-5`).
  - Verify full `AgentState` round-trip serialization (including `AgentConfig`, `RetrievedChunk`, `ProposedToolCall`, `ToolCall`, `Decision`, `Approval`, `TraceEvent`, `Plan`, `PlanStep`, and `STATE_TYPES` enums) with `LANGGRAPH_STRICT_MSGPACK=true`.

### Container wiring, lifespan order & layering (`app/container.py`, `api/main.py`, `pyproject.toml`)

```mermaid
flowchart TD
    S["Settings (DatabaseSettings)"] -->|"memory (no injected pool) or auto without URL"| M["InMemorySaver(STATE_TYPES)"]
    S -->|postgres or auto with URL| P["PostgresPool(open=False)"]
    P -->|lifespan startup| O["1. await pool.open()"]
    O --> MIG["2. await run_migrations(pool)"]
    MIG --> PG["3. AsyncPostgresSaver(conn=pool, serde=STATE_TYPES) + await setup()"]
    M --> G["build_graph(checkpointer=...)"]
    PG --> G
    G --> E["AsyncExitStack LIFO teardown:<br/>message_service.shutdown -> event_bus.close -> adapters -> pool.close"]
```

- **Lifespan ordering (`AC-1`):**
  - Register `postgres.close` onto `AsyncExitStack` **first**, before `catalog_source.close`, `connector.close`, `vector_store.close`, `embedding.close`, `knowledge_sources.close`, `event_bus.close`, and `message_service.shutdown`.
  - Because `AsyncExitStack` unwinds LIFO, `message_service.shutdown()` cancels and awaits every background graph task before the Postgres pool closes, eliminating in-flight pool-closed errors on shutdown.
  - Startup opens the pool, runs pending SQL migrations (when enabled), constructs `AsyncPostgresSaver` inside the active loop, runs `await checkpointer.setup()` (when enabled), and only then runs `sync_catalog_on_startup` and `yield`.
- **Layering enforcement (`AC-8`):**
  - `pyproject.toml` `import-linter` forbidden contracts block `psycopg`, `psycopg_pool`, and `langgraph_checkpoint_postgres` in `felops.services`, `felops.orchestrator`, `felops.domain`, `felops.ports`, and `felops.api` (`API does not import Postgres vendors`, 7 contracts total). `api/deps.py` keeps `PostgresPool` under `if TYPE_CHECKING:` and `app/container.py` defers Postgres adapter imports until Postgres is active.

## 4. Delivery roadmap

### Slice 1 — SDD docs, ADR-0008, dependency lock & import-linter contracts (`gamal/feature/3.1-postgres-checkpointer`)

- [x] **Done** · **Depends on:** None · **Satisfies:** `AC-8 (import-linter contracts)`
- **Scope:** Author Task `3.1` `brief.md`, `plan.md`, and `ADR-0008` (including M8 catalog deferral and PR `#135` alignment note); update `docs/adr/README.md`; pin `langgraph-checkpoint-postgres==3.3.0`, `psycopg[binary]==3.3.10`, and `psycopg-pool==3.3.4` in `pyproject.toml`; add Postgres forbidden-module rules to `import-linter`; lock/sync `uv.lock`; inspect installed `AsyncPostgresSaver` signatures from `.venv`.
- **Areas:** `docs/work/3.1-postgres-checkpointer/`, `docs/adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md`, `docs/adr/README.md`, `pyproject.toml`, `uv.lock`.
- **Verification:** `uv lock`, `uv sync --frozen --extra dev`, `uv run ruff check .`, `uv run lint-imports`, `uv run pytest -m "not live" -q`, `bash bin/check-agent-workflow.sh`.

### Slice 2 — Database settings, shared Postgres pool & migration runner (`gamal/feature/3.1-postgres-checkpointer`)

- [x] **Done** · **Depends on:** Slice 1 · **Satisfies:** `AC-1 (pool lifecycle)`, `AC-2`, `AC-7 (settings validation)`, `AC-8`
- **Scope:** Add `DatabaseSettings` (`url` with `DATABASE__URL` > `DATABASE_URL` precedence, `checkpointer_backend`, pool bounds, URL validation, `redact_dsn`) in `app/settings.py` and `config/default.yaml` / `.env.example`; implement `PostgresPool` (`open=False`, `autocommit=True`, `prepare_threshold=0`, `row_factory=dict_row`, redacted `repr()`) and `adapters/postgres/migrations.py` (`felops_schema_migrations`, advisory lock, SHA-256 `MigrationChecksumError`, per-file transaction + rollback); add `python -m felops.app.migrate` entrypoint.
- **Areas:** `src/felops/app/settings.py`, `src/felops/app/migrate.py`, `src/felops/adapters/postgres/`, `config/default.yaml`, `.env.example`, unit and Postgres integration tests.
- **Verification:** Unit tests for DSN precedence, invalid URL/pool bounds, and secret redaction; Postgres tests proving idempotent migrations, advisory lock serialization, `MigrationChecksumError` on modified SQL, and atomic rollback on faulty SQL; `uv run ruff check .`, `uv run lint-imports`.

### Slice 3 — Postgres checkpointer, container wiring & lifespan teardown (`gamal/feature/3.1-postgres-checkpointer`)

- [x] **Done** · **Depends on:** Slice 2 · **Satisfies:** `AC-1`, `AC-3`, `AC-7 (backend selector)`, `AC-8`
- **Scope:** Build `AsyncPostgresSaver` factory (`JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)`) in `adapters/postgres/checkpointer.py`; wire backend selection (`auto` | `postgres` | `memory`), upfront validation, lazy pool open, startup migrations/`setup()`, and LIFO `AsyncExitStack` teardown (`postgres.close` pushed first so `message_service.shutdown()` completes before pool close) in `app/container.py` and `api/main.py`.
- **Areas:** `src/felops/adapters/postgres/`, `src/felops/app/container.py`, `src/felops/api/main.py`, `tests/unit/api/test_container.py` and checkpointer/lifespan tests.
- **Verification:** Tests proving `auto`/`postgres`/`memory` backend selection, fail-fast on missing/placeholder `postgres` URL without opening sockets, LIFO shutdown ordering (pool stays open until `message_service.shutdown()` finishes), and `AsyncPostgresSaver.setup()` idempotency; `uv run ruff check .`, `uv run lint-imports`.

### Slice 4 — End-to-end Postgres restart, isolation & pause/resume tests + living docs (`gamal/feature/3.1-postgres-checkpointer`)

- [x] **Done** · **Depends on:** Slice 3 · **Satisfies:** `AC-3`, `AC-4`, `AC-5`, `AC-6`
- **Scope:** Verify full `AgentState` round-trip under `LANGGRAPH_STRICT_MSGPACK=true`, multi-turn restart durability across full pool/graph teardown and recreation (`agent_config` preserved on Turn 2 when omitted and replaced when updated), cross-workspace isolation on identical `conversation_id`, and `interrupt()` / `Command(resume=...)` pause/resume durability across restart against real `postgres:16`; update `docs/project-context.md`, `docs/tree.txt`, and `docs/work/3.1-postgres-checkpointer/` status to `Done`.
- **Areas:** Postgres integration tests (`tests/`), `docs/project-context.md`, `docs/tree.txt`, `docs/work/3.1-postgres-checkpointer/`.
- **Verification:** Real Postgres integration suite passes with `LANGGRAPH_STRICT_MSGPACK=true`, restart durability, `agent_config` semantics, workspace isolation, and `interrupt()`/`Command(resume=...)`; full offline `uv run pytest -m "not live"`, `uv run ruff check .`, `uv run lint-imports`, Compose config check, and `bash bin/check-agent-workflow.sh`.

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **PR `#135` driver divergence (`asyncpg` vs `psycopg`):** Recorded explicitly in [ADR-0008](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md); PR `#135` (Task `3.6`) must rebase onto the shared `psycopg` pool and migration runner rather than opening a second pool.
  - **`AsyncPostgresSaver.__init__` event loop requirement:** Verified that `AsyncPostgresSaver.__init__` calls `asyncio.get_running_loop()`; Slices 2–3 must instantiate `AsyncPostgresSaver` inside an active loop (such as `lifespan` or an async setup hook) rather than synchronous non-loop callers.
  - **Strict msgpack serialization drift:** Every custom type stored in `AgentState` must remain registered in `STATE_TYPES`; Slice 4 tests run with `LANGGRAPH_STRICT_MSGPACK=true` to catch omissions immediately.
  - **Pool closing before background tasks drain:** Mitigated by pushing `postgres.close` first on `AsyncExitStack` so LIFO unwind awaits `message_service.shutdown()` first, verified by teardown-order tests.
  - **Credential leakage in logs/exceptions/repr:** Mitigated by `SecretStr` on `DatabaseSettings.url` and `redact_dsn()` formatting across pool `repr()`, logs, and validation errors.
  - **M8 shared doc alignment:** Deferred catalog Postgres persistence is documented in `ADR-0008` and flagged for the Backend contract-sync PR so shared docs (`ai-service-contract.md` §1, `ai_system_design_and_architecture.md` §4.3) are updated jointly.
- **Deploy order:** Ensure `DATABASE__URL` (or `DATABASE_URL`) points at reachable Postgres → optionally run `uv run python -m felops.app.migrate` → deploy API container (`lifespan` opens pool, runs idempotent SQL migrations and `AsyncPostgresSaver.setup()`, then starts serving).
- **Rollback:** Set `DATABASE__CHECKPOINTER_BACKEND=memory` for an immediate config rollback to `InMemorySaver` (which also skips `PostgresPool` construction when `postgres` is not explicitly injected) without dropping data, or `git revert` the Slice PRs. Additive Postgres tables remain harmless if left in place; deleting Postgres volumes or tables requires explicit authorization.

## 6. Session notes

- **2026-12-12 (Slice 4 verification on `gamal/feature/3.1-postgres-checkpointer`):**
  - `uv run python -m felops.app.migrate` passed twice against live `postgres:16` (`applied=[1]` on first run, `applied=[]` idempotent on second run, `checkpointer_ready=True`).
  - `uv run pytest tests/integration/test_postgres_checkpointer_live.py -v` passed **6/6** live tests against real `postgres:16`, TEI (`BAAI/bge-m3`), Qdrant, and live LLM (`AC-1`–`AC-6`, including strict msgpack `AgentState` round-trip, cross-restart durability & `agent_config` V1/V2 semantics, workspace isolation, `interrupt()`/`Command(resume=...)` across restart, and full Container restart E2E). Note: top-level `StrEnum` channel `handoff` is inlined by `AsyncPostgresSaver` as JSONB string and rehydrated to `HandoffReason` by `AgentState.model_validate`.
  - Unreachable-Postgres skip check (`DATABASE__URL` on closed port, no `LLM__API_KEY`) skipped **6/6** live Postgres tests cleanly; `env -u LLM__API_KEY -u DATABASE_URL -u DATABASE__URL uv run pytest -q` passed **2183 passed, 51 skipped**; `uv run pytest -m "not live" -q` passed **2178 passed, 34 skipped, 22 deselected**.
  - `uv run ruff check .`, `uv run lint-imports` (`6 kept, 0 broken`), `docker compose -f docker/docker-compose.yml --env-file /dev/null config --quiet`, and `bash bin/check-agent-workflow.sh` all passed. Top-level brief/plan status remains `In Progress` pending Docker API restart verification and final review.
- **2026-12-13 (Deep-review fixes `H1`–`H5`, `M1`–`M4`, `L1`–`L3`, `L6`–`L7` on `gamal/feature/3.1-postgres-checkpointer`):**
  - Fixed per-source `DATABASE__URL > DATABASE_URL` precedence via `_DatabaseUrlPrioritySource` and overrode both `DATABASE_URL` and `DATABASE__URL` on Compose `api` (`H1`); guarded `PostgresPool.open()`/`close()` with `asyncio.Lock` and `BaseException` cleanup and moved `pool.open()` inside `try/finally` in `migrate.py` (`H2`, `M2`); preserved DSN `options=` in `_build_pool_options` and added `SET LOCAL statement_timeout = 0` inside each migration transaction (`H3`); added `autocommit` validation, leak-proof `conn.close()` on advisory unlock error/cancellation, and `MigrationError` context wrapping `psycopg.Error` (`H4`, `M4`); skipped `PostgresPool` construction when `checkpointer_backend="memory"` and `postgres is None` (`H5`); added `sslpassword=` redaction (`M1`); deferred Postgres imports in `app/container.py` and `api/deps.py` (`TYPE_CHECKING`) with the 7th `import-linter` contract `API does not import Postgres vendors` (`M3`); hardened `test_postgres_checkpointer_live.py` with cached fast TCP skip probe, lazy `.env` loading, prompt-level `agent_config` assertions, and dead helper cleanup (`L1`, `L2`, `L6`, `L7`); synced `ADR-0008`, `brief.md`, `plan.md`, `project-context.md`, and `tree.txt` (`L3`).
  - Verified: `uv run ruff check .`, `uv run lint-imports` (`7 kept, 0 broken`), `docker compose -f docker/docker-compose.yml --env-file /dev/null config --quiet`, `bash bin/check-agent-workflow.sh`; fast unreachable-Postgres skip (`6 skipped in 0.99s`); `uv run pytest -m "not live" -q` (`2190 passed, 34 skipped, 22 deselected`); `env -u LLM__API_KEY -u DATABASE_URL -u DATABASE__URL uv run pytest -q` (`2195 passed, 51 skipped`); `uv run python -m felops.app.migrate` (`applied=[], checkpointer_ready=True`); and `uv run pytest tests/integration/test_postgres_checkpointer_live.py -v` (`6 passed in 11.93s`).
