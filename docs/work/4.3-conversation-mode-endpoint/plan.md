# Implementation plan: Conversation mode endpoint (Task 4.3)

- **Status:** Done
- **Created:** 2026-12-20 · **Task:** 4.3 · **Brief:** [brief.md](brief.md) · **Issue:** [#46](https://github.com/FelOps-platform/felops-ai/issues/46)

## 1. Goal & key decisions

Expose `POST /workspaces/{workspace_id}/conversations/{conversation_id}/mode` as a thin, strictly validated FastAPI route over Task `4.2`'s `ConversationManagerPort`, mapping `InvalidModeTransitionError` to structured `409 Conflict` responses while preserving layer isolation, workspace scoping, and MVP one-way takeover guarantees.

- **Owning docs:** [Execution Plan Task 4.3](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [Design §7.1, §8.2](../../new_version/ai_system_design_and_architecture.md), [Contract §8](../../new_version/ai-service-contract.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0002](../../adr/ADR-0002-workspace-isolation.md), [ADR-0011](../../adr/ADR-0011-single-ai-message-store-and-conversation-control-plane.md).
- **Code blueprints:** `src/felops/api/routes/approvals.py`, `src/felops/api/routes/jobs.py`, `src/felops/api/schemas/approvals.py`, `src/felops/api/deps.py`, `tests/integration/test_conversations_live.py`.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Branch stacking | Fast-forward `gamalosama1/task-4.3` onto `gamal/feature/4.2-conversation-manager` (`ff7f89a`); after PR #172 and PR #174 merged into `dev`, merged `origin/dev` (`9f34759`) and retargeted PR #173 to `dev` | Task `4.3` depends directly on Task `4.2`'s `ConversationManagerPort` and `get_conversation_manager`; PR #173 is now ready for review and merge into `dev`. |
| Manual mode literal | `ManualConversationMode = Literal["active", "human_control", "closed"]` | Matches `MANUAL_CONVERSATION_MODES`; rejects internal `assistance_requested` state with `422`. |
| Strict request body | `ConfigDict(extra="forbid")` on `SetConversationModeRequest` | Rejects typos like `actor_id` or `updated_by` with `422` instead of silently persisting `mode_updated_by = NULL`. |
| Optional `actor` coercion | Reuse `coerce_domain_id` for non-`None` `actor` with `max_length=255` | Accepts `{mode}`-only and string/integer actors matching repo ID conventions while rejecting booleans, blanks, floats, collections, and oversized strings. |
| Structured `409` detail | `{"code": "invalid_mode_transition", "current_mode": ..., "requested_mode": ...}` | Gives the Backend deterministic, machine-readable state context on disallowed one-way MVP transitions. |
| Contract doc untouched | No edits to `docs/new_version/ai-service-contract.md` | Task `4.2` commit `ff7f89a` already aligned §1, §5.2, and §8 with MVP one-way takeover and optional `actor`. |
| No Postgres imports in `api/` | Route imports only `api/deps.py`, `api/schemas/conversations.py`, `ports/conversations.py`, and `domain/` | Preserves `import-linter` contract 7 (`API does not import Postgres vendors`). |

## 2. Contracts & pre-deploy prerequisites

### Endpoints

- **Auth & scope:** `Authorization: Bearer <AUTH__BACKEND_IDENTITY_TOKEN>` via `get_workspace_context` on `/workspaces/{workspace_id}/...` (`401` on invalid/missing token, `500` if token unset, `400` on invalid `workspace_id` or blank `conversation_id`).

| Method & Path | Contract § | Success | Errors |
| --- | --- | --- | --- |
| `POST /workspaces/{workspace_id}/conversations/{conversation_id}/mode` | §8 | `200` with `SetConversationModeResponse` | `400`, `401`, `409`, `422`, `500` |

### New payload & error contracts

| Endpoint | Input fields & bounds | Response / Error details |
| --- | --- | --- |
| `POST /workspaces/{workspace_id}/conversations/{conversation_id}/mode` | `mode` required (`active \| human_control \| closed`); `actor` optional (`str \| int`, non-blank, max 255 chars, no `bool`); extra fields forbidden | `200`: `conversation_id`, `mode`, `mode_updated_by`, `mode_updated_at`. `409`: `detail` with `code: "invalid_mode_transition"`, `current_mode`, `requested_mode`. |

- **Backend coordination note:** Confirm Backend callers read `200` response metadata and handle `409 invalid_mode_transition` on one-way MVP reversals.

### Dependencies & pre-deploy

- **New packages:** None.
- **Pre-deploy:** Requires Task `4.2`'s additive `0005_conversations.sql` migration (already stacked on this branch). No new `.env` keys or Compose changes.

## 3. Technical design & invariants

### Request validation & error boundary

- **Schemas (`src/felops/api/schemas/conversations.py`):** `ManualConversationMode`, `OptionalActorId`, `SetConversationModeRequest` (`extra="forbid"`), and `SetConversationModeResponse`.
- **Path & workspace normalization:** `get_workspace_context` validates `workspace_id` (non-blank, no `:`) and bearer auth; `clean_path_id(conversation_id, "conversation_id")` rejects blank IDs with `400`.
- **Thin adapter (`src/felops/api/routes/conversations.py`):** Delegates directly to `conversation_manager.set_mode(workspace, clean_conversation_id, ConversationMode(body.mode), actor=body.actor)` with zero business logic duplicated in the route.
- **Logging:** Logs sanitized `INFO` (`workspace_id`, `conversation_id`, `mode`, `has_actor`) on success and `WARNING` (`workspace_id`, `conversation_id`, `current_mode`, `requested_mode`) on `409`; never logs bearer tokens or raw headers.

### Lifecycle & concurrency semantics

- **Idempotency:** Self-transitions (`active → active`, `human_control → human_control`, `closed → closed`) return `200` with updated metadata.
- **Missing thread creation:** Calling `POST .../mode` before any message arrives atomically creates the thread in the requested mode (`active_sub_agent_id = "customer_support"`, `audience = "external"`) and returns `200`.
- **Concurrency & isolation:** Transaction-scoped advisory locking (`conv:{workspace_id}:{conversation_id}`) and workspace scoping live in `PostgresConversationRepository` / `InMemoryConversationRepository` from Task `4.2`.

## 4. Delivery roadmap

### Slice 1 — Request/response schemas & unit tests (`gamalosama1/task-4.3`)

- [x] **Done** · **Depends on:** None · **Satisfies:** `AC-2`
- **Scope:** Add `src/felops/api/schemas/conversations.py` and `tests/unit/api/test_conversation_schemas.py` covering manual modes, rejecting `assistance_requested`/unknown modes, optional/coerced/bounded `actor`, `bool`/blank/float/collection rejection, `extra="forbid"`, and response serialization.
- **Areas:** `src/felops/api/schemas/conversations.py`, `tests/unit/api/test_conversation_schemas.py`.
- **Verification:** `uv run ruff check . && uv run lint-imports && uv run pytest tests/unit/api/test_conversation_schemas.py -v`.
- **Worker tier:** `codex` (simple).
- **Session notes:** Codex implemented `src/felops/api/schemas/conversations.py` (`ManualConversationMode`, `OptionalActorId`, `SetConversationModeRequest`, `SetConversationModeResponse`) and 25 unit tests in `tests/unit/api/test_conversation_schemas.py` (including `10**255` integer length check). Coordinator review passed with zero defects (`ruff` clean, `lint-imports` 7/7 kept — 188 files, 982 deps, `25 passed in 0.03s`).

### Slice 2 — Route, router mount & API unit tests (`gamalosama1/task-4.3`)

- [x] **Done** · **Depends on:** Slice 1 · **Satisfies:** `AC-1`, `AC-2`, `AC-3`, `AC-4`, `AC-5 (partial)`, `AC-7`
- **Scope:** Add `src/felops/api/routes/conversations.py`, mount `conversations_router` in `src/felops/api/main.py`, and add `tests/unit/api/test_conversations.py` covering auth (`401`/`500`), path/workspace validation (`400`), payload validation (`422`), valid transitions/self-transitions/missing-thread creation/dismiss (`200`), one-way reversals (`409` structured detail), workspace isolation, import isolation, and sanitized logging.
- **Areas:** `src/felops/api/routes/conversations.py`, `src/felops/api/main.py`, `tests/unit/api/test_conversations.py`.
- **Verification:** `uv run ruff check . && uv run lint-imports && uv run pytest tests/unit/api/test_conversations.py tests/unit/api/test_conversation_schemas.py tests/unit/api/test_deps_conversation_manager.py -v`.
- **Worker tier:** `opencode` (moderate).
- **Session notes:** OpenCode added `src/felops/api/routes/conversations.py`, mounted `conversations_router` in `src/felops/api/main.py`, and added 32 tests in `tests/unit/api/test_conversations.py`. Coordinator review passed with zero defects (`ruff` clean, `lint-imports` 7/7 kept — 189 files, 992 deps, `63 passed in 3.88s`).

### Slice 3 — Live & online E2E integration suite (`gamalosama1/task-4.3`)

- [x] **Done** · **Depends on:** Slice 2 · **Satisfies:** `AC-5`, `AC-6`
- **Scope:** Add `tests/integration/test_conversation_mode_endpoint_live.py` covering live Postgres 16 mode matrix + concurrency + restart durability, live DeepSeek + Mock Backend online E2E HTTP takeover/dismiss/pre-emptive/closed flows, and live post-approval HTTP takeover suppression. Verify against live Docker stack (reusing existing TEI BGE-M3 volume) and live HTTP smoke script, then update `docs/project-context.md`.
- **Areas:** `tests/integration/test_conversation_mode_endpoint_live.py`, `docs/project-context.md`.
- **Verification:** Live `pytest tests/integration/test_conversation_mode_endpoint_live.py -v -s`, live `tests/integration/test_conversations_live.py -v -s`, live `uvicorn` HTTP smoke check, plus full offline CI gates.
- **Worker tier:** `antigravity` (heavy/complex) + coordinator live verification.
- **Session notes:** Antigravity implemented all 3 live tests in `tests/integration/test_conversation_mode_endpoint_live.py` (`ruff` clean, `lint-imports` 7/7 kept, 3 tests collected, zero hardcoded `.env` paths). Coordinator verified live against isolated Postgres 16 DB `felops_task43_live` + live DeepSeek (`test_conversation_mode_endpoint_live.py` 3/3 + `test_conversations_live.py` 3/3 = **6 passed in 20.09s**), and ran a real `uvicorn` HTTP smoke test against live Postgres 16, Qdrant, existing TEI BGE-M3 (`felops_teidata`, zero redownload), Mock Backend, and DeepSeek — all checks passed in `12s` (KB ingestion `ready`, Turn 1 grounded AED 25 reply, Turn 2 `handoff.requested`, HTTP dismiss `active` with `actor=null`, Turn 3 resumed AED 45 reply, HTTP `human_control` with `actor=omar_farouk`, Turn 4 silent `sse_events=0` + `job.completed` webhook, `409` on `human_control → active`, `422` on `assistance_requested`, `closed` `200` with `actor=null` + `409` on `human_control`/`active`, sanitized logs, `204` cleanup, temporary DB dropped).

### Fresh-eyes review & resolution

An independent read-only `antigravity` reviewer audited `git diff gamal/feature/4.2-conversation-manager...HEAD` across all 9 changed files and returned `Changes requested` (`0 P0`, `0 P1`, `3 P2`, `4 Nits`). All material findings were delegated back to the original workers, fixed, and re-verified live and offline:

- **P2 #1 (CRLF log injection in `src/felops/api/routes/conversations.py`):** Added `_sanitize_log_value` to escape ASCII control characters (`\x00`–`\x1f`, `\x7f`) on `workspace_id` and `conversation_id` in both `logger.info` and `logger.warning` (`opencode`).
- **P2 #2 (NUL/control characters in `OptionalActorId`):** Rejected ASCII control characters (including `\x00`, `\n`, `\r`) in `_coerce_optional_actor` (`src/felops/api/schemas/conversations.py`) so invalid actors return `422` instead of causing Postgres `DataError` `500`, and added negative tests in `tests/unit/api/test_conversation_schemas.py` (`codex`, `28 passed`).
- **P2 #3 (Unit test coverage & env isolation in `tests/unit/api/test_conversations.py`):** Added assertions that raw actor values never appear in logs, CRLF log-injection tests on `200` and `409`, auth precedence tests (`401`/`500` over `422`/`400`), trimmed/oversized path ID tests, unchanged `mode_updated_by`/`mode_updated_at` assertions on `409`, NUL-actor `422`, and `BACKEND__`/`EMBEDDING__`/`VECTOR__`/`LLM__` env isolation in `_isolate_database_env` (`opencode`, `42 passed`).
- **Nit #1 (Pre-auth malformed JSON):** Intentionally left matching `routes/messages.py` and `routes/approvals.py` FastAPI body-parameter conventions; valid JSON with invalid schema still enforces `401`/`500` before `422`/`400`.
- **Nit #2 & #3 (Live suite cleanup in `tests/integration/test_conversation_mode_endpoint_live.py`):** Removed unused `events_router` import/mount and wrapped the adapter-closing loop in `try/finally` so `container.postgres.close()` always runs (`antigravity`; live suite re-run passed **3/3 in 15.53s** against fresh `felops_task43_live`).
- **Nit #4 (SDD doc polish):** Marked `brief.md` and `plan.md` `Done`, removed stale `"POST .../mode belongs to Task 4.3"` phrasing in `docs/project-context.md`, and updated the Execution Plan progress heading date to `20 December 2026`.

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **Silent `actor` drop on typo (`actor_id`):** Mitigated by `ConfigDict(extra="forbid")` returning `422`.
  - **Boolean accepted as integer `actor`:** Mitigated by reusing `coerce_domain_id`, which explicitly rejects `bool`.
  - **Internal mode exposed externally:** Mitigated by restricting `ManualConversationMode` to `active`, `human_control`, and `closed`.
  - **Indirect Postgres import in `api/`:** Mitigated by importing only `ports/conversations.py` and `domain/` and verifying `lint-imports` on every slice.
  - **Stacked PR drift before #172 merges:** PR targets `gamal/feature/4.2-conversation-manager`; retarget to `dev` and re-check after #172 merges.
- **Deploy order:** Deploy after Task `4.2` (`0005_conversations.sql`). No extra migrations, env vars, or Compose changes.
- **Rollback:** Clean `git revert` of Task `4.3` commits (removes only the HTTP endpoint without touching Postgres tables).
