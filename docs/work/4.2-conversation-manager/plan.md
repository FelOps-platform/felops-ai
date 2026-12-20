# Implementation plan: Conversation Manager (Task 4.2)

- **Status:** Done
- **Created:** 2026-12-20 · **Task:** 4.2 · **Brief:** [brief.md](brief.md) · **Issue:** [#45](https://github.com/FelOps-platform/felops-ai/issues/45)

## 1. Goal & key decisions

Introduce the durable, workspace-scoped Conversation Manager (`Thread`, `ConversationMode`, repositories, service, orchestrator/router/guardrails/responder/`MessageService`/container integration, and API DI accessor) so `human_control` and `closed` modes strictly silence the AI while retaining inbound cognitive history in the LangGraph checkpoint for context, `assistance_requested` never regresses human takeover, and `active_sub_agent_id` stays pinned to `"customer_support"` in V1.

- **Owning docs:** [Execution Plan Task 4.2](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [Design §4, §4.2, §5, §6.2–§6.5, §8.2](../../new_version/ai_system_design_and_architecture.md), [Contract §3.1, §8, §9](../../new_version/ai-service-contract.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0002](../../adr/ADR-0002-workspace-isolation.md), [ADR-0008](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md).
- **Code blueprints:** `src/felops/domain/job.py`, `src/felops/ports/jobs.py`, `src/felops/adapters/postgres/jobs.py`, `src/felops/adapters/postgres/sql/0002_jobs.sql`, `src/felops/services/jobs.py`, `src/felops/services/message_service.py`, `src/felops/orchestrator/nodes/router.py`, `src/felops/orchestrator/nodes/guardrails.py`.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Separate conversation tables | Additive `0005_conversations.sql` (`conversations`, `conversation_jobs`) | Separates durable mode/thread metadata and job bindings from volatile LangGraph turn state, Backend-owned transcripts, and `jobs` lifecycle. |
| Single AI-side message store | Intentionally omit `conversation_messages` and `message_count`; `felops-backend` owns the user-facing `messages` table and LangGraph `checkpoints` is the sole AI cognitive message store | Avoids a duplicate transcript store and keeps history in the checkpointer the LLM already reads. |
| Advisory lock namespace | Use `conv:{workspace_id}:{conversation_id}` prefix for transaction-scoped advisory locks | Avoids colliding or deadlocking with `jobs.py`'s `{workspace_id}:{conversation_id}` advisory lock key. |
| Forward-only MVP transition guard | `ALLOWED_MODE_TRANSITIONS` + conditional `expected_modes` on `set_mode` + optional `actor: str \| None = None` | Aligns with Backend contract §8 MVP: `human_control → {human_control, closed}`, `closed → {closed}`, `{mode}`-only calls accepted, and `request_assistance()` passes `expected_modes={ACTIVE}` so a late AI handoff never overwrites takeover/closure. |
| Silent mode bypass in guardrails | `guardrails_in` skips `block_predicate` when effective mode is `human_control` or `closed` | Prevents emitting a refusal `AIMessage` during silent takeover/closure; `router` exits directly to `END`. |
| Authoritative live mode read | `make_guardrails_in_node`, `make_router_node`, `make_responder_node`, and `run_graph_job` read live mode from `ConversationManager` | Catches a mode switch that happens between `submit_message` returning `202` and graph node execution or reply delivery. |
| Atomic post-create job binding | Run `jobs.create()` then one `conversation_manager.bind_job(...)` call in `submit_message()` | Duplicate `Idempotency-Key` and `409 ConversationBusy` never create threads or bindings; one atomic call resolves thread mode / `active_sub_agent_id` and binds the job. |
| Cognitive message persistence | Keep inbound `HumanMessage` and assistant `AIMessage` in the LangGraph checkpoint; `run_graph_job` checks live silent mode on `MESSAGE_FINAL` without writing to a duplicate messages table | Single source of truth for AI context; takeover suppresses replies without extra transcript writes. |
| V1 sub-agent pinning | Enforce `active_sub_agent_id == DEFAULT_SUB_AGENT_ID` (`"customer_support"`) in `Thread` and repository | Keeps the Task `10.2` seam ready while failing closed on unsupported sub-agents in V1. |
| HTTP route deferred | Expose `get_conversation_manager` in `api/deps.py` only; omit `POST .../mode` route | Keeps Task `4.2` cleanly scoped ahead of Task `4.3` ([Issue #46](https://github.com/FelOps-platform/felops-ai/issues/46)). |
| Lazy Postgres exports | Export `PostgresConversationRepository` lazily in `adapters/postgres/__init__.py` | Preserves all 7 `import-linter` contracts and keeps `psycopg` off API/service import paths. |

## 2. Contracts & pre-deploy prerequisites

### Internal interfaces

No HTTP routes are added in Task `4.2` (`POST /workspaces/{workspace_id}/conversations/{id}/mode` is Task `4.3`). No changes to `docs/new_version/ai-service-contract.md` are required.

| Interface | Key methods | Guarantees |
| --- | --- | --- |
| `ConversationRepository` (`ports/conversations.py`) | `get_thread`, `ensure_thread`, `set_mode`, `bind_job`, `get_thread_by_job` | Workspace-scoped, atomic transitions with `expected_modes`, idempotent job binding, deep-copy isolation. |
| `ConversationManagerPort` (`ports/conversations.py`) | `get_thread`, `get_or_create_thread`, `set_mode`, `request_assistance`, `bind_job`, `get_thread_for_job` | Enforces V1 `active_sub_agent_id` constant, non-blank inputs, and race-safe `request_assistance`. |
| `get_conversation_manager` (`api/deps.py`) | FastAPI DI dependency | Returns container's `ConversationManagerPort` without importing Postgres vendors. |

### Dependencies & pre-deploy

- **New packages:** None.
- **Pre-deploy:** Additive SQL migration `0005_conversations.sql` (applied automatically when `run_migrations_on_startup` is enabled or via `python -m felops.app.migrate`). No new `.env` keys or Compose changes.

## 3. Technical design & invariants

### Data, workspace scope & storage

- **Tables (`src/felops/adapters/postgres/sql/0005_conversations.sql`):**
  - `conversations` keyed by `(workspace_id, conversation_id)` with `agent_id`, `active_sub_agent_id` (`'customer_support'`), `audience` (`'external'`), `mode` (`active | assistance_requested | human_control | closed`), `mode_updated_by`, `mode_updated_at`, `last_job_id`, `created_at`, `updated_at` (no `message_count`).
  - `conversation_jobs` keyed by `(workspace_id, job_id)` with FK cascade to `conversations` and index `conversation_jobs_thread_idx` on `(workspace_id, conversation_id, created_at)`.
  - `conversation_messages` is intentionally omitted (dropped in the Slice 2 refactor): `felops-backend` owns the user-facing `messages` transcript and LangGraph `checkpoints` is the sole AI-side cognitive message store.
- **Workspace scope:** Every query, lock key (`conv:{workspace_id}:{conversation_id}`), and repository method requires `WorkspaceContext`.
- **Serialization:** Add `ConversationMode` to `STATE_TYPES` in `src/felops/domain/state.py` while keeping `AgentState.conversation_mode` literal-compatible with existing checkpoints.

### Mode state machine & runtime integration

- **Allowed transitions (one-way MVP, Backend contract §8):** `active → {active, assistance_requested, human_control, closed}`, `assistance_requested → {assistance_requested, active, human_control, closed}`, `human_control → {human_control, closed}`, `closed → {closed}`. `actor` is optional (`None` allowed for `{mode}`-only Backend callers; blank strings rejected).
- **Silent turn path:** `guardrails_in` resets transient state, refreshes live mode when `conversation_manager` is wired, skips `block_predicate` for `human_control` and `closed`, and hands off to `router`, which routes both silent modes to `END`. `make_responder_node` and `run_graph_job` also re-read live mode before emitting replies so mid-flight and post-approval takeovers stay silent. No `AIMessage`, `message.delta`, `message.final`, LLM, retrieval, or tool call occurs; `job.completed` (`status="done"`) webhook still fires.
- **Handoff path:** `responder` sets `conversation_mode = "assistance_requested"` when transitioning from `active` on a handoff; `run_graph_job` calls `request_assistance()` fail-soft before publishing `handoff.requested` to `EventBus` so durable state leads the SSE event without overwriting `human_control` or `closed`.
- **Message persistence path:** `MessageService.submit_message()` binds the job and resolves thread mode / `active_sub_agent_id` in one atomic `conversation_manager.bind_job(...)` call before spawning `run_graph_job()`. Inbound `HumanMessage`s and assistant `AIMessage`s live only in the LangGraph Postgres checkpoint; `run_graph_job` checks the live silent mode on `MESSAGE_FINAL` (suppressing customer-facing output) without writing to any duplicate messages table.

## 4. Delivery roadmap

### Slice 1 — Domain, ports, service & in-memory repository (`gamal/feature/4.2-conversation-manager`)

- [x] **Done** · **Depends on:** None · **Satisfies:** `AC-1`, `AC-2 (partial)`
- **Scope:** Add `domain/conversation.py`, register `ConversationMode` in `domain/state.py`, add `ports/conversations.py`, implement `InMemoryConversationRepository` and `ConversationManager` in `services/conversation_manager.py`, add shared contract suite `tests/fakes/conversation_contract.py`, and add domain/service unit tests.
- **Areas:** `src/felops/domain/conversation.py`, `src/felops/domain/state.py`, `src/felops/ports/conversations.py`, `src/felops/services/conversation_manager.py`, `tests/fakes/conversation_contract.py`, `tests/unit/domain/test_conversation.py`, `tests/unit/services/test_conversation_manager.py`.
- **Verification:** `uv run ruff check .`, `uv run lint-imports`, `uv run pytest tests/unit/domain/test_conversation.py tests/unit/services/test_conversation_manager.py -v`.
- **Worker tier:** `opencode` (moderate).
- **Session notes:** OpenCode implemented domain/ports/service/in-memory repo and shared contract tests (also updating the `STATE_TYPES` length check in `tests/unit/domain/test_state.py` from 14 to 15 and ensuring failed job-binding conflicts create no orphan thread). Coordinator review caught a misleading `ALLOWED_MODE_TRANSITIONS` comment (and clarified `MANUAL_CONVERSATION_MODES`), missing non-blank validators on `Thread.mode_updated_by` and `Thread.last_job_id`, and `created_at > updated_at` microsecond ordering on missing-thread creation. Returned to the same worker; all 3 fixes were applied and verified (`ruff` clean, `lint-imports` 7/7 kept, `167 passed in 0.34s`).

### Slice 2 — Postgres schema `0005_conversations.sql` & `PostgresConversationRepository` (`gamal/feature/4.2-conversation-manager`)

- [x] **Done** · **Depends on:** Slice 1 · **Satisfies:** `AC-2`, `AC-8 (partial)`
- **Scope:** Add `0005_conversations.sql`, implement `PostgresConversationRepository` with transactional advisory locks and full in-memory parity, export lazily from `adapters/postgres/__init__.py`, and add unit tests covering migration discovery, lazy imports, and SQL/validation behavior.
- **Areas:** `src/felops/adapters/postgres/sql/0005_conversations.sql`, `src/felops/adapters/postgres/conversations.py`, `src/felops/adapters/postgres/__init__.py`, `tests/unit/adapters/test_postgres_conversations.py`.
- **Verification:** `uv run ruff check .`, `uv run lint-imports`, `uv run pytest tests/unit/adapters/test_postgres_conversations.py tests/unit/adapters/test_postgres_migrations.py -v`.
- **Worker tier:** `antigravity` (heavy/complex).
- **Session notes:** Antigravity implemented `0005_conversations.sql`, `PostgresConversationRepository` (with `conv:`-prefixed advisory locks, conflict checks before thread creation, and atomic rollback on concurrent job-binding mismatch), lazy `__getattr__` export, and offline unit tests. Coordinator review passed with zero defects (`ruff` clean, `lint-imports` 7/7 kept, `16 passed in 0.56s`).

### Slice 2 refactor — single AI-side message store (`gamal/feature/4.2-conversation-manager`)

- [x] **Done** · **Depends on:** Slice 2 · **Satisfies:** `AC-2`, `AC-3`, `AC-7`
- **Scope:** Drop `conversation_messages` and `conversations.message_count` from `0005_conversations.sql` and all repository/service/test surfaces, leaving only `conversations` and `conversation_jobs` (+ `conversation_jobs_thread_idx`). `felops-backend` owns the user-facing `messages` transcript and LangGraph `checkpoints` is the sole AI cognitive message store.
- **Areas:** `src/felops/adapters/postgres/sql/0005_conversations.sql`, `src/felops/domain/conversation.py`, `src/felops/ports/conversations.py`, `src/felops/adapters/postgres/conversations.py`, `src/felops/services/conversation_manager.py`, `src/felops/services/message_service.py`, `tests/integration/test_conversations_live.py`.
- **Session notes:** `MessageService.submit_message()` binds the job and resolves thread mode / `active_sub_agent_id` in one atomic `conversation_manager.bind_job(...)` call. `run_graph_job` checks live silent mode on `MESSAGE_FINAL` without writing to a duplicate messages table. Live integration checks assert `conversation_messages` and `message_count` are absent and rely on Postgres `AsyncPostgresSaver` checkpoints for cognitive history.

### Slice 3 — Orchestrator, `MessageService` & `Container` wiring (`gamal/feature/4.2-conversation-manager`)

- [x] **Done** · **Depends on:** Slice 2 · **Satisfies:** `AC-3`, `AC-4`, `AC-5`, `AC-6`, `AC-7`
- **Scope:** Wire `conversation_manager` through `guardrails_in`, `make_router_node`, `responder`, `build_graph`, `run_graph_job`, `MessageService`, and `Container`. Add/expand unit tests covering silent takeover/closed bypass, live mode refresh, context preservation, handoff persistence before SSE publish, idempotency/409 protection, and job bindings.
- **Areas:** `src/felops/orchestrator/nodes/guardrails.py`, `src/felops/orchestrator/nodes/router.py`, `src/felops/orchestrator/nodes/__init__.py`, `src/felops/orchestrator/nodes/responder.py`, `src/felops/orchestrator/graph.py`, `src/felops/services/message_service.py`, `src/felops/app/container.py`, `tests/unit/orchestrator/`, `tests/unit/services/test_message_service.py`.
- **Verification:** `uv run ruff check .`, `uv run lint-imports`, `uv run pytest -m "not live"`.
- **Worker tier:** `antigravity` (heavy/complex).
- **Session notes:** Antigravity wired `ConversationManagerPort` across `guardrails_in`, `make_router_node`, `responder`, `build_graph`, `run_graph_job`, `MessageService`, and `Container` (with lazy `PostgresConversationRepository` import). Coordinator review verified silent bypass in `human_control`/`closed`, live mode and `sub_agent_id` refresh, persist-before-publish handoff, live silent-mode checking and SSE/webhook flushing, idempotency/409 safety, and fail-soft error handling (`ruff` clean, `lint-imports` 7/7 kept, `372` targeted tests and `2939` offline tests passed).

### Slice 4 — API DI accessor & container/deps unit tests (`gamal/feature/4.2-conversation-manager`)

- [x] **Done** · **Depends on:** Slice 3 · **Satisfies:** `AC-8 (partial)`
- **Scope:** Add `get_conversation_manager` to `api/deps.py` without importing Postgres vendors, and add unit tests for `deps.py` and `Container` wiring.
- **Areas:** `src/felops/api/deps.py`, `tests/unit/api/test_deps_conversation_manager.py`, `tests/unit/app/test_container_conversation_manager.py`.
- **Verification:** `uv run ruff check .`, `uv run lint-imports`, `uv run pytest -m "not live"`.
- **Worker tier:** `codex` (simple).
- **Session notes:** Codex added `get_conversation_manager` in `api/deps.py`, failure/import-isolation tests in `tests/unit/api/test_deps_conversation_manager.py`, and container wiring tests (default, injected repo, injected manager, fake Postgres pool) in `tests/unit/app/test_container_conversation_manager.py`. Coordinator review passed cleanly (`ruff` clean, `lint-imports` 7/7 kept, `24 passed in 2.01s`).

### Slice 5 — Live & online E2E integration suite & Docker stack verification (`gamal/feature/4.2-conversation-manager`)

- [x] **Done** · **Depends on:** Slice 4 · **Satisfies:** `AC-8`, `AC-9`
- **Scope:** Add `tests/integration/test_conversations_live.py` covering live Postgres 16 contract + restart durability, live DeepSeek takeover silence + context-preserving resume + MockBackend webhooks, and live handoff/race/closed/isolation behavior. Boot local Docker stack reusing existing `felops_teidata` volume (no BGE-M3 redownload), run live suite + live HTTP/Qdrant/TEI smoke checks, run all offline gates, and update `docs/project-context.md`.
- **Areas:** `tests/integration/test_conversations_live.py`, `docs/project-context.md`.
- **Verification:** Live `pytest tests/integration/test_conversations_live.py -v -s`, live stack smoke check against `http://localhost:8000`, plus all CI checks.
- **Worker tier:** `opencode` (moderate) + coordinator live verification.
- **Session notes:** OpenCode created `tests/integration/test_conversations_live.py`; coordinator review caught `repo_1.set_mode(...)` tuple unpacking, strengthened Turn 3 takeover tool-suppression (`lookup_order` enabled), and added a Turn 1 `get_thread_for_job` assertion — all 3 fixed by the same worker. After the Slice 2 lean-schema refactor and Backend §8 3-point MVP alignment (one-way `human_control`/`closed`, optional `actor`), live verification ran against isolated Postgres 16 DB `felops_task42_v2` (leaving `felops` untouched) + live TEI BGE-M3 (`felops_teidata` reused, zero redownload) + Qdrant + Mock Backend + DeepSeek: `tests/integration/test_conversations_live.py` passed **3/3 in 9.52s** (asserting `conversation_messages` and `message_count` absent, `actor=None` persistence, and one-way terminal rejections), live HTTP smoke check (`live_smoke_4_2_v3.py`) passed 100% (Turn 1 grounded AED 25, Turn 2 `handoff.requested` → `assistance_requested`, Turn 3 dismissed → `active` with `actor=None`, Turn 4 stray `human_control` silent with `sse_events=0` + `job.completed` webhook, live Postgres rejection of `human_control → active` and `closed → active/human_control`, cleanup `204`), and offline CI gates all passed (`ruff`, `lint-imports` 7/7 — `187` files, `976` dependencies, Compose config check, `check-agent-workflow.sh`, `pytest -m "not live"`: `2944 passed, 34 skipped, 53 deselected`).

### Fresh-eyes review & resolution

An independent read-only Antigravity reviewer audited the full `origin/dev...HEAD` diff and returned `Changes requested` (`2 P1`, `5 P2`, `4 Nits`), with zero `P0` blockers. All findings were resolved on `gamal/feature/4.2-conversation-manager` and re-verified live and offline:

- **P1 #1 (`submit_message` cancellation safety):** Replaced `except Exception:` with `except BaseException:` around the post-`jobs.create()` setup block in `src/felops/services/message_service.py` and delegated cleanup to shielded `_fail_unstarted_job` so `asyncio.CancelledError` never leaves a job wedged in `queued` (`409`).
- **P1 #2 (In-flight and post-approval takeover silence):** Added live `conversation_manager` mode checks to `make_responder_node` (`responder.py`), wired through `build_graph` (`graph.py`), and added live silent-mode suppression in `run_graph_job()` (`message_service.py`) so mid-flight and `resume_approval` runs in `human_control` or `closed` suppress `AIMessage`, `message.delta`, `message.final`, and `handoff.requested` while settling `approval.resolved` and `job.completed`.
- **P2 #1 (Hardcoded `.env` path):** Removed the developer-local fallback path from `tests/integration/test_conversations_live.py` so only `ROOT / ".env"` is read.
- **P2 #2 (Redundant `bind_job` in `submit_message`):** Removed the middle `bind_job` call so the single atomic `bind_job(...)` call (originally folded into `append`) binds and resolves the thread in one transaction/lock.
- **P2 #3 (`resume_approval` binding order):** Moved `bind_job` to run after `paused_job` finalization and before `start_event.set()` so aborted resumes never overwrite `last_job_id`.
- **P2 #4 (Incremental `_flush_buffered` drain + `elif` follow-up):** Drained `buffered_approval_events` incrementally to prevent duplicate `approval.required` events on mid-flush cancellation; full offline suite caught a double-send retry regression on hanging senders when `elif` had been widened to `if` (`test_cancellation_approval_flush_is_bounded_when_sender_hangs`), which was fixed back to `elif` (`103/103` passing).
- **P2 #5 (In-memory validation parity & lock eviction):** Validated inputs up front before acquiring locks or creating threads in `InMemoryConversationRepository`, added ref-counted lock eviction, and mirrored validation checks in `PostgresConversationRepository` (the append path this originally guarded was later removed by the Slice 2 refactor).
- **Nits #1–#4:** Added a fail-closed `build_graph(conversation_manager=...)` error-propagation test, removed the unreachable missing-thread `validate_mode_transition(ACTIVE, target)` guard in both repositories, changed the `conversations.py` advisory lock hash seed from `0` to `42`, and updated `brief.md`, `plan.md`, and `docs/project-context.md` status/wording.

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **Advisory lock deadlock with `jobs.py`:** Use a distinct `conv:` prefix in `PostgresConversationRepository` and never hold a job lock while acquiring a conversation lock inside SQL transactions.
  - **Takeover race between `202` return and node execution:** Refresh live mode in `run_graph_job`, `guardrails_in`, and `make_router_node`.
  - **Late `handoff.requested` overwriting `human_control`:** Guard `request_assistance()` with `expected_modes={ConversationMode.ACTIVE}` inside the locked transaction.
  - **Guardrails emitting refusal during takeover/closed:** Skip `block_predicate` for silent modes so `router → END` stays completely silent.
  - **Duplicate/orphan threads or job bindings on `409` or repeated `Idempotency-Key`:** Bind jobs only after `jobs.create()` returns `created=True`.
- **Deploy order:** Apply additive `0005_conversations.sql` migration, then deploy service code. No Backend contract update or package changes required.
- **Rollback:** Revert service commits while leaving the additive tables in place; never drop conversation tables or delete volumes.
