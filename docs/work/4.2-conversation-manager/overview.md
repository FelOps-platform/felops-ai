# Task 4.2 — Conversation Manager: Architecture, Orchestration & Verification Overview

- **Execution Plan Task:** `4.2` ([Issue #45](https://github.com/FelOps-platform/felops-ai/issues/45))
- **Branch:** `gamalosama1/task-4.2` (stacked cleanly for merge after Task `4.1`)
- **Spec-Driven Docs:** [brief.md](brief.md) · [plan.md](plan.md) · [project-context.md](../../project-context.md)
- **Scope Boundary:** Owns durable conversation state, modes, cognitive history in LangGraph checkpoints, job-to-thread correlation, V1 sub-agent pinning, runtime takeover silence, and the API DI accessor. `felops-backend` owns the user-facing `messages` transcript, so the AI Service keeps no duplicate messages table. Leaves `POST /workspaces/{workspace_id}/conversations/{id}/mode` to Task `4.3` ([Issue #46](https://github.com/FelOps-platform/felops-ai/issues/46)) and keeps the shared Backend contract (`ai-service-contract.md`) untouched.

---

## 1. Why Task 4.2 Is Critical

Before Task `4.2`, `conversation_mode` existed only as a transient field on LangGraph's `AgentState`. That created four real operational risks:

1. **No durable human takeover:** If an operator took over a conversation, nothing persisted that state across turns, service restarts, or concurrent requests.
2. **Broken silence guarantees:** Even with a takeover flag, an input guardrail could still emit a refusal reply, an in-flight active turn could finish after takeover and talk over the human, or a post-approval resume run could emit an AI message while the thread was supposed to be silent.
3. **Race-prone handoffs:** An automatic AI handoff (`assistance_requested`) finishing late could accidentally regress a conversation out of `human_control` or `closed`.
4. **No durable thread correlation seam:** Downstream tasks—`4.3` (mode-switching HTTP API), `4.7` (LLM router), `5.3` (full handoff context attachments), and `10.1`–`10.2` (multi-sub-agent selection & thread pinning)—all depend on one authoritative, workspace-scoped thread record with `active_sub_agent_id` pinned.

Task `4.2` solves all four cleanly while preserving the existing single-sub-agent V1 contract (`customer_support`, `external`).

---

## 2. Architecture & Design

### 2.1 Layered Architecture (Ports & Adapters)

Task `4.2` strictly preserves the repository's Design §5 architecture and all seven `import-linter` contracts:

```mermaid
flowchart TB
  API["api layer (FastAPI deps)<br/>get_conversation_manager (no Postgres imports)"]
  APP["app layer (Container)<br/>selects Postgres or InMemory by config"]
  ORCH["orchestrator layer (LangGraph)<br/>guardrails_in · router · responder"]
  SVC["services layer<br/>ConversationManager · MessageService · InMemory repo"]
  ADP["adapters/postgres<br/>PostgresConversationRepository · 0005_conversations.sql"]
  PORTS["ports layer<br/>ConversationRepository · ConversationManagerPort"]
  DOMAIN["domain layer<br/>ConversationMode · Thread · transition rules"]

  API --> APP
  APP --> ORCH
  APP --> SVC
  APP --> ADP
  ORCH --> PORTS
  ORCH --> DOMAIN
  SVC --> PORTS
  SVC --> DOMAIN
  ADP --> PORTS
  ADP --> DOMAIN
  PORTS --> DOMAIN
```

Key architectural boundaries:
- **Zero vendor leakage:** `orchestrator/` imports only `ports/` and `domain/`. `services/` never imports `adapters/` or Postgres drivers. `api/` exposes only `ConversationManagerPort` via DI; `PostgresConversationRepository` is exported lazily from `adapters/postgres/__init__.py`.
- **Single source of truth for state vs. cognition:**
  - **Postgres conversation tables** (`conversations` without `message_count`, and `conversation_jobs` with `conversation_jobs_thread_idx`) own durable lifecycle mode, audit metadata (`mode_updated_by`, `mode_updated_at`), V1 pinned `active_sub_agent_id`, and job-to-thread bindings. `conversation_messages` is intentionally omitted.
  - **Backend-owned transcripts:** `felops-backend` owns the user-facing `messages` transcript; the AI Service never persists a duplicate message table.
  - **LangGraph checkpoints** are the sole AI-side cognitive message store—the inbound `HumanMessage` and assistant `AIMessage` history the LLM and approval interrupts read—including any stray message captured during takeover races.
- **Workspace isolation everywhere:** Every SQL query, join, primary key, unique constraint, in-memory dictionary key, and Postgres advisory lock (`conv:{workspace_id}:{conversation_id}` with distinct hash seed `42` from `jobs.py`) is strictly scoped by `workspace_id`.

### 2.2 Four-Mode State Machine & Non-Regression Rules

```mermaid
stateDiagram-v2
  [*] --> active
  active --> active
  active --> assistance_requested: AI handoff (expected=active)
  active --> human_control: operator takeover
  active --> closed: operator close

  assistance_requested --> active: resume AI
  assistance_requested --> human_control: operator takeover
  assistance_requested --> closed: operator close

  human_control --> human_control
  human_control --> closed: close thread

  closed --> closed
```

Three core invariants protect this state machine:
- **One-way MVP takeover & closure (Backend contract §8):** `human_control` may only stay `human_control` or close (`→ closed`), and `closed` is terminal (`→ closed`). Neither may return to `active` or regress to `assistance_requested` (rejected at the domain and repository layers). `actor` is optional (`actor: str | None = None`) so `{mode}`-only Backend calls succeed cleanly.
- **Race-safe automatic handoffs:** `request_assistance()` applies a conditional `expected_modes = {active}` guard inside the locked transaction, so a late AI handoff never overwrites an operator who raced ahead into `human_control` or `closed`.
- **V1 sub-agent pinning:** Every thread enforces `active_sub_agent_id = "customer_support"` and `audience = "external"` at ingress and persistence, preserving the clean extension seam for Task `10.2`.

### 2.3 Defense-in-Depth Silence Across the Entire Turn Lifecycle

```mermaid
sequenceDiagram
  participant BE as Backend / Caller
  participant MS as MessageService
  participant CM as ConversationManager (Postgres)
  participant GR as Graph (guardrails → router → responder)
  participant SSE as SSE EventBus & Webhooks

  BE->>MS: POST /messages (Idempotency-Key)
  MS->>MS: jobs.create() (rejects dup key / 409 before any thread write)
  MS->>CM: bind_job(job_id) [atomic ensure + bind + mode/sub-agent resolution]
  MS->>GR: run_graph_job() (refresh live mode first)

  alt mode is human_control or closed
    GR->>GR: guardrails_in skips block_predicate (no refusal!)
    GR->>GR: router exits straight to END
    Note over GR,SSE: Zero LLM, retrieval, tool, AIMessage, delta, or final events
    MS->>SSE: webhook job.completed (status="done")
  else mode becomes human_control/closed MID-FLIGHT or during resume_approval
    GR->>GR: responder checks live mode → suppresses AIMessage & drift
    MS->>SSE: run_graph_job checks live silent mode on MESSAGE_FINAL
    MS->>SSE: settles approval.resolved & job.completed cleanly
  else mode is active
    GR->>GR: normal RAG / tool / approval flow
    MS->>CM: persist assistance_requested BEFORE handoff.requested SSE
    GR->>GR: inbound HumanMessage + assistant AIMessage in LangGraph checkpoint
    MS->>SSE: message.final + job.completed (status="done")
  end
```

Key operational policies established and verified:
- **Idempotency & `409` protection:** Conversation thread/job writes occur strictly after `jobs.create()` returns `created = True`, so repeated `Idempotency-Key` calls and `409 ConversationBusy` rejections never create duplicate or orphan threads or bindings.
- **Cancellation safety:** Post-create setup in `submit_message` catches `BaseException` (including `asyncio.CancelledError`) and runs shielded job failure cleanup so client disconnects or shutdowns never wedge a conversation in `queued` (`409`).
- **Pending approval + takeover:** If an operator takes over or closes a thread while an approval is paused (`waiting_approval`), a subsequent approval decision still settles `approval.resolved` and `job.completed` cleanly while suppressing customer-facing AI replies.

---

## 3. Planning, SDD System & Multi-Provider Orchestration

This task was executed using the repository's **Spec-Driven Development (SDD)** workflow—keeping `brief.md` (intent + acceptance criteria `AC-1`–`AC-9`), `plan.md` (key decisions + durable design + slice status + session notes), and `project-context.md` (verified state) continuously synchronized as each slice closed.

### 3.1 Slice Decomposition & Agent Tier Routing

Work followed a strict `plan → implement → review → fix → verify` loop orchestrated through **Orca**, routing each slice to the matching provider tier:

| Slice | Responsibility | Provider Tier | Review Loop Outcome |
| --- | --- | --- | --- |
| **1** | Domain types, ports, `InMemoryConversationRepository`, `ConversationManager`, shared contract suite | **OpenCode** (moderate) | Returned 3 review edits (comment accuracy, missing non-blank validators, timestamp ordering); fixed & verified |
| **2** | `0005_conversations.sql` migration, `PostgresConversationRepository`, lazy exports, unit tests | **Antigravity** (heavy) | Clean pass on first review (distinct `conv:` lock prefix, conflict checks before insert, atomic rollback) |
| **3** | Orchestrator (`guardrails_in`, `router`, `responder`, `graph`), `MessageService`, and `Container` wiring | **Antigravity** (heavy) | Clean pass on first review (`7/7` layer contracts, `2,939` offline tests) |
| **4** | `get_conversation_manager` DI accessor (`api/deps.py`) + import-isolation & container tests | **Codex** (simple) | Clean pass on first review (zero eager Postgres imports in `api/`) |
| **5** | Live Postgres 16 + DeepSeek + Mock Backend E2E suite (`test_conversations_live.py`) | **OpenCode** (moderate) | Returned 3 review edits (tuple unpack bug, stronger tool-suppression check, job-binding check); fixed & verified live |
| **Fresh-Eyes Review** | Independent read-only audit of full `origin/dev...HEAD` diff | **Antigravity** (new worker) | Returned `Changes requested` (`2 P1`, `5 P2`, `4 Nits`, `0 P0`); all resolved |
| **Review Fixes** | Apply all P1/P2/Nit fixes + regression tests (and `elif` webhook double-send follow-up) | **Antigravity** (heavy) | Verified live + offline with zero regressions |

### 3.2 What the Fresh-Eyes Review Caught & Fixed

The independent fresh-eyes review was especially valuable on subtle concurrency and lifecycle corners:
- **P1 #1:** `submit_message` did not catch `asyncio.CancelledError` during the new async `conversation_manager` awaits, which could leave a job stuck in `queued` and wedge the conversation in `409`. Fixed with `BaseException` + shielded `_fail_unstarted_job`.
- **P1 #2:** In-flight active turns (post-`router`) and `resume_approval` runs could still emit AI replies if takeover occurred after routing or during an approval pause. Fixed with live mode guards in both `make_responder_node` and `run_graph_job`.
- **P2 #1:** Removed a developer-local `.env` fallback path from `test_conversations_live.py` so only `ROOT / ".env"` is used.
- **P2 #2:** Removed a redundant middle `bind_job` call in `submit_message`; the single atomic `bind_job(...)` call now ensures the thread, binds the job, and resolves mode / `active_sub_agent_id` in one transaction (originally folded into the removed append path).
- **P2 #3:** Moved `bind_job` in `resume_approval` to run *after* `paused_job` finalization so aborted resumes never overwrite `last_job_id`.
- **P2 #4:** Drained `buffered_approval_events` incrementally to prevent duplicate `approval.required` events on mid-flush cancellation. The full offline suite then caught one follow-up regression (widening `elif` to `if` retried a timed-out approval webhook twice on hanging senders), which was returned to the worker and restored to `elif`.
- **P2 #5:** Aligned `InMemoryConversationRepository` upfront input validation with Postgres (no orphan thread on invalid `role`/`content`/`channel`/`locale`) and added ref-counted lock eviction.
- **Nits #1–#4:** Added a fail-closed graph error-propagation test, dropped an unreachable missing-thread transition check, switched the advisory lock hash seed to `42`, and polished all SDD statuses and wording.

---

## 4. Live & Online Verification Results

All runtime verification ran against the real local Docker Compose stack (`postgres:16`, `qdrant/qdrant:v1.18.0`, `tei-cpu` reusing the existing **`felops_teidata`** BGE-M3 volume with **zero model redownload**, `mock-backend`, and rebuilt `api`) plus the **real DeepSeek LLM** loaded temporarily via `.env` (never printed or committed, removed immediately after verification).

### 4.1 Live Stack Startup

- `tei-cpu` reused `felops_teidata` and reported healthy in ~16s (no download).
- `api` applied migration `0005_conversations` automatically on startup, synced the 6-tool catalog from `mock-backend`, and served `/health` `200 OK`.

### 4.2 Live Integration Suite (`tests/integration/test_conversations_live.py`)

Result: **`3 passed in 9.52s`** (zero skips, zero failures):
1. **Postgres repository full contract & restart durability:** Verified `0005_conversations` migration idempotency, confirmed `conversations` and `conversation_jobs` exist while `conversation_messages` and `conversations.message_count` are absent via `information_schema`, executed all shared repository contract assertions (including one-way `human_control`/`closed` matrix, `actor=None` optional mode update, concurrent `set_mode` takeover races, and cross-workspace isolation), closed the connection pool, reopened a fresh pool, and verified `mode`, `mode_updated_by`, `active_sub_agent_id`, `last_job_id`, and job-to-thread bindings survived restart.
2. **Live DeepSeek takeover silence, restart & one-way enforcement:** Verified Turn 1 (`active`) called Mock Backend `lookup_order` and emitted `message.final` + `job.completed` webhook; switched to `human_control` with `actor=None`; confirmed Turns 2 & 3 (including explicit `"Please look up order #1042 again right now."` with `lookup_order` enabled) produced zero SSE reply/tool events, zero Mock Backend calls, and zero new `AIMessage`s in the Postgres `AsyncPostgresSaver` checkpoint while persisting `HumanMessage`s and delivering `job.completed` (`status="done"`) webhooks; restarted the entire `Container` during takeover and confirmed `mode_updated_by=None` persisted and Turn 4 remained silent; verified `human_control → active` raises `InvalidModeTransitionError`, `human_control → closed` succeeds and stays silent on Turn 5, and `closed → active/human_control` raise `InvalidModeTransitionError`.
3. **Live handoff, dismiss-before-takeover, race, `closed` mode & cross-workspace isolation:** Verified `"I want to speak to a human"` persisted `assistance_requested` (`mode_updated_by="system"`) with `handoff.requested`; verified `assistance_requested → active` dismissed cleanly and replied via DeepSeek; verified subsequent `request_assistance()` could not overwrite `human_control`; verified `closed` mode silenced replies and rejected reopening to `active`/`human_control`; and verified a second workspace sharing the same `conversation_id` stayed completely isolated with independent `last_job_id` and job bindings.

### 4.3 Live HTTP End-to-End Smoke Check (Lean Schema + §8 MVP, `felops_task42_v2`)

Executed directly over HTTP against FastAPI (`127.0.0.1:8012`) + isolated Postgres 16 DB (`felops_task42_v2`) + live TEI BGE-M3 + Qdrant + Mock Backend + DeepSeek (leaving the existing `felops` dev database untouched):

| Step | Action | Observed Live Result |
| --- | --- | --- |
| `[0]` | `GET /health` + `information_schema` check | `{"status": "ok"}`; confirmed `['conversation_jobs', 'conversations']` only (no `conversation_messages`, no `conversations.message_count`) |
| `[1]` | Ingest KB doc via live TEI BGE-M3 → Qdrant | `status=ready`, `chunks=1`, `error=None` |
| `[2]` | Turn 1 (`active`): `"How much does standard shipping cost?"` | `status=done`, `mode=active`, `bindings=1`, grounded reply citing AED 25 & free shipping over AED 250 |
| `[3]` | Turn 2 (handoff): `"I want to speak to a human agent now"` | `status=done`, `mode=assistance_requested` (`updated_by=system`), `bindings=2`, `handoff.requested` emitted |
| `[4]` | Dismiss `assistance_requested → active` (`actor=None`) + Turn 3 | `status=done`, reply `'Shipping is free on orders over AED 250.'` |
| `[5]` | Switch `active → human_control` (`actor=None`) | `{'mode': 'human_control', 'actor': None, 'changed': True}` |
| `[6]` | Turn 4 (stray in `human_control`): `"Wait, are you still there?"` | `status=done`, **`sse_events=0`**, `wh={'status': 'done'}`, `mode=human_control`, `updated_by=None`, `bindings=4` |
| `[7]` | Verify one-way terminal rules on live Postgres | `human_control → active/assistance_requested` rejected; `human_control → closed` (`actor=None`) succeeded; `closed → active/human_control/assistance_requested` rejected |
| Cleanup | `DELETE /agents/{id}/knowledge-sources` + Postgres delete | `204 No Content`, smoke workspace cleaned up |

*(During the initial smoke run, asking about a voucher code absent from the shipping doc also naturally exercised live `low_confidence` handoff into `assistance_requested`, confirming both explicit and low-confidence handoffs work online.)*

### 4.4 Final Offline CI Gates

- `uv run ruff check .`: **All checks passed**
- `uv run lint-imports`: **7 kept, 0 broken** (187 files, 976 dependencies)
- `docker compose -f docker/docker-compose.yml --env-file /dev/null config --quiet`: **Passed (exit 0)**
- `bash bin/check-agent-workflow.sh`: **Passed**
- `uv run pytest -m "not live" -q`: **`2944 passed, 34 skipped, 53 deselected`** (initial full run had 2 test-setup failures from old `HUMAN_CONTROL → ACTIVE` assumptions, both fixed and verified `262 passed in 0.46s`)

---

## 5. Stacked PR & Next-Step Handoff

- **Ready for PR:** Branch `gamalosama1/task-4.2` holds cohesive, checked local commits covering Slices 1–5, review fixes, SDD records, and this overview—ready to push and open a PR into `dev` to merge right after Task `4.1`.
- **Clean handoff to Task `4.3` ([Issue #46](https://github.com/FelOps-platform/felops-ai/issues/46)):** Task `4.3` only needs to mount the HTTP route `POST /workspaces/{workspace_id}/conversations/{id}/mode` using the existing `get_conversation_manager` dependency in `src/felops/api/deps.py`, `MANUAL_CONVERSATION_MODES`, and `ConversationManager.set_mode()`.
- **Pre-deploy note:** Apply additive SQL migration `0005_conversations.sql` (automatic on startup when `run_migrations_on_startup` is enabled). No new packages, `.env` keys, Compose services, or Backend contract edits are needed.
