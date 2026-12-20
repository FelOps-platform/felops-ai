# Feature brief: Conversation Manager (Task 4.2)

- **Status:** Done
- **Created:** 2026-12-20 · **Plan:** [plan.md](plan.md) · **Issue:** [#45](https://github.com/FelOps-platform/felops-ai/issues/45)

## Context & goal

Until now, `conversation_mode` existed only as a transient field on `AgentState` and was not persisted or managed independently of graph turns. Human takeover (`human_control`), automatic assistance requests, conversation closure, job-to-thread correlation, and V1 sub-agent pinning (`active_sub_agent_id = "customer_support"`) lacked a durable, workspace-scoped Conversation Manager.

Task `4.2` delivers the Conversation Manager domain model, ports, Postgres and in-memory repositories, orchestrator and `MessageService` integration, and DI accessor—guaranteeing one-way MVP `human_control` (`→ {human_control, closed}`) and terminal `closed` (`→ {closed}`) aligned with Backend contract §8, optional `actor` on `set_mode`, and defense-in-depth silence for stray, in-flight, and post-approval takeover turns, while unblocking Task `4.3` (`POST /workspaces/{workspace_id}/conversations/{id}/mode`). `felops-backend` owns the user-facing `messages` transcript, and LangGraph `checkpoints` is the sole AI-side cognitive message store; the AI Service keeps no duplicate message table.

- **Product constraints:**
  - **One-way MVP `human_control` / `closed` & takeover silence:** Aligned with Backend contract §8 for MVP, `human_control` may only stay `human_control` or close (`→ closed`), and `closed` is terminal (`→ closed`). Backend stops forwarding customer messages once `human_control` or `closed` is set; as a safety net for stray, in-flight, or race turns, `felops-ai` still records any received `HumanMessage` in the LangGraph checkpoint while emitting zero replies, zero `AIMessage`s, zero SSE final/delta events, and making zero LLM, retrieval, or tool calls.
  - **Optional `actor`:** `set_mode(..., actor=None)` accepts `{mode}`-only Backend calls (`mode_updated_by = NULL`) while still accepting non-blank actor IDs and rejecting blank strings.
  - **No automatic regression from takeover/closure:** An AI handoff event (`handoff.requested`) may move a thread from `active` to `assistance_requested`, but must never overwrite `human_control` or `closed`.
  - **V1 sub-agent pinning seam:** Every thread pins `active_sub_agent_id = "customer_support"` and `audience = "external"`; non-default sub-agents are rejected in V1.
  - **Pending approval + takeover policy:** If an approval is pending (`waiting_approval`) when an operator switches the conversation to `human_control` or `closed`, a subsequent approval decision still settles `approval.resolved` and `job.completed` cleanly while suppressing customer-facing `AIMessage`, `message.delta`, `message.final`, and `handoff.requested`.
  - **Workspace isolation:** Every thread, job binding, and mode transition is strictly scoped to `workspace_id`.

## Non-goals

- **HTTP mode-switching endpoint (`POST /workspaces/{workspace_id}/conversations/{id}/mode`):** Owned by Task `4.3` ([Issue #46](https://github.com/FelOps-platform/felops-ai/issues/46)), which depends on Task `4.2`.
- **Durable Postgres `events` table, `seq` replay, and `GET /trace`:** Owned by Task `4.4`.
- **LLM-based router intent classification:** Owned by Task `4.7`.
- **Window + rolling summary memory and `memory_writer` node:** Owned by Task `4.8`.
- **Full handoff context attachments across all four reasons:** Owned by Task `5.3`.
- **Dynamic multi-sub-agent selection and thread switching:** Owned by Tasks `10.1`–`10.4`.
- **Shared Backend contract changes:** No edits to `docs/new_version/ai-service-contract.md` are required.

## User flows

1. **Active conversation turn:** A customer sends a message to a new or `active` conversation. `MessageService.submit_message()` binds the job and resolves thread mode / `active_sub_agent_id` in one atomic `conversation_manager.bind_job(...)` call (ensuring the thread pins `active_sub_agent_id = "customer_support"`), runs the graph, which appends the inbound `HumanMessage` and assistant reply to the LangGraph checkpoint.
2. **Human takeover (`human_control`):** A human operator takes over a conversation (`set_mode(..., actor=None)` or with `actor`). Under Backend contract §8 MVP rules, Backend stops forwarding customer messages once `human_control` is set, and `human_control` may only stay `human_control` or close (`→ closed`). Any stray, race, or in-flight message that still reaches `felops-ai` is bound (`bind_job`) and recorded in the LangGraph checkpoint (`HumanMessage`), but `guardrails_in` does not block into `responder`, `router` exits straight to `END`, zero LLM/retrieval/tool/SSE reply activity happens, and `job.completed` (`status="done"`) is delivered to the Backend webhook sink.
3. **Dismiss before takeover (`assistance_requested → active`):** If the AI requested assistance (`handoff.requested`) and an operator clears it before human takeover, `assistance_requested → active` succeeds and subsequent turns run normally.
4. **Automatic assistance request (`active → assistance_requested`):** When the AI decides to hand off (for example low confidence, tool failure, or explicit request for a human), the Conversation Manager atomically transitions `active → assistance_requested` before `handoff.requested` is published, without overwriting `human_control` or `closed` if an operator raced ahead.
5. **Closed conversation (`closed`):** `closed` is terminal in MVP (`closed → {closed}`); any stray turn stays silent without violating Contract §3.1 `409` active-job semantics.
6. **Restart durability & workspace isolation:** Thread mode, cognitive message history in LangGraph checkpoints, `active_sub_agent_id`, and job-to-thread bindings survive Postgres pool and API restarts and never leak across workspaces sharing the same `conversation_id`.

## Acceptance criteria

- [x] **AC-1 (Domain model & transition rules):** `Thread`, `ConversationMode` (`active`, `assistance_requested`, `human_control`, `closed`), V1 constant `active_sub_agent_id="customer_support"`, optional `actor` on `set_mode`, and one-way MVP transitions (`human_control → {human_control, closed}`, `closed → {closed}`) prevent returning from takeover or closure.
- [x] **AC-2 (Durable & in-memory repository parity):** Workspace-scoped Postgres persistence (`0005_conversations.sql`: `conversations` without `message_count` and `conversation_jobs` with `conversation_jobs_thread_idx`; `conversation_messages` intentionally omitted) with transactional advisory locking and `InMemoryConversationRepository` share full contract parity for thread creation, conditional mode updates, job-to-thread bindings, and workspace isolation.
- [x] **AC-3 (One-way `human_control` silence):** During `human_control`, Backend stops forwarding messages; any stray/in-flight message that still arrives is recorded in the LangGraph checkpoint (`HumanMessage`), `guardrails_in` never blocks into `responder`, `router` routes straight to `END`, zero `AIMessage` / `message.delta` / `message.final` / LLM / retrieval / tool calls occur, and `job.completed` (`status="done"`) webhook still fires.
- [x] **AC-4 (Pre-takeover dismiss & one-way enforcement):** `assistance_requested → active` dismisses cleanly and subsequent turns run normally; `human_control → active` and `closed → active | human_control` are rejected with `InvalidModeTransitionError`.
- [x] **AC-5 (Race-safe `assistance_requested` handoff):** On AI handoff (`handoff.requested`), `active → assistance_requested` is persisted before event publication and never overwrites an already-active `human_control` or `closed` mode.
- [x] **AC-6 (`closed` mode silence & terminal rule):** `closed` mode silences stray AI replies without violating Contract §3.1 `409` active-job semantics and rejects reopening in MVP (`closed → {closed}`).
- [x] **AC-7 (Idempotency & job-to-thread binding):** Duplicate `Idempotency-Key` submissions and `409 ConversationBusy` conflicts do not create duplicate or orphan threads or job bindings; every created interactive and resume job is bound via `bind_job` and retrievable via `get_thread_for_job`.
- [x] **AC-8 (Isolation, durability & repo gates):** Strict workspace isolation holds across repositories and runtime paths, state survives Postgres pool/container restarts, and Ruff, all 7 `import-linter` contracts, offline pytest, Compose config check, and agent-harness check pass.
- [x] **AC-9 (Live online verification):** End-to-end live verification passes against Postgres 16, Qdrant, existing TEI BGE-M3 volume, Mock Backend, and real DeepSeek LLM from `.env`.

## References

- [Execution Plan — Task 4.2](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [Issue #45](https://github.com/FelOps-platform/felops-ai/issues/45)
- [AI System Design & Architecture §4, §4.2, §5, §6.2–§6.5, §8.2](../../new_version/ai_system_design_and_architecture.md)
- [AI Service Integration Contract §3.1, §8, §9](../../new_version/ai-service-contract.md)
- [ADR-0001 Ports-and-adapters layering](../../adr/ADR-0001-ports-and-adapters-layering.md)
- [ADR-0002 Workspace isolation](../../adr/ADR-0002-workspace-isolation.md)
- [ADR-0008 Shared Postgres pool, migrations, and checkpointer](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md)
- [Task 3.5 brief](../3.5-jobs-table-status-endpoint/brief.md)

## Open decisions

None.
