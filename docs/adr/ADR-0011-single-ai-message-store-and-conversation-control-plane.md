# ADR-0011: Single AI-side message store, lean conversation control plane, and MVP one-way takeover policy

Status: Accepted
Date: 2026-12-20
Deciders: FelOps AI Service team (Task 4.2)
Area: architecture, data, privacy, external contract

## Context

`felops-backend` already owns `conversations` and `messages` for frontend/channel history, and LangGraph `AsyncPostgresSaver` already persists `AgentState.messages` in `checkpoints` (including silent `HumanMessage` turns during `human_control`). Adding a `conversation_messages` SQL table inside `felops-ai` creates a write-only duplicate PII store with split-brain risk and extra locked writes per turn. Separately, Backend's contract §8 specifies one-way `human_control` / `closed`, stop-forwarding after takeover, and `{mode}` without required `actor` for MVP.

## Decision

1. **5-store ownership split:**
   - **Backend Postgres `messages`** — sole authoritative user-facing message transcript.
   - **AI Postgres LangGraph `checkpoints`** — sole AI-side cognitive message history (`AgentState.messages`).
   - **AI Postgres `conversations` + `conversation_jobs`** — lean thread control plane (`mode`, `mode_updated_by`, `mode_updated_at`, `active_sub_agent_id`, `audience`, `agent_id`, `last_job_id`) and job-to-thread bindings. No `conversation_messages` table and no `message_count` column.
   - **AI Postgres `events` (Task 4.4)** — sole monotonic `seq`-ordered event/trace log per conversation.
   - **AI `MemoryStore` (Tasks 4.8 / 7.9)** — rolling thread summaries and workspace-scoped long-term customer facts.
2. **MVP one-way takeover:** `human_control → {human_control, closed}`, `closed → {closed}`, and `assistance_requested → active` dismiss allowed before takeover. `actor` is optional (`actor: str | None = None`, stored as `NULL` when omitted). Backend stops forwarding messages once `human_control` or `closed` is set; defense-in-depth silence remains active across `guardrails_in`, `router`, `responder`, and `run_graph_job` for stray, in-flight, and post-approval takeover turns.

## Alternatives considered

### Option A: Maintain a `conversation_messages` table (and `conversations.message_count`) in `felops-ai` Postgres

- Benefits: Provides a flat SQL transcript table inside the AI database for ad-hoc queries.
- Costs: Creates a duplicate PII transcript store that is write-only in the AI runtime, introduces split-brain risk against Backend `messages` and LangGraph `checkpoints`, adds extra locked writes per turn, and duplicates monotonic `seq` columns alongside `events`.
- Reason selected or rejected: Rejected.

### Option B: Store conversation control mode only inside LangGraph checkpoint state

- Benefits: Avoids adding `conversations` and `conversation_jobs` SQL tables.
- Costs: Task `4.3` (`POST .../mode`) and silence checks would have to load and mutate opaque checkpoint blobs instead of performing atomic SQL updates on `conversations`, and job-to-thread lookups would lack an indexed `conversation_jobs` table.
- Reason selected or rejected: Rejected.

### Option C: Single AI-side cognitive store in LangGraph `checkpoints`, lean `conversations`/`conversation_jobs` control tables, and MVP one-way takeover

- Benefits: Clear single ownership per concern, atomic control-mode updates, no duplicate transcript PII, safe checkpoint compaction via `RemoveMessage`, and immediate alignment with Backend contract §8 for MVP.
- Costs: AI-side diagnostics and evals read `events` or LangGraph checkpoints instead of a flat SQL transcript table, and reversible `human_control → active` resume is deferred until post-MVP contract alignment.
- Reason selected or rejected: Selected.

### Option D: Reversible `human_control → active` with required `actor` in MVP

- Benefits: Allows operators to hand a conversation back to the AI agent without waiting for post-MVP alignment.
- Costs: Diverges from Backend's §8 contract (which stops forwarding messages after takeover and sends `{mode}` without `actor`) and requires operator-reply forwarding semantics to avoid stale AI context on resume.
- Reason selected or rejected: Rejected for MVP; deferred until joint post-MVP contract alignment.

## Consequences

### Benefits

- Zero duplicate transcript writes or dual `seq` columns in `felops-ai`.
- Task `4.8` (`memory_writer`) reads `AgentState.messages` directly and compacts evicted turns via `RemoveMessage` while storing rolling summaries in `MemoryStore`.
- Task `4.3` (`POST .../mode`) reads/updates `conversations` atomically without touching LangGraph checkpoint blobs.
- Clean separation of PII transcript ownership in Backend Postgres `messages`.
- Re-enabling reversible `human_control → active` post-MVP is a two-line transition-table update in `domain/conversation.py` plus contract alignment.

### Trade-offs and risks

- AI-side diagnostics and evals rely on `events` / LangGraph checkpoints rather than a flat SQL transcript table.
- Disallowed one-way mode transitions (`human_control → active`, `closed → active | human_control`) return `409` in Task `4.3` until post-MVP contract alignment; operator-reply forwarding semantics remain deferred.

### Operations

- Migration: Task `4.2` adds numbered SQL migrations for `conversations` and `conversation_jobs` only (no `conversation_messages`); nullable `mode_updated_by` supports optional `actor`.
- Rollback: Forward-only migrations per ADR-0008.
- Monitoring: Track mode transitions (including `409` rejections on disallowed one-way switches) and checkpoint compaction in structured logs and events.
- Documentation: Updated `ai_system_design_and_architecture.md`, `ADR-0008`, and `Felops AI Repo — Execution Plan.md`.

## Follow-ups

- [ ] Land Task `4.2` (`conversations` + `conversation_jobs` migrations, `ConversationManager` port/adapter, and MVP one-way transitions).
- [ ] Align `docs/new_version/ai-service-contract.md` §8–§9 jointly with `FelOps-platform/felops-backend` before merging Task `4.3`.
- [ ] Implement Task `4.8` `memory_writer` compaction using `RemoveMessage` against `AgentState.messages` and rolling summaries in `MemoryStore`.
- [ ] Harden one-way MVP takeover scenarios (stray/in-flight/post-approval silence and `409` on `human_control → active`) in Task `6.5`.

## References

- [AI System Design & Architecture §1, §2.1, §3, §4, §5.3, §6.3, §6.4, §7.1, §8.2](../new_version/ai_system_design_and_architecture.md)
- [Execution Plan — Tasks 4.2, 4.3, 4.4, 4.8, 6.5, 7.9](../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [ADR-0008 Shared Postgres pool, migrations, and checkpointer](ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md)
