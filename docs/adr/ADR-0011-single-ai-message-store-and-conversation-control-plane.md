# ADR-0011: Single AI-side message store and lean conversation control plane

Status: Accepted
Date: 2026-12-20
Deciders: FelOps AI Service team (Task 4.2)
Area: architecture, data, privacy

## Context

`felops-backend` already owns `conversations` and `messages` for frontend/channel history, and LangGraph `AsyncPostgresSaver` already persists `AgentState.messages` in `checkpoints` (including silent `HumanMessage` turns during `human_control`). Adding a `conversation_messages` SQL table inside `felops-ai` creates a write-only duplicate PII store with split-brain risk and extra locked writes per turn.

## Decision

Use a clear 5-store ownership split:

1. **Backend Postgres `messages`** — sole authoritative user-facing message transcript.
2. **AI Postgres LangGraph `checkpoints`** — sole AI-side cognitive message history (`AgentState.messages`).
3. **AI Postgres `conversations` + `conversation_jobs`** — lean thread control plane (`mode`, `mode_updated_by`, `mode_updated_at`, `active_sub_agent_id`, `audience`, `agent_id`, `last_job_id`) and job-to-thread bindings. No `conversation_messages` table and no `message_count` column.
4. **AI Postgres `events` (Task 4.4)** — sole monotonic `seq`-ordered event/trace log per conversation.
5. **AI `MemoryStore` (Tasks 4.8 / 7.9)** — rolling thread summaries and workspace-scoped long-term customer facts.

## Alternatives considered

### Option A: Maintain a `conversation_messages` table (and `conversations.message_count`) in `felops-ai` Postgres

- Benefits: Provides a flat SQL transcript table inside the AI database for ad-hoc queries.
- Costs: Creates a duplicate PII transcript store that is write-only in the AI runtime, introduces split-brain risk against Backend `messages` and LangGraph `checkpoints`, adds extra locked writes per turn, and duplicates monotonic `seq` columns alongside `events`.
- Reason selected or rejected: Rejected.

### Option B: Store conversation control mode only inside LangGraph checkpoint state

- Benefits: Avoids adding `conversations` and `conversation_jobs` SQL tables.
- Costs: Task `4.3` (`POST .../mode`) and silence checks would have to load and mutate opaque checkpoint blobs instead of performing atomic SQL updates on `conversations`, and job-to-thread lookups would lack an indexed `conversation_jobs` table.
- Reason selected or rejected: Rejected.

### Option C: Single AI-side cognitive store in LangGraph `checkpoints` + lean `conversations`/`conversation_jobs` control tables

- Benefits: Clear single ownership per concern, atomic control-mode updates, no duplicate transcript PII, and safe checkpoint compaction via `RemoveMessage`.
- Costs: AI-side diagnostics and evals read `events` or LangGraph checkpoints instead of a flat SQL transcript table, and `human_control` message-forwarding semantics require joint alignment with `felops-backend`.
- Reason selected or rejected: Selected.

## Consequences

### Benefits

- Zero duplicate transcript writes or dual `seq` columns in `felops-ai`.
- Task `4.8` (`memory_writer`) reads `AgentState.messages` directly and compacts evicted turns via `RemoveMessage` while storing rolling summaries in `MemoryStore`.
- Task `4.3` (`POST .../mode`) reads/updates `conversations` atomically without touching LangGraph checkpoint blobs.
- Clean separation of PII transcript ownership in Backend Postgres `messages`.

### Trade-offs and risks

- AI-side diagnostics and evals rely on `events` / LangGraph checkpoints rather than a flat SQL transcript table.
- `human_control` forwarding semantics (including whether operator replies ever enter checkpoints) must be aligned jointly with `felops-backend` in `ai-service-contract.md` §8.

### Operations

- Migration: Task `4.2` adds numbered SQL migrations for `conversations` and `conversation_jobs` only (no `conversation_messages`).
- Rollback: Forward-only migrations per ADR-0008.
- Monitoring: Track mode transitions and checkpoint compaction in structured logs and events.
- Documentation: Updated `ai_system_design_and_architecture.md`, `ADR-0008`, and `Felops AI Repo — Execution Plan.md`.

## Follow-ups

- [ ] Land Task `4.2` (`conversations` + `conversation_jobs` migrations and `ConversationManager` port/adapter).
- [ ] Align `docs/new_version/ai-service-contract.md` §8–§9 jointly with `FelOps-platform/felops-backend` before merging Task `4.3`.
- [ ] Implement Task `4.8` `memory_writer` compaction using `RemoveMessage` against `AgentState.messages` and rolling summaries in `MemoryStore`.

## References

- [AI System Design & Architecture §1, §2.1, §3, §4, §5.3](../new_version/ai_system_design_and_architecture.md)
- [Execution Plan — Tasks 4.2, 4.3, 4.4, 4.8, 7.9](../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [ADR-0008 Shared Postgres pool, migrations, and checkpointer](ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md)
