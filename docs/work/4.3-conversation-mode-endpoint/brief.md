# Feature brief: Conversation mode endpoint (Task 4.3)

- **Status:** In Progress
- **Created:** 2026-12-20 · **Plan:** [plan.md](plan.md) · **Issue:** [#46](https://github.com/FelOps-platform/felops-ai/issues/46)

## Context & goal

Task `4.2` ([PR #172](https://github.com/FelOps-platform/felops-ai/pull/172)) introduced the durable, workspace-scoped Conversation Manager with one-way MVP takeover rules (`human_control → {human_control, closed}`, `closed → {closed}`), optional `actor`, and defense-in-depth silence across graph nodes. However, the Backend still has no HTTP endpoint to inspect or switch a conversation's mode.

Task `4.3` exposes `POST /workspaces/{workspace_id}/conversations/{conversation_id}/mode` as a thin, strictly validated, Backend-authenticated HTTP boundary over `ConversationManagerPort`—enabling human takeover, pre-takeover dismissal of `assistance_requested`, and conversation closure while rejecting disallowed one-way switches with `409`.

- **Product constraints:**
  - **One-way MVP takeover & closure:** Consistent with Contract §8 and [ADR-0011](../../adr/ADR-0011-single-ai-message-store-and-conversation-control-plane.md), `human_control` may only stay `human_control` or transition to `closed`, and `closed` is terminal. Disallowed reversals return `409 Conflict` with a structured error detail.
  - **Manual mode set only:** Callers may request only `active`, `human_control`, or `closed`. `assistance_requested` is an internal AI-handoff state and is rejected with `422`.
  - **Optional `actor`:** Both `{mode}`-only and `{mode, actor}` payloads succeed (`mode_updated_by` stores `null` when omitted). Blank strings, booleans, and oversized values are rejected, and unknown payload fields are forbidden so typos like `actor_id` cannot silently become `null`.
  - **Workspace isolation & Backend auth:** Every request requires `Authorization: Bearer <AUTH__BACKEND_IDENTITY_TOKEN>` and is strictly scoped to `workspace_id`.

## Non-goals

- **Conversation Manager persistence, state machine, and silence guards:** Delivered by Task `4.2` ([PR #172](https://github.com/FelOps-platform/felops-ai/pull/172)).
- **Reversible `human_control → active` handover:** Deferred post-MVP per [ADR-0011](../../adr/ADR-0011-single-ai-message-store-and-conversation-control-plane.md) and Backend contract §8.
- **Durable `events` table, `seq` replay, and `GET /trace`:** Owned by Task `4.4`.
- **Shared contract edits:** `docs/new_version/ai-service-contract.md` §8 was already aligned in Task `4.2` (`ff7f89a`).

## User flows

1. **Human takeover (`human_control`):** An operator joins a conversation and the Backend posts `POST .../mode` with `human_control` (optionally with `actor`). The endpoint persists the switch atomically, returns `200` with the updated mode metadata, and any stray, in-flight, or post-approval turn stays silent.
2. **Pre-takeover dismiss (`assistance_requested → active`):** Before any human takeover, the Backend dismisses an AI assistance request by posting `active` (with or without `actor`). The endpoint returns `200` and subsequent turns resume normally.
3. **Close conversation (`closed`):** The Backend posts `closed` from `active`, `assistance_requested`, or `human_control`. The endpoint returns `200`, silences any stray turns, and rejects later reopening attempts with `409`.
4. **Pre-emptive mode set:** The Backend posts `human_control` or `closed` for a conversation that has not received a message yet. The thread is created atomically in that mode with V1 pinning (`customer_support`) and returns `200`.

## Acceptance criteria

- [x] **AC-1 (Auth & workspace/path boundaries):** Missing or wrong bearer tokens return `401`, an unset `AUTH__BACKEND_IDENTITY_TOKEN` returns `500`, and blank or `:`-containing `workspace_id` or blank `conversation_id` return `400`.
- [x] **AC-2 (Strict request validation):** `mode` accepts only `active`, `human_control`, or `closed` (`assistance_requested` and unknown values return `422`); `actor` is optional (`null` when omitted), coerces non-blank strings/integers up to 255 characters, and rejects blanks, booleans, floats, and collections; unknown body fields return `422`.
- [x] **AC-3 (Mode updates, optional `actor` & idempotency):** Valid transitions return `200` with `conversation_id`, `mode`, `mode_updated_by`, and `mode_updated_at` for both `{mode}`-only and `{mode, actor}` payloads; self-transitions (`active → active`, `human_control → human_control`, `closed → closed`) are idempotent `200`s; missing threads are created atomically in the requested mode.
- [x] **AC-4 (One-way MVP `409` enforcement):** `human_control → active`, `closed → active`, and `closed → human_control` return `409 Conflict` with structured `detail` (`code`, `current_mode`, `requested_mode`), leaving durable state unchanged.
- [x] **AC-5 (Workspace isolation & restart durability):** Mode changes and `409` guards never leak across workspaces sharing the same `conversation_id`, and persisted modes survive Postgres pool and FastAPI lifespan restarts.
- [x] **AC-6 (Live E2E takeover, dismiss & post-approval silence):** Against live Postgres 16, Qdrant, existing TEI BGE-M3, Mock Backend, and DeepSeek, HTTP `POST .../mode` drives active reply → `human_control` silence (0 SSE reply events, `job.completed` webhook, `HumanMessage` preserved in checkpoint) → `409` on reopen → `closed` → `409`; `assistance_requested → active` dismiss resumes AI replies; pre-emptive `human_control` blocks first turn; and post-approval takeover suppresses reply events while settling `approval.resolved` and `job.completed`.
- [x] **AC-7 (Layering & safe logging):** `api/` remains free of Postgres vendor imports (all 7 `import-linter` contracts pass), and handler logs emit only sanitized metadata without auth tokens.

## References

- [Execution Plan — Task 4.3](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [Issue #46](https://github.com/FelOps-platform/felops-ai/issues/46)
- [Task 4.2 PR #172](https://github.com/FelOps-platform/felops-ai/pull/172)
- [AI Service Integration Contract §8](../../new_version/ai-service-contract.md)
- [ADR-0011 Single AI message store and conversation control plane](../../adr/ADR-0011-single-ai-message-store-and-conversation-control-plane.md)

## Open decisions

None.
