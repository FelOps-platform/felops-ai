# ADR-0009: Two-node approval_request and approval_gate split around LangGraph interrupt()

Status: Accepted
Date: 2026-12-13
Deciders: FelOps AI Service team (Task 3.2)
Area: architecture, data

## Context

Task `3.2` (`approval_gate`) pauses a graph run when `policy_check` returns `PolicyDecision.REQUIRE_APPROVAL`, snapshots the proposed tool call with an `approval_id`, `params_hash`, deterministic `effect_summary`, and UTC `expires_at`, emits an `approval.required` event ([Contract §5.1](../new_version/ai-service-contract.md)), delivers a localized EN/AR customer holding reply (`message.final`), suspends execution via LangGraph `interrupt()`, and later resumes from checkpoint when `Command(resume=...)` arrives ([Design §6.5, §8.2](../new_version/ai_system_design_and_architecture.md)).

LangGraph's `interrupt()` works by raising a special suspension signal and, upon `Command(resume=...)`, re-executing the interrupted node from its first statement until execution reaches `interrupt()` again, which then returns the resume payload. Because a node suspended by `interrupt()` never returns a state diff before pausing:

- Any state fields mutated locally before `interrupt()` (`pending_approvals`, `active_approval_id`, `messages`) are discarded on suspension instead of committed to the checkpoint.
- Emitting `approval.required` or `message.final` before `interrupt()` inside the same node either fails to reach the checkpoint before pause or replays on every resume attempt—duplicating `approval.required` events, regenerating `approval_id`, and resetting the `expires_at` TTL window.
- Withholding the holding `AIMessage` and `message.final` until after `interrupt()` prevents the customer from receiving immediate feedback while waiting for human approval ([Design §8.2 step 7](../new_version/ai_system_design_and_architecture.md)).

## Decision

Split the `REQUIRE_APPROVAL` graph path into two dedicated nodes:

1. **`approval_request` node (runs once per pause):**
   - Validates that `selected_tool_call`, `policy_decision == REQUIRE_APPROVAL`, and a non-deprecated catalog `ToolSpec` exist (failing closed to `responder` otherwise).
   - Generates `approval_id`, freezes call parameters into `Approval(status=PENDING)`, computes `params_hash`, renders the deterministic `effect_summary`, computes `expires_at = clock() + ttl`, appends `approval.required` to `execution_trace`, appends the localized EN/AR holding `AIMessage`, and records the holding `message.final`.
   - Returns normally so LangGraph persists all pause artifacts to the checkpointer and streams the node updates immediately before transitioning to `approval_gate`.
2. **`approval_gate` node (replay-safe suspension & resume verification):**
   - Performs zero side effects and emits no events before calling `interrupt()` with a pure JSON-primitive payload derived from the already-checkpointed `Approval`.
   - On `Command(resume=...)`, re-reads the persisted `Approval` cleanly on replay, verifies `decision`, non-blank `approver_id`, TTL expiry, `params_hash`, resume-time `agent_config` effective-tool membership (`E_s`), catalog status, and argument schema, emits `approval.resolved`, and routes fail-closed to `executor` (approved & valid) or `responder` (rejected, expired, revoked, tampered, or malformed).

## Alternatives considered

### Option A: Single `approval_gate` node with pre-`interrupt()` side effects guarded by state flags

- Benefits: Keeps one logical node name (`approval_gate`) matching the initial high-level diagram in [Design §6.3](../new_version/ai_system_design_and_architecture.md).
- Costs: LangGraph discards a node's returned state dict when `interrupt()` fires, so state-based "already emitted" flags cannot be committed before suspension; holding `AIMessage` and `approval.required` cannot persist in the checkpoint before pause; storing external emission flags in a repository from inside `orchestrator` violates [ADR-0001](ADR-0001-ports-and-adapters-layering.md) (`orchestrator` imports only `domain` and `ports`) and creates cross-store split-brain hazards.
- Reason selected or rejected: Rejected. Violates checkpoint atomicity and layering invariants.

### Option B: Single `approval_gate` node wrapping pause preparation in LangGraph `@task` (Functional API)

- Benefits: `@task` checkpoints individual function return values within a single graph node so `approval_id` and `expires_at` survive replay.
- Costs: `@task` only caches internal task outputs and still cannot commit node-level `AgentState` channels (`pending_approvals`, holding `AIMessage`) or stream `updates` (`approval.required`, `message.final`) to `MessageService` before `interrupt()` suspends the node; mixes Functional API primitives into a pure `StateGraph` codebase and complicates strict msgpack serialization.
- Reason selected or rejected: Rejected. Fails to deliver holding messages and `approval.required` state updates before pause.

### Option C: Two-node `approval_request` → `approval_gate` split

- Benefits: Leverages native LangGraph superstep boundaries so `approval_request` commits state and streams `approval.required` + holding `message.final` atomically before `approval_gate` suspends; keeps `approval_gate` completely idempotent across `interrupt()` replays; enforces pure `domain`/`ports` boundaries inside `orchestrator`.
- Costs: Introduces one internal node (`approval_request`) ahead of `approval_gate` in `graph.py` (an internal graph edge rather than an external API or event-name change).
- Reason selected or rejected: Selected. Cleanly satisfies `AC-1` through `AC-9`, strict msgpack durability, and [ADR-0001](ADR-0001-ports-and-adapters-layering.md).

## Consequences

### Benefits

- `approval_id`, `expires_at`, `pending_approvals`, `approval.required`, and the holding `message.final` are committed and emitted exactly once before pause, never duplicated or reset on `Command(resume=...)`.
- Customers receive the localized EN/AR holding message immediately while the job enters `waiting_approval`.
- `approval_gate` remains free of pre-`interrupt()` side effects, keeping Postgres and `InMemorySaver` checkpoint replay deterministic under `LANGGRAPH_STRICT_MSGPACK=true`.

### Trade-offs and risks

- **Graph topology difference from early Design §6.3 sketch:** `graph.py` adds an internal `approval_request` node before `approval_gate` while keeping external event names (`approval.required`, `approval.resolved`, `message.final`) and `JobStatus.WAITING_APPROVAL` unchanged.
- **Two-node checkpoint write on pause:** Entering `waiting_approval` writes one superstep checkpoint for `approval_request` and one interrupt checkpoint for `approval_gate`; the negligible extra write buys replay correctness.

### Operations

- Migration: None; `AsyncPostgresSaver` stores the additional node step and `AgentState` fields in existing LangGraph checkpoint tables.
- Rollback: Clean `git revert` removes `approval_request` / `approval_gate` and restores prior `REQUIRE_APPROVAL → responder` routing without schema changes.
- Monitoring: Structured trace events (`approval.required`, `message.final`, `approval.resolved`) and `Job.status == WAITING_APPROVAL` expose pause and resume transitions.
- Documentation: Tracked in [Task 3.2 brief](../work/3.2-approval-gate/brief.md), [Task 3.2 plan](../work/3.2-approval-gate/plan.md), and [ADR index](README.md).

## Follow-ups

- [x] Complete Task `3.2` Slices 1–3 (`approval_request`, `approval_gate`, `MessageService` lock, unit + live Postgres/LLM/HTTP tests).
- [x] Wire `POST /workspaces/{workspace_id}/approvals/{approval_id}/decision` in Task `3.4` to invoke `Command(resume={"approval_id": ..., "decision": ..., "approver_id": ..., "agent_config": ..., "note"?: ...})`.
- [x] Update the Design §6.2–§6.5, §7.2, and §8.2 architecture docs to show `approval_request → approval_gate`.

## References

- [Execution Plan — Task 3.2](../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md) and [Issue #33](https://github.com/FelOps-platform/felops-ai/issues/33)
- [Task 3.2 brief](../work/3.2-approval-gate/brief.md) and [Task 3.2 plan](../work/3.2-approval-gate/plan.md)
- [AI System Design & Architecture §6.2–§6.5, §7.2 & §8.2–§8.3](../new_version/ai_system_design_and_architecture.md) and [AI Service Contract §5.1–§5.2 & §9](../new_version/ai-service-contract.md)
- [ADR-0001 Ports-and-adapters layering](ADR-0001-ports-and-adapters-layering.md) and [ADR-0008 Shared Postgres pool, migrations, and checkpointer](ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md)
