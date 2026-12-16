# ADR-0010: Bounded Planner v0 port separation, hybrid dispatch, and pause-safe duration caps

Status: Accepted
Date: 2026-12-16
Deciders: FelOps AI Service team (Task 3.8)
Area: architecture, orchestration

## Context

Task `3.8` (`Planner v0`) introduces bounded 2-step planning over the active sub-agent's effective tools, `plan.created` trace emission ([Contract §9](../new_version/ai-service-contract.md)), step/duration caps, and fail-closed `tool_failed` handling ([Execution Plan Task 3.8](../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [Design §4 Planner, §6.3–§6.5](../new_version/ai_system_design_and_architecture.md)).

Implementing Planner v0 cleanly inside the existing Graph v2 pipeline surfaces three architectural constraints that are expensive to reverse once services, nodes, and checkpoints depend on them:

1. **Layer and msgpack boundary:** [ADR-0001](ADR-0001-ports-and-adapters-layering.md) (`import-linter`) forbids `felops.ports` from importing `langchain_core` or `langgraph`, and forbids `felops.orchestrator` from importing `felops.services`. However, `AgentState` (`src/felops/domain/state.py`) imports `langchain_core.messages.BaseMessage` and `langgraph.graph.message.add_messages`, so placing `PlannerPort` imports on `state.py` or using LangChain message types inside `PlanRequest` would immediately violate `import-linter`.
2. **Argument isolation & dispatch cost:** A planned tool step may already have full JSON-valid arguments at plan time, may lack required parameters (needing customer clarification), or may declare a dependency (`depends_on`) on Step 1's runtime result before Step 2's parameters exist. Meanwhile, Contract §9 specifies `plan.created` with `steps[]` metadata and must not leak raw customer arguments into `execution_trace`.
3. **Human approval pauses vs. execution time bounds:** Approval-gated tools suspend via `interrupt()` ([ADR-0009](ADR-0009-two-node-approval-gate-interrupt.md)) for minutes or hours (up to the 24-hour TTL). Naive wall-clock duration caps from turn start would falsely expire Step 2 after a human approves Step 1, while replanning on tool failure would risk masking `tool_failed` handoffs in v0.

## Decision

1. **Separate pure plan DTOs and `PlannerPort` from `domain/state.py`:**
   - Place `PlanStep`, `Plan`, `PlanMessage`, `PlanRequest`, and `PlanResult` in `src/felops/domain/plan.py` (with zero LangChain/LangGraph imports) and re-export `PlanStep` and `Plan` in `src/felops/domain/state.py` for `AgentState` and `STATE_TYPES`.
   - Omit `effective_tools` from `PlanRequest` so `Planner` computes `E_s` solely from `ToolRegistryPort.effective_for(agent_ref, agent_config)` ([Design §4.1 inv. 1 & 6](../new_version/ai_system_design_and_architecture.md)).
   - Define `PlannerPort` (`async def plan(self, request: PlanRequest) -> PlanResult`) in `src/felops/ports/planner.py` importing only `felops.domain.plan`, and implement `Planner` in `src/felops/services/planner.py`.
2. **Adopt hybrid dispatch with transient `plan_step_args` and dependent-step guard:**
   - Keep candidate per-step arguments out of `PlanStep` and `plan.created` by storing them as un-frozen plain JSON dicts (converted via `unfreeze_value`, rejecting `NaN`/`Inf` for strict msgpack) in a transient `AgentState.plan_step_args: dict[str, dict[str, Any]]` channel reset on every turn by `guardrails_in`.
   - Snapshot `plan.created` from the newly created `Plan.steps` all with `status="pending"` before Step 0 transitions to `"running"`, omitting `tool_id=None` knowledge steps when `not has_retriever`.
   - Validate unique `step_id` normalization (`step_1`, `step_2` fallback) and strictly backward-referencing `depends_on` ordering at creation time (`planner_invalid_output` on cycles, self-refs, forward refs, or truncated refs), and verify all prerequisites are `"done"` at runtime.
   - Whenever `bool(step.depends_on)` is True, ALWAYS force `planner -> reasoner` (never direct `planner -> tool_selector`, even if placeholder strings pass JSON Schema). Only when `not step.depends_on` and `plan_step_args[step_id]` passes `ToolRegistryPort.validate_args` and duplicate checks does `planner` dispatch directly `planner -> tool_selector`; otherwise `planner -> reasoner` runs constrained strictly to `[active_plan_tool_step.tool_id]`.
   - Knowledge steps (`tool_id=None`) route `planner -> retriever`.
3. **Enforce pause-excluded active duration caps and fail-closed exits without replanning:**
   - Track active execution with `plan_started_at` and `plan_elapsed_seconds` against `planner.max_duration_seconds` (default `45.0`). `approval_request` pauses the active timer (`plan_elapsed_seconds += now - plan_started_at`, `plan_started_at = None`), and `approval_gate` resumes `plan_started_at = now` only on an approved pass.
   - Validate all proposed `tool_id` values against `E_s` and non-deprecated catalog entries before slicing to `max_steps` (`2`), failing closed with `DENY("out_of_effective_set")`. Re-verify `E_s` before dispatching any subsequent step (such as Step 2 after approval resume with updated `agent_config`).
   - Planner failures (`planner_timeout`, `planner_invalid_output`, `planner_error`) fail closed straight to `responder` with `handoff=HandoffReason.LOW_CONFIDENCE`. Active duration/step-cap violations before an unexecuted step, tool failures (`tool_failed` / `connector_not_connected`), and approval denials/expirations/rejections mark the active `PlanStep` `"failed"` and exit straight to `responder` with `handoff=HandoffReason.TOOL_FAILED` (or denial reason) and zero replanning in v0.

## Alternatives considered

### Option A: Pure `planner -> tool_selector` only (no `reasoner` fallback for active tool steps)

- Benefits: Single dispatch edge from `planner` to `tool_selector`; no need to constrain `reasoner` to the planned `tool_id`.
- Costs: Fails on natural 2-step dependent workflows ("look up order #1042 and invoice its total" where Step 2's amount only exists after Step 1 returns) and breaks graceful clarification when a required parameter is missing at plan time.
- Reason selected or rejected: Rejected. Cannot support dependent 2-step tool arguments or missing-parameter clarification without pushing speculative argument guessing into the planner.

### Option B: Always dispatch `planner -> reasoner -> tool_selector` and embed arguments inside `PlanStep`

- Benefits: Uniform edge topology for every tool step.
- Costs: Forces an extra LLM round-trip even when the planner already extracted valid parameters (doubling latency on simple tasks); embedding arguments inside `PlanStep` risks exposing raw customer parameters inside `plan.created` trace events.
- Reason selected or rejected: Rejected. Adds unnecessary latency on explicit requests and leaks arguments into `plan.created`.

### Option C: Wall-clock duration cap from `plan_started_at` plus in-graph replanning on failure

- Benefits: Simpler timer math using a single `plan_started_at` timestamp; mirrors the eventual Planner v1 target diagram.
- Costs: Wall-clock elapsed time expires any 2-step plan whose Step 1 waits more than 45 seconds for human approval; replanning on failure in v0 expands scope before Task `7.7` and risks masking `tool_failed` handoff guarantees required by Task `3.8`.
- Reason selected or rejected: Rejected. Breaks pause/resume continuity ([ADR-0009](ADR-0009-two-node-approval-gate-interrupt.md)) and violates Task `3.8`'s fail-closed `tool_failed` Done-when rule.

### Option D: Domain/port separation, hybrid dispatch with `plan_step_args`, and pause-safe active timer (Selected)

- Benefits: Preserves every `import-linter` contract, keeps `plan.created` clean of raw arguments, avoids redundant LLM calls when arguments are explicit while supporting dependent Step 2 arguments via constrained `reasoner`, keeps human approval waits off the plan timer, and leaves the `PlannerPort` seam ready for Task `7.7` Planner v1.
- Costs: Adds three transient `AgentState` channels (`plan_step_args`, `plan_started_at`, `plan_elapsed_seconds`) that `guardrails_in` must reset per turn and requires explicit `planner` re-entry wiring in `graph.py`.
- Reason selected or rejected: Selected. Satisfies Task `3.8` requirements cleanly with reversible `build_graph(..., planner=None)` fallback.

## Consequences

### Benefits

- `import-linter` contracts stay intact without relaxing `ports/` or `orchestrator/` forbidden-import rules.
- `plan.created` stays compliant with [Contract §9](../new_version/ai-service-contract.md) without leaking raw arguments into traces.
- Single-turn explicit tool plans execute without an extra `reasoner` call before `tool_selector`, while dependent 2-step workflows bind Step 1 results reliably before Step 2 execution.
- Multi-hour approval pauses preserve the active plan timer and resume cleanly across Postgres checkpoints.

### Trade-offs and risks

- **Two-node coordination for active timer:** `approval_request` and `approval_gate` must maintain `plan_elapsed_seconds` and `plan_started_at` accurately; mitigated by unit and restart-resume tests under `clock` injection.
- **No automatic retry/replan on transient tool selection mismatch:** In v0, a denied or failed step terminates the plan straight to `responder`; accepted as the intended Task `3.8` safety invariant until Task `7.7` introduces safe replanning.

### Operations

- Migration: None; `Plan`, `PlanStep`, and transient plan channels persist inside existing LangGraph Postgres checkpoints.
- Rollback: Wiring `planner=None` in `build_graph()` while keeping `domain/plan.py` in place is the zero-breakage runtime rollback back to direct `router -> reasoner` single-step execution; a full `git revert` deleting `domain/plan.py` alters the msgpack module path of `Plan`/`PlanStep` and requires no active Postgres checkpoints holding serialized `Plan`/`PlanStep` records.
- Monitoring: `plan.created` trace events (`steps[]`), `handoff.requested` (`tool_failed` / `connector_not_connected` / `low_confidence`), and `Planner` structured warning logs (error type only, never customer arguments).
- Documentation: Tracked in [Task 3.8 brief](../work/3.8-planner-v0/brief.md), [Task 3.8 plan](../work/3.8-planner-v0/plan.md), and [ADR index](README.md).

## Follow-ups

- [x] Implement Task `3.8` Slices 1–3 (`domain/plan.py`, `domain/prompts.py`, `ports/planner.py`, `services/planner.py`, `nodes/planner.py`, `graph.py`, unit + strict msgpack + live E2E tests).
- [ ] Extend `PlannerPort` / `Planner` in Task `7.7` (Planner v1) for `>= 3` steps, explicit dependency graphs, and safe replanning on failure.

## References

- [Execution Plan — Task 3.8](../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md) and [Issue #39](https://github.com/FelOps-platform/felops-ai/issues/39)
- [Task 3.8 brief](../work/3.8-planner-v0/brief.md) and [Task 3.8 plan](../work/3.8-planner-v0/plan.md)
- [AI System Design & Architecture §4 Planner, §4.1, §5, §6.1–§6.5, §7.2 & §8.2](../new_version/ai_system_design_and_architecture.md) and [AI Service Contract §3–§5 & §9](../new_version/ai-service-contract.md)
- [ADR-0001 Ports-and-adapters layering](ADR-0001-ports-and-adapters-layering.md), [ADR-0005 Backend catalog and effective tools](ADR-0005-backend-catalog-and-effective-tools.md), [ADR-0006 File-backed prompts](ADR-0006-file-backed-prompts.md), and [ADR-0009 Two-node approval_request and approval_gate split around LangGraph interrupt()](ADR-0009-two-node-approval-gate-interrupt.md)
