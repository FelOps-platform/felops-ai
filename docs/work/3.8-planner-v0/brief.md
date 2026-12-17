# Feature brief: Planner v0 (Task 3.8)

- **Status:** Done
- **Created:** 2026-12-16 · **Plan:** [plan.md](plan.md) · **Issue:** [#39](https://github.com/FelOps-platform/felops-ai/issues/39)

## Context & goal

Today incoming task requests go straight to single-turn reasoning, which proposes at most one tool call without creating an explicit plan, emitting `plan.created`, coordinating a second dependent or knowledge-first step, or enforcing an active plan duration cap.

Adding Planner v0 introduces a bounded 2-step planning phase over the active sub-agent's effective tools so task turns emit an inspectable `plan.created` event, support knowledge-then-tool and 2-step tool sequences, preserve plan progress across human approval pauses, and fail closed with `tool_failed` when any step fails—completing Phase 3 planning and preparing the seam for multi-step replanning in Task `7.7`.

- **Product constraints:**
  - **Bounded v0 2-step scope:** Planner v0 creates at most two runnable steps per turn (`planner.max_steps`, default `2`) within a matching per-turn tool-step cap; when no planner is configured, legacy single-step routing stays intact.
  - **Effective-set strictness:** Only non-deprecated tools in the active sub-agent's effective tool set (`E_s = P_s ∩ S`) are eligible for planning; any out-of-set or deprecated tool anywhere in the planner output fails closed before plan creation with zero Backend calls.
  - **No replanning on failure:** Failed steps never trigger a replan loop in v0; any planner failure, active-budget timeout, tool execution failure, or rejected/expired/revoked approval stops remaining steps, hands off cleanly, and never claims success.
  - **Pause-excluded active duration cap:** Active plan execution enforces a configured duration budget (`45` seconds by default), excluding human approval wait time between pausing for approval and resuming after an approval decision.
  - **Workspace isolation & turn hygiene:** Plans, candidate step parameters, retrieval queries, checkpoints, and events stay strictly isolated to `{workspace_id}:{conversation_id}`, and prior-turn plan state resets cleanly on every new customer message.

## Non-goals

- **Multi-step (`>= 3`) plans, arbitrary DAGs, and replanning on failure:** Owned by Task `7.7` (Planner v1).
- **Small-LLM intent router:** Owned by Task `4.7`.
- **File prompt templates v1 unification and content-hash trace recording across all nodes:** Owned by Task `4.1`.
- **Approval decision & resume HTTP endpoint (`POST /workspaces/{workspace_id}/approvals/{approval_id}/decision`):** Owned by Task `3.4`.
- **Outbound webhook sender to Backend `POST /webhooks/ai`:** Owned by Task `3.10`.
- **Durable Postgres `events` table, `Last-Event-ID` replay, and `GET .../trace`:** Owned by Task `4.4`.

## User flows

1. **1-step tool plan:** A customer requests a single action (such as looking up an order); the planner creates a 1-step plan, emits `plan.created`, executes directly when parameters are already valid or asks/binds missing parameters through reasoning first, and delivers a grounded answer.
2. **2-step tool+tool plan with dependent arguments:** A customer asks to look up an order and then act on its details; Step 1 executes first, and dependent Step 2 binds parameters from Step 1's verified result via reasoning before executing and summarizing the final outcome.
3. **2-step knowledge+tool plan (and knowledge-only plan):** A customer combines a policy question with an action; the knowledge step retrieves workspace-scoped policy chunks (and is omitted from runnable steps if retrieval is unconfigured), followed by tool execution or a grounded answer with citations without falling back to an unsupported-task notice.
4. **Approval pause and resume inside a 2-step plan:** A planned step requires human approval; the active plan timer pauses when `approval.required` and the holding reply are issued, persists across process restarts, and resumes its timer on an approved decision so the tool executes with approver attribution and any Step 2 completes cleanly.
5. **Failed step (`tool_failed`) on Step 1 or Step 2:** A Backend tool call fails on Step 1, Step 2, or after approval resume; the active step is marked failed, remaining steps are skipped without replanning, a `tool_failed` (or `connector_not_connected`) handoff runs with a localized EN/AR notice, and the agent never claims success.
6. **Out-of-set tool or invalid plan blocked:** A model proposes an ineligible or deprecated tool anywhere in its output, references invalid step dependencies, or fails to produce a valid plan; the planner fails closed before emitting `plan.created` with zero Backend tool calls.
7. **Step and active duration cap enforcement:** Outputs proposing more than two steps are checked before bounding to `<= 2` runnable steps, and exceeding the active duration cap or per-turn tool-step cap before an unexecuted step fails closed with a human handoff.

## Acceptance criteria

- [x] **AC-1 (`plan.created` emitted once with Contract §9 shape):** Valid planned turns emit `plan.created` exactly once when the plan is created, snapshotting runnable steps in `pending` state (`step_id`, `description`, `tool_id`, `depends_on`, `status`, excluding raw arguments and omitting knowledge steps when retrieval is unconfigured) over SSE with the full 10-field workspace, agent, and sub-agent envelope.
- [x] **AC-2 (Bounded `<= 2` steps & tool-step cap):** Every generated plan contains at most two runnable steps within the configured per-turn tool-step cap (default `2`), preserves legacy single-step behavior when no planner is configured, and fails closed with `tool_failed` if the tool-step cap is exceeded before an unexecuted step.
- [x] **AC-3 (Active duration cap excluding approval pause time):** Active plan execution enforces the configured duration cap (`45.0` seconds by default), pauses elapsed accounting while awaiting human approval, resumes on an approved decision so long review waits never expire the timer, and fails closed with `tool_failed` if active execution time hits the cap before an unexecuted step.
- [x] **AC-4 (Effective-set `E_s` filtering, DAG validation & fail-closed denials):** Planning exposes only non-deprecated tools in the active sub-agent's effective set (`E_s`), validates step uniqueness, prerequisite ordering, and tool eligibility across all steps before bounding to two steps, re-verifies eligibility before dispatching each step (including Step 2 after config updates), and fails closed with zero `plan.created` events or Backend calls on out-of-set tools, invalid dependencies, timeouts, or planner errors.
- [x] **AC-5 (Hybrid dispatch & knowledge-step completion):** Independent tool steps with schema-valid, non-duplicate arguments dispatch directly to tool selection, whereas steps with missing/invalid arguments or explicit prerequisite dependencies (`depends_on`) always route through constrained reasoning over that single planned tool; knowledge steps retrieve workspace chunks (escalating on retrieval errors or ungrounded answers and delivering grounded citations without triggering unsupported-task fallbacks).
- [x] **AC-6 (Failed-step `tool_failed` check without replanning):** When a planned tool step fails (on Step 1, Step 2, post-approval resume, or when an active step cannot execute), that step is marked failed, all remaining steps are skipped without replanning, and the run routes straight to the responder with `tool_failed` (or `connector_not_connected`), emitting `handoff.requested` before localized EN/AR `message.final` without claiming success.
- [x] **AC-7 (Approval pause/resume continuity):** Pausing inside a 1-step or 2-step plan preserves the plan, candidate step arguments, and paused elapsed time across process and Postgres restarts; an approved resume runs the tool with approver attribution and finishes any remaining step, while rejected, expired, revoked, or tampered resumes mark the active step failed and halt remaining steps cleanly.
- [x] **AC-8 (Turn reset & workspace isolation):** Each new turn resets prior-turn plan progress, step arguments, and timers so completed or failed plans never leak into turn 2+, and all plans, retrieval queries, checkpoints, and events stay strictly scoped to `{workspace_id}:{conversation_id}`.
- [x] **AC-9 (Strict msgpack, layer contracts & live E2E):** Planned and paused state (including plain JSON step arguments) round-trips under strict msgpack serialization, passes all `import-linter` architecture contracts (`ports/` free of LangChain/LangGraph, `orchestrator/` importing only `ports/` and `domain/`), and passes live end-to-end verification against real LLM, Postgres, Qdrant/TEI, and Mock Backend services.

## References

- [Execution Plan — Task 3.8](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [Issue #39](https://github.com/FelOps-platform/felops-ai/issues/39)
- [AI System Design & Architecture §4 Planner, §4.1, §5, §6.1–§6.5, §7.2, §8.2](../../new_version/ai_system_design_and_architecture.md)
- [AI Service Integration Contract §3, §4, §5 & §9](../../new_version/ai-service-contract.md)
- [ADR-0001 Ports-and-adapters layering](../../adr/ADR-0001-ports-and-adapters-layering.md)
- [ADR-0002 Workspace isolation](../../adr/ADR-0002-workspace-isolation.md)
- [ADR-0005 Backend catalog and effective tools](../../adr/ADR-0005-backend-catalog-and-effective-tools.md)
- [ADR-0006 File-backed prompts](../../adr/ADR-0006-file-backed-prompts.md)
- [ADR-0009 Two-node approval_request and approval_gate split around LangGraph interrupt()](../../adr/ADR-0009-two-node-approval-gate-interrupt.md)
- [ADR-0010 Bounded Planner v0 port separation, hybrid dispatch, and pause-safe duration caps](../../adr/ADR-0010-bounded-planner-v0-port-and-hybrid-dispatch.md)
- [Task 3.2 brief](../3.2-approval-gate/brief.md) and [Task 3.2 plan](../3.2-approval-gate/plan.md)

## Open decisions

None.
