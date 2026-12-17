# Implementation plan: Planner v0 (Task 3.8)

- **Status:** Done
- **Created:** 2026-12-16 · **Task:** 3.8 · **Brief:** [brief.md](brief.md) · **Issue:** [#39](https://github.com/FelOps-platform/felops-ai/issues/39)

## 1. Goal & key decisions

Introduce Planner v0 (`PlannerPort`, `Planner` service, and LangGraph `planner` node) for bounded 2-step execution over effective tools with `plan.created` tracing, hybrid dispatch, pause-safe duration caps, and fail-closed `tool_failed` handoff.

- **Owning docs:** [Execution Plan Task 3.8](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [Design §4 Planner, §4.1, §5, §6.1–§6.5, §7.2 & §8.2](../../new_version/ai_system_design_and_architecture.md), [Contract §3, §4, §5 & §9](../../new_version/ai-service-contract.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0005](../../adr/ADR-0005-backend-catalog-and-effective-tools.md), [ADR-0006](../../adr/ADR-0006-file-backed-prompts.md), [ADR-0009](../../adr/ADR-0009-two-node-approval-gate-interrupt.md), [ADR-0010](../../adr/ADR-0010-bounded-planner-v0-port-and-hybrid-dispatch.md).
- **Code blueprints:** `src/felops/domain/state.py`, `src/felops/ports/tools.py`, `src/felops/ports/policy.py`, `src/felops/orchestrator/graph.py`, `src/felops/orchestrator/nodes/retriever.py`, `src/felops/orchestrator/nodes/reasoner.py`, `src/felops/orchestrator/nodes/tool_selector.py`, `src/felops/orchestrator/nodes/policy_check.py`, `src/felops/orchestrator/nodes/approval_gate.py`, `src/felops/orchestrator/nodes/executor.py`, `src/felops/orchestrator/nodes/responder.py`.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Domain & port separation | Place `PlanStep`, `Plan`, `PlanMessage`, `PlanRequest`, and `PlanResult` in `src/felops/domain/plan.py` (re-exporting `PlanStep`/`Plan` in `domain/state.py`), `PlannerPort` in `src/felops/ports/planner.py`, and `Planner` in `src/felops/services/planner.py` | Enforces `import-linter` rules ([ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md)): `ports/` never imports `langchain_core`/`langgraph`, and `orchestrator/` imports only `ports/` and `domain/`. |
| Shared prompt helpers in domain | Extract `sanitize_config_value`, `format_agent_instructions`, and `render_wizard_block` into `src/felops/domain/prompts.py` for both `reasoner.py` and `services/planner.py` | Prevents duplicating wizard sanitization/rendering logic without violating `orchestrator \| services` sibling import boundaries. |
| Hybrid dispatch with dependent guard | Route `planner -> tool_selector` only when `not step.depends_on` and `plan_step_args[step_id]` passes JSON Schema validation and duplicate check; ALWAYS route `planner -> reasoner` (restricted to ONLY `active_plan_tool_step.tool_id`) when `bool(step.depends_on)` is True or args are incomplete; route `tool_id=None` to `retriever` | Avoids redundant LLM calls when independent args are explicit while guaranteeing dependent Step 2 args bind against Step 1 results instead of speculative placeholder strings ([ADR-0010](../../adr/ADR-0010-bounded-planner-v0-port-and-hybrid-dispatch.md)). |
| Pre-truncation `E_s` & DAG validation | Normalize unique `step_id`s (`step_1`, `step_2` fallback), validate every step's `tool_id` against `E_s` (and catalog non-deprecated status) and validate strictly backward-referencing `depends_on` before bounding to `max_steps` | Prevents prompt injection or model drift from hiding an unauthorized tool in Step 3+ past truncation or introducing forward/cyclic dependencies (Design §4.1 inv. 6). |
| Pause-excluded active duration cap | Track active execution via `plan_started_at` and `plan_elapsed_seconds`, pausing elapsed accounting in `approval_request` and resuming `plan_started_at` in `approval_gate` on approved pass against `planner.max_duration_seconds` (`45.0s`); fail closed (`TOOL_FAILED`) if exceeded before an unexecuted step | Prevents human approval waits (up to 24h TTL) from expiring the plan execution budget while failing closed on runaway loops ([ADR-0010](../../adr/ADR-0010-bounded-planner-v0-port-and-hybrid-dispatch.md)). |
| Prompt resolution | Add `prompts/platform/planner.md` resolved via `PromptStore.resolve("planner", sub_agent_id)` with an embedded fallback template inside `Planner` | Follows [ADR-0006](../../adr/ADR-0006-file-backed-prompts.md) so sub-agent overrides work later without breaking minimal/unit setups lacking `PromptStore`. |
| Step-cap alignment & legacy compatibility | Raise `tools.max_steps` default from `1` to `2` in `config/default.yaml` and `ToolsSettings`; `build_graph()` takes `max_tool_steps: int \| None = None` resolving to `max_tool_steps if not None else (max_plan_steps if planner is not None else 1)` | Preserves explicit `max_tool_steps` overrides and legacy `max_tool_steps=1` when `planner=None` while enabling 2-step planned tool runs by default. |
| No replanning on failure in v0 | On planner errors (`LOW_CONFIDENCE`), tool failure (`TOOL_FAILED` / `CONNECTOR_NOT_CONNECTED`), or denied/expired/rejected approval, mark any active step `"failed"`, skip remaining work, and route straight to `responder` | Keeps Task `3.8` bounded and deterministic; multi-step replanning belongs to Task `7.7` (Execution Plan §3, Design §4). |

## 2. Contracts & pre-deploy prerequisites

No new HTTP routes are added in Task `3.8`. The `plan.created` event (`data.steps[]`) already matches [Contract §9](../../new_version/ai-service-contract.md) and `EventType.PLAN_CREATED` (`src/felops/domain/events.py`), and `MessageService` (`run_graph_job`) already forwards `TraceEvent` items from `execution_trace` onto `EventBus` with the full 10-field envelope—so `docs/new_version/ai-service-contract.md` requires **no edits**.

### Internal event & port schema

| Surface | Schema / Bounds | Notes |
| --- | --- | --- |
| `plan.created` `data.steps[]` | List of `{step_id, description, tool_id, depends_on, status}` items (length `1..planner.max_steps`, default `2`) | Snapshots all newly created runnable steps with `status="pending"` before Step 0 transitions to `"running"`; excludes `tool_id=None` when `not has_retriever` and excludes `plan_step_args` so raw arguments never enter traces. |
| `PlannerPort.plan(request)` | Input: `PlanRequest` (`workspace_id`, `agent_id`, `sub_agent_id`, `audience`, `user_message`, `history: tuple[PlanMessage, ...]`, `retrieved_context`, `agent_config`, `max_steps`, `has_retriever`). Output: `PlanResult` (`plan`, `step_arguments`, `rejection_reason`, `prompt_version`) | Derives `E_s` solely inside `Planner` from `tool_registry.effective_for(agent_ref, agent_config)` (Design §4.1 inv. 1 & 6); `rejection_reason` uses stable fail-closed codes (`"out_of_effective_set"`, `"planner_invalid_output"`, `"planner_timeout"`, `"planner_error"`). |

### Dependencies & pre-deploy

- **New packages:** None (`pydantic`, `jsonschema`, `langchain-core`, `langgraph`, and `litellm` are already installed).
- **Pre-deploy:**
  - Add `PlannerSettings` to `src/felops/app/settings.py` and `planner:` section to `config/default.yaml`: `max_steps: 2` (`ge=1, le=2` for v0), `plan_timeout_seconds: 15.0` (`gt=0, allow_inf_nan=False`), `max_duration_seconds: 45.0` (`gt=0, allow_inf_nan=False`).
  - Raise `tools.max_steps` default from `1` to `2` in `config/default.yaml` and `ToolsSettings` (`src/felops/app/settings.py`).
  - Add `prompts/platform/planner.md` (`PromptStore.resolve("planner", sub_agent_id)`).
  - Add optional `planner: PlannerPort | None = None` to `init_container()` in `src/felops/app/container.py`; auto-wire `Planner(llm=resolved_llm, tool_registry=resolved_tool_registry, prompt_store=resolved_prompt_store, max_steps=..., timeout_seconds=...)` when `tools_wired` and `resolved_llm` are active (passing `planner`, `max_plan_steps`, and `max_plan_duration_seconds` into `build_graph()`, while `build_graph()` keeps `clock=None` default).
  - No Postgres SQL migration needed (`AsyncPostgresSaver` persists `Plan`, `PlanStep`, and transient plan fields in existing LangGraph checkpoint tables).
  - No Backend API or shared contract document changes.

## 3. Technical design & invariants

### Data, workspace scope & storage

- **Pure plan domain module (`src/felops/domain/plan.py`):**
  - `PlanMessage(BaseModel, frozen=True)`: `role: Literal["user", "assistant"]`, `content: str` for `PlanRequest.history` so `domain/plan.py` and `ports/planner.py` contain zero `langchain_core` imports.
  - `PlanStep(BaseModel, frozen=True)`: `step_id: str`, `description: str`, `tool_id: str | None = None`, `depends_on: list[str] = []`, `status: Literal["pending", "running", "done", "failed"] = "pending"`.
  - `Plan(BaseModel)`: `steps: list[PlanStep] = []`, `cursor: int = 0`, plus deterministic helpers (`current_step`, `has_failed_step`, `is_complete`, `mark_running`, `mark_done`, `mark_failed`, `to_trace_steps`).
  - `PlanRequest(BaseModel, frozen=True)` & `PlanResult(BaseModel, frozen=True)`: vendor-free DTOs crossing `PlannerPort` (no `effective_tools` field); `PlanResult` returns `plan`, `step_arguments`, `rejection_reason`, and `prompt_version`; `step_arguments: dict[str, dict[str, Any]]` maps `step_id` to candidate arguments converted via `unfreeze_value` into plain JSON dicts (rejecting `NaN`/`Inf`) and kept out of `PlanStep`.
  - `src/felops/domain/state.py` imports and re-exports `PlanStep` and `Plan` so existing callers and `STATE_TYPES` (`JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)`) preserve serialization compatibility.
- **Shared prompt helpers (`src/felops/domain/prompts.py`):**
  - Exports `sanitize_config_value`, `format_agent_instructions`, and `render_wizard_block` so `reasoner.py` and `services/planner.py` share identical wizard sanitization/rendering without violating `import-linter`.
- **`AgentState` transient plan channels (`src/felops/domain/state.py` & `guardrails.py`):**
  - Keep `plan: Plan | None = None` and add three per-turn transient channels: `plan_step_args: dict[str, dict[str, Any]] = {}`, `plan_started_at: datetime | None = None`, and `plan_elapsed_seconds: float = 0.0`.
  - `guardrails_in._reset_transient_state()` resets `plan: None`, `plan_step_args: {}`, `plan_started_at: None`, and `plan_elapsed_seconds: 0.0` at the start of every new turn so turn 1's completed or failed plan never leaks into turn 2+.
- **`PlannerPort` (`src/felops/ports/planner.py`) & `Planner` (`src/felops/services/planner.py`):**
  - `PlannerPort` exposes `async def plan(self, request: PlanRequest) -> PlanResult` using only `felops.domain.plan`.
  - Exact constructor: `Planner.__init__(self, llm: LLMProvider, tool_registry: ToolRegistryPort, prompt_store: PromptStore | None = None, *, max_steps: int = 2, timeout_seconds: float = 15.0)` (validating `1 <= max_steps <= 2` and finite positive `timeout_seconds`).
  - `Planner.plan()` loads `prompts/platform/planner.md` via `PromptStore.resolve("planner", request.sub_agent_id)` (with embedded fallback), derives `E_s = tool_registry.effective_for(agent_ref, agent_config)` (excluding deprecated catalog entries), omits `tool_id=None` knowledge steps when `not request.has_retriever`, enforces `timeout_seconds` via `asyncio.wait_for`, maps all exceptions/timeouts/parse failures cleanly to `PlanResult(rejection_reason=...)`, normalizes `step_id`s deterministically (`step_1`, `step_2` fallback) with uniqueness checks, validates every step's `tool_id` against `E_s` and non-deprecated catalog entries before slicing to `max_steps`, and validates `depends_on` DAG ordering so every `dep_id` references a strictly earlier accepted `step_id` (no self-refs, cycles, forward refs, or truncated Step 3+ refs; invalid `depends_on` returns `rejection_reason="planner_invalid_output"`).
- **Workspace isolation & redaction:** `LLMRequest.metadata` records only `workspace_id`, `agent_id`, `sub_agent_id`, and `node="planner"`; raw `step_arguments` are converted via `unfreeze_value` into plain JSON dicts (rejecting `NaN`/`Inf` for strict msgpack), never logged, and never written to `execution_trace` (`plan.created`). Checkpoints remain scoped by `make_thread_id(workspace_id, conversation_id)`.

### Graph v2 topology with Planner v0

```mermaid
flowchart TD
    GI["guardrails_in<br/>resets plan &amp; timer"] -->|pass| RO["router"]
    GI -->|blocked| RS["responder"]
    RO -->|human_control| END1(["END"])
    RO -->|greeting / assistance| RS
    RO -->|question| RT["retriever"]
    RO -->|"task (planner wired)"| PL["planner<br/>create or advance Plan"]
    RO -->|"task (planner=None)"| RE["reasoner"]
    RO -->|"task (no tools)"| RS

    PL -->|"plan failed / cap / out_of_effective_set"| RS
    PL -->|"knowledge step (tool_id=None)"| RT
    PL -->|"tool step + valid args (no deps)"| TS["tool_selector"]
    PL -->|"tool step + deps / missing args"| RE
    PL -->|"all steps done, synthesize"| RE

    RT -->|"retrieval error"| RS
    RT -->|"active plan, steps left"| PL
    RT -->|"question flow or plan complete"| RE

    RE -->|proposed_tool_call| TS
    RE -->|draft / handoff / clarification| RS

    TS --> PC["policy_check"]
    PC -->|ALLOW| EX["executor"]
    PC -->|REQUIRE_APPROVAL| AR["approval_request<br/>snapshot, pause timer, approval.required + holding reply"]
    PC -->|DENY| RS

    AR -->|precondition failed| RS
    AR -->|pending approval saved| AG["approval_gate<br/>interrupt() + resume checks"]
    AG -->|"approved, resume timer"| EX
    AG -->|"rejected / expired / revoked / tampered / malformed"| RS

    EX -->|"succeeded, active plan"| PL
    EX -->|"succeeded, no plan"| RE
    EX -->|"failed (handoff=tool_failed)"| RS
    RS --> END2(["END"])
```

### Node & edge responsibilities

- **`planner` node (`src/felops/orchestrator/nodes/planner.py`, `make_planner_node`):**
  - **Initial entry (`state.plan is None`):**
    1. Recomputes non-deprecated effective tools `E_s` via `ToolRegistryPort.effective_for(agent_ref, state.agent_config)`; if `E_s` is empty and `not has_retriever`, routes straight to `responder` (`task_fallback`, no `plan.created`).
    2. Calls `await planner.plan(PlanRequest(...))` inside a defensive `try/except`:
       - On `"out_of_effective_set"`: sets `policy_decision = DENY("out_of_effective_set")` and routes straight to `responder` (zero `plan.created`, zero tool calls).
       - On `"planner_timeout"`, `"planner_invalid_output"`, `"planner_error"`, or any uncaught `PlannerPort` exception: sets `handoff = HandoffReason.LOW_CONFIDENCE` and routes straight to `responder` (zero `plan.created`, zero tool calls, never bypassing to `reasoner`).
       - On legitimate empty `steps=[]` with `rejection_reason=None`: leaves `plan=None` and routes cleanly to `responder` (`task_fallback`).
    3. Captures `plan_created_event = TraceEvent(EventType.PLAN_CREATED.value, {"steps": initial_plan.to_trace_steps()})` while ALL newly created runnable steps have `status="pending"` (and `tool_id=None` steps were already omitted when `not has_retriever`).
    4. Sets `plan_started_at = _utc_now(clock)`, `plan_elapsed_seconds = 0.0`, stores plain JSON `plan_step_args`, marks Step 0 `"running"` via `plan.mark_running()`, appends `[plan_created_event]`, and dispatches Step 0.
  - **Re-entry (`state.plan is not None`):**
    1. Reads `active_elapsed = state.plan_elapsed_seconds + max(0.0, (_utc_now(clock) - _as_utc(state.plan_started_at)).total_seconds())` when `state.plan_started_at` is set (else `state.plan_elapsed_seconds`) WITHOUT re-mutating `plan_elapsed_seconds` (preventing double-counting on subsequent re-entries).
    2. If `state.plan.has_failed_step()`: clears `plan_started_at = None`, sets `handoff = state.handoff or HandoffReason.TOOL_FAILED`, clears `draft_answer = None` and `citations = []`, and routes directly to `responder`.
    3. If `state.plan.is_complete()` (`cursor >= len(plan.steps)`): clears `plan_started_at = None` and routes to `reasoner` to synthesize the final grounded answer over `retrieved_context` and `turn_tool_calls`.
    4. Otherwise verifies `state.plan.steps[cursor].status == "pending"` (if still `"running"` due to a missing upstream transition, fails closed by marking the step `"failed"`, clearing `plan_started_at = None`, setting `handoff = HandoffReason.TOOL_FAILED`, and routing to `responder`).
    5. Checks caps before starting the next step: if `active_elapsed >= max_plan_duration_seconds` or (for a tool step) `len(state.turn_tool_calls) >= max_tool_steps`, marks that next unexecuted step `"failed"`, clears `plan_started_at = None`, sets `handoff = HandoffReason.TOOL_FAILED`, clears `draft_answer = None` and `citations = []`, and routes directly to `responder`.
    6. Marks `steps[cursor]` `"running"` and dispatches.
  - **Step dispatch decision (for the active `"running"` step `step`):**
    - **Runtime `depends_on` check:** Verify every `dep_id in step.depends_on` exists in `state.plan.steps` with `status == "done"`; if any prerequisite is missing or not `"done"`, mark `step` `"failed"`, clear `plan_started_at = None`, set `handoff = HandoffReason.TOOL_FAILED`, and route to `responder`.
    - **Knowledge step (`step.tool_id is None`):** When `has_retriever` is true, routes to `retriever` (`not has_retriever` steps are already filtered out at creation, or if present, fail closed cleanly to `responder`).
    - **Tool step (`step.tool_id is not None`):**
      1. **Mid-plan `E_s` re-check:** Re-verify `step.tool_id in tool_registry.effective_for(agent_ref, state.agent_config)` and non-deprecated catalog `spec`; if removed or deprecated (e.g., via updated `agent_config` on approval resume), mark `step` `"failed"`, clear `plan_started_at = None`, set `policy_decision = DENY("out_of_effective_set")`, and route directly to `responder`.
      2. **Dependent-step bypass guard:** Whenever `bool(step.depends_on)` is True, ALWAYS force `proposed_tool_call = None` and route `planner -> reasoner` (never direct `planner -> tool_selector`, even if placeholder strings pass JSON Schema).
      3. **Hybrid dispatch when `not step.depends_on`:** Check `plan_step_args.get(step.step_id)` against `ToolRegistryPort.validate_args(...)` and duplicate `turn_tool_calls` history (`params_hash` + `succeeded`). When valid and non-duplicate, set `proposed_tool_call = ProposedToolCall(tool_id=step.tool_id, arguments=args)` and route directly `planner -> tool_selector`; otherwise set `proposed_tool_call = None` and route `planner -> reasoner`.
- **`retriever` node (`src/felops/orchestrator/nodes/retriever.py`) & `_after_retriever`:**
  - Single-owner cursor advancement for knowledge steps: when an active `"running"` knowledge step (`tool_id is None`) exists, on normal completion (including `retriever is None`, empty `query_text`, or `0` chunks) marks the active step `"done"` and increments `plan.cursor`; on retrieval exception marks the active step `"failed"`, clears `plan_started_at = None`, and preserves `handoff = HandoffReason.LOW_CONFIDENCE`.
  - `_after_retriever`: if `state.handoff is not None`, route straight to `"responder"`; else if `state.plan is not None and not state.plan.is_complete() and not state.plan.has_failed_step()`, route to `"planner"`; else route to `"reasoner"`.
- **`reasoner` node (`src/felops/orchestrator/nodes/reasoner.py`):**
  - When `active_plan_tool_step is not None`:
    1. Restrict `effective_specs` strictly to `[spec for spec in effective_specs if spec.tool_id == active_plan_tool_step.tool_id]` and inject the active planned step (`tool_id`, `description`) into the system prompt so the model only binds parameters for (or clarifies) the active step.
    2. When `llm_messages[-1].role == "assistant"` (e.g., Step 1 paused with holding `AIMessage`, resumed, succeeded, and Step 2 enters `reasoner`), append a **step-continuation** user cue directing the model to invoke `active_plan_tool_step.tool_id` (or ask one concise clarifying question if args are missing) based on the verified Step 1 result—NOT the post-approval final-reply cue.
    3. If `not can_call_tools` or `LLMError(code="tool_use_failed")` occurs while `active_plan_tool_step is not None`, mark the active step `"failed"`, clear `plan_started_at = None`, set `handoff = HandoffReason.TOOL_FAILED`, clear `draft_answer = None` and `citations = []`, and route straight to `responder` (never falling back to `include_tools=False` Step-1-only final synthesis).
  - Update `reasoner.py` so `task_decline` is `False` when `has_completed_knowledge_step` is true (`any(step.tool_id is None and step.status == "done" for step in state.plan.steps)`), ensuring missing citations on a completed knowledge-only plan escalate with `LOW_CONFIDENCE` instead of `task_fallback`.
  - When `state.plan is not None` and `state.plan.is_complete()`, set `can_call_tools = False` and synthesize the grounded final customer reply over `turn_tool_calls` and `retrieved_context` (using the Task `3.2` post-approval assistant continuation cue when applicable).
- **`tool_selector` & `policy_check` (`src/felops/orchestrator/nodes/tool_selector.py`, `policy_check.py`):**
  - `tool_selector`: whenever `state.plan` has an active `"running"` tool step, enforce `proposed.tool_id == active_step.tool_id` (else fail closed with `tool_selection_error = "out_of_effective_set"` → `DENY`).
  - `policy_check`: whenever returning `PolicyDecision.DENY` during an active `"running"` plan step, mark that step `"failed"` and clear `plan_started_at = None` before routing to `responder`.
- **`approval_request` & `approval_gate` (`src/felops/orchestrator/nodes/approval_gate.py`):**
  - `approval_request` (pause edge): accumulates `plan_elapsed_seconds += max(0.0, (_utc_now(clock) - _as_utc(state.plan_started_at)).total_seconds())` (when `plan_started_at` is set) and clears `plan_started_at = None` so wall-clock approval wait time never counts against `max_duration_seconds`. In `_fail_closed()`, if `state.plan` has an active `"running"` step, marks it `"failed"` and clears `plan_started_at = None`.
  - `approval_gate` (resume edge): on approved verification pass, sets `plan_started_at = _utc_now(clock)` before routing to `executor`; on any rejection, expiry, revocation, or integrity/resume failure, marks the active `"running"` step `"failed"` in `state.plan` and clears `plan_started_at = None` before routing to `responder`.
- **`executor` node (`src/felops/orchestrator/nodes/executor.py`):**
  - Single-owner cursor advancement for tool steps: on `status == "succeeded"` when `state.plan` has an active `"running"` step, marks that step `"done"` and increments `plan.cursor`, then routes `_after_executor -> planner` (or `reasoner` when `state.plan is None`).
  - On `status == "failed"` or exception (Step 1, Step 2, or post-approval resume): marks any active `"running"` step `"failed"`, clears `plan_started_at = None`, sets `handoff = TOOL_FAILED` (or `CONNECTOR_NOT_CONNECTED`), and routes `_after_executor -> responder` immediately without replanning.
- **`responder` node (`src/felops/orchestrator/nodes/responder.py`):**
  - Update `responder.py` so when a completed plan has a non-empty grounded `draft_answer` (or completed knowledge step `tool_id is None and status == "done"` with non-empty `draft_answer`), `responder` returns `draft_answer` + `citations` instead of overwriting them with `task_fallback`, while preserving `task_fallback` when `draft_answer` is missing/empty.
  - Continues emitting `handoff.requested` (`tool_failed` / `connector_not_connected` / `low_confidence`) before localized EN/AR `message.final`.
- **`graph.py` & `container.py`:**
  - Always register `"planner"` unconditionally in `StateGraph(AgentState)` using `make_planner_node(...)` (`None`-safe); gate `router(task)` target: `"planner"` if `tools_enabled and planner is not None` else (`"reasoner"` if `tools_enabled` else `"responder"`).
  - `build_graph()` takes `planner: PlannerPort | None = None`, `max_plan_steps: int = 2` (validated `1 <= max_plan_steps <= 2`), `max_plan_duration_seconds: float = 45.0` (validated finite `> 0`), and `max_tool_steps: int | None = None`, resolving `effective_max_tool_steps = max_tool_steps if max_tool_steps is not None else (max_plan_steps if planner is not None else 1)`.

## 4. Delivery roadmap

### Slice 1 — Foundations, domain/port contracts & planner service (`gamal/feature/3.8-planner-v0`)

- [x] **Done** · **Depends on:** None · **Satisfies:** `AC-2 (partial)`, `AC-4 (partial)`, `AC-8 (partial)`, `AC-9 (partial)`
- **Scope:** Author `src/felops/domain/plan.py` (`PlanStep`, `Plan`, `PlanMessage`, `PlanRequest` without `effective_tools`, `PlanResult`), re-export `PlanStep`/`Plan` in `domain/state.py`, extract shared prompt helpers into `src/felops/domain/prompts.py`, and add `plan_step_args`, `plan_started_at`, `plan_elapsed_seconds` to `AgentState` + `guardrails_in._reset_transient_state()`; define `PlannerPort` in `src/felops/ports/planner.py`; add `PlannerSettings` (`max_steps` `ge=1, le=2`, `plan_timeout_seconds`, `max_duration_seconds` with `allow_inf_nan=False`) and raise `tools.max_steps` default to `2` in `config/default.yaml` & `settings.py`; add `prompts/platform/planner.md` and implement `Planner` in `src/felops/services/planner.py` with `step_id` normalization, pre-truncation `out_of_effective_set` and `depends_on` DAG checks, timeout/error mapping, and strict JSON parsing; update `tests/unit/app/test_settings.py` for `tools.max_steps == 2` and `PlannerSettings`.
- **Areas:** `src/felops/domain/`, `src/felops/ports/`, `src/felops/services/planner.py`, `src/felops/app/settings.py`, `config/default.yaml`, `prompts/platform/`, `src/felops/orchestrator/nodes/guardrails.py`, `tests/unit/app/test_settings.py`.
- **Verification:** `uv run ruff check .`, `uv run lint-imports` (confirming `ports/` stays free of `langchain_core`/`langgraph`), unit tests for `Plan`, `domain/prompts.py`, `guardrails_in` reset, settings bounds (`test_settings.py`), and `Planner` out-of-set/DAG/bound/timeout handling.

### Slice 2 — Graph v2 planner node, hybrid dispatch & pause-safe timer (`gamal/feature/3.8-planner-v0`)

- [x] **Done** · **Depends on:** Slice 1 · **Satisfies:** `AC-1`, `AC-2`, `AC-3`, `AC-4`, `AC-5`, `AC-6`, `AC-7`, `AC-8`
- **Scope:** Implement `make_planner_node` (`src/felops/orchestrator/nodes/planner.py`) with `plan.created` pending snapshot, mid-plan `E_s` re-check, `depends_on` runtime validation + bypass guard, fail-closed active duration/step caps, and `LOW_CONFIDENCE` planner failure exit; update `retriever.py` + `_after_retriever` cursor advancement/error routing; update `reasoner.py` (`domain/prompts` reuse, active-step tool lock, step-continuation cue, `tool_use_failed` fail-closed exit, and `task_decline=False` for completed knowledge plans); update `tool_selector.py` active-step tool lock, `policy_check.py` `DENY` step failure, `approval_request` / `approval_gate` pause-safe timer & failure cleanup, `executor.py` cursor advance/`"failed"` cleanup, and `responder.py` completed knowledge-plan draft preservation; wire unconditional `"planner"` node, `effective_max_tool_steps`, and `Container.planner` (`init_container(..., planner=None)`) in `graph.py` & `container.py`; update `tests/unit/orchestrator/test_graph.py` and `tests/unit/api/test_container.py`.
- **Areas:** `src/felops/orchestrator/nodes/planner.py`, `src/felops/orchestrator/nodes/retriever.py`, `src/felops/orchestrator/nodes/reasoner.py`, `src/felops/orchestrator/nodes/tool_selector.py`, `src/felops/orchestrator/nodes/policy_check.py`, `src/felops/orchestrator/nodes/approval_gate.py`, `src/felops/orchestrator/nodes/executor.py`, `src/felops/orchestrator/nodes/responder.py`, `src/felops/orchestrator/graph.py`, `src/felops/app/container.py`, `tests/unit/orchestrator/test_graph.py`, `tests/unit/api/test_container.py`.
- **Verification:** `uv run ruff check .`, `uv run lint-imports`, `uv run pytest -m "not live"` covering 1-step & 2-step plans, knowledge-only & knowledge+tool plans, hybrid dispatch (`tool_selector` vs `reasoner` vs `retriever`), `plan.created` SSE envelope, pause-excluded duration cap, approval pause/resume continuity, failed-step `tool_failed` handoff, and multi-turn isolation.

### Slice 3 — Strict msgpack durability, live stack E2E & living docs (`gamal/feature/3.8-planner-v0`)

- [x] **Done** · **Depends on:** Slice 2 · **Satisfies:** `AC-1`, `AC-2`, `AC-3`, `AC-4`, `AC-5`, `AC-6`, `AC-7`, `AC-8`, `AC-9`
- **Scope:** Verify `LANGGRAPH_STRICT_MSGPACK=true` round-trip across pause/resume checkpoints on real Postgres; update `tests/integration/test_approval_gate_live.py` (around `ScriptedLLM` plan step when `init_container` auto-wires `Planner`) and add live integration coverage against real `.env` LLM + Postgres + Qdrant/TEI + Mock Backend (`POST .../messages` + SSE `plan.created` + `tool.*` + `approval.required` + resume/failure); update `docs/project-context.md`, `docs/tree.txt`, and Task `3.8` status to `Done`.
- **Areas:** `tests/unit/orchestrator/`, `tests/integration/`, `docs/project-context.md`, `docs/tree.txt`, `docs/work/3.8-planner-v0/`.
- **Verification:** `uv run pytest -m "not live"`, `uv run pytest -m live`, `uv run ruff check .`, `uv run lint-imports`, `bash bin/check-agent-workflow.sh`.
- **Session notes:**
  - Offline suite: `2,411` passed; ruff passed, lint-imports passed all `7/7` contracts across `172` files, Compose configuration passed, and `bash bin/check-agent-workflow.sh` passed.
  - Live suite (`tests/integration/test_planner_v0_live.py` and `tests/integration/test_approval_gate_live.py`): `13` passed against the real `.env` LLM, Postgres, Qdrant, cached BGE-M3 TEI, and Mock Backend.
  - Fresh-eyes adversarial re-review signed off with `0 BLOCKING, 0 MAJOR`.

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **Double LLM latency on 1-step requests with explicit arguments:** Mitigated by hybrid dispatch (`planner -> tool_selector` directly when `not step.depends_on` and `plan_step_args[step_id]` already passes catalog schema validation).
  - **Dependent Step 2 bypassing `reasoner` on placeholder strings:** Mitigated by forcing `planner -> reasoner` whenever `bool(step.depends_on)` is True and verifying prerequisites are `"done"`.
  - **LLM proposing an unauthorized tool in Step 3+ or cyclic `depends_on`:** Mitigated by validating all proposed `tool_id` values against `E_s` and catalog deprecation status and checking backward-only `depends_on` references before slicing to `max_steps`.
  - **Human approval pause expiring active plan execution budget:** Mitigated by pausing elapsed-time accumulation in `approval_request` and restarting `plan_started_at` on approved `approval_gate` resume ([ADR-0010](../../adr/ADR-0010-bounded-planner-v0-port-and-hybrid-dispatch.md)).
  - **Second step running after Step 1 fails or approval is rejected:** Mitigated by single-owner step failure marking across `executor`, `policy_check`, `approval_request`, and `approval_gate` and routing directly to `responder` (`handoff=tool_failed` or denial notice) without replanning.
  - **Stale plan state leaking into turn 2+:** Mitigated by clearing `plan`, `plan_step_args`, `plan_started_at`, and `plan_elapsed_seconds` inside `guardrails_in._reset_transient_state()`.
- **Deploy order:** Standard deploy (additive `planner` settings and `tools.max_steps` default bump from `1` to `2`; no SQL migration, no new packages, no Backend API change).
- **Rollback:** Disabling Planner at runtime via `planner=None` in `build_graph()` (while keeping `domain/plan.py` intact) is the zero-breakage rollback back to direct `router(task) -> reasoner` single-step routing; a full `git revert` deleting `domain/plan.py` changes the msgpack module path of `Plan` and `PlanStep` and therefore requires no active Postgres checkpoints holding serialized `Plan`/`PlanStep` records.
