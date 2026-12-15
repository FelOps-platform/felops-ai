# Implementation plan: Approval gate (`approval_gate`) (Task 3.2)

- **Status:** Done
- **Created:** 2026-12-13 · **Task:** 3.2 · **Brief:** [brief.md](brief.md) · **Issue:** [#33](https://github.com/FelOps-platform/felops-ai/issues/33)

## 1. Goal & key decisions

Wire durable human-approval pause and fail-closed resume into the LangGraph tool pipeline by splitting pause preparation (`approval_request`) from the `interrupt()` suspension boundary (`approval_gate`), adding `tools.approval_ttl_seconds`, and locking `waiting_approval` jobs in `MessageService`.

- **Owning docs:** [Execution Plan Task 3.2](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [Design §4.1, §4.3, §6.2–§6.5, §7.2 & §8.2–§8.4](../../new_version/ai_system_design_and_architecture.md), [Contract §3.3, §5.1, §5.2 & §9](../../new_version/ai-service-contract.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0002](../../adr/ADR-0002-workspace-isolation.md), [ADR-0008](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md), [ADR-0009](../../adr/ADR-0009-two-node-approval-gate-interrupt.md).
- **Code blueprints:** `src/felops/orchestrator/nodes/policy_check.py`, `src/felops/orchestrator/nodes/executor.py`, `src/felops/orchestrator/nodes/responder.py`, `src/felops/orchestrator/graph.py`, `src/felops/services/executor.py` (`_render`, `_params_summary`), `src/felops/services/message_service.py`.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Two-node pause/resume split | Split `REQUIRE_APPROVAL` into `approval_request` → `approval_gate` ([ADR-0009](../../adr/ADR-0009-two-node-approval-gate-interrupt.md)) | LangGraph replays the interrupted node on `Command(resume=...)`; splitting prevents duplicate `approval.required` events, new `approval_id` generation, and TTL resets. |
| Holding reply placement | Emit `approval.required` plus localized holding `AIMessage` and `message.final` inside `approval_request` | Commits customer holding feedback before `interrupt()` suspends execution (Design §8.2 step 7). |
| Pure JSON `interrupt()` value | Pass plain `dict` containing strings, numbers, booleans, and plain `dict`s to `interrupt()` | Ensures clean `LANGGRAPH_STRICT_MSGPACK=true` serialization without expanding `STATE_TYPES` for interrupt metadata. |
| Shared domain template helpers | Place `render_template` and `render_effect_summary` in `src/felops/domain/tools.py` | Reuses flat `{field}` rendering across `approval_request` and `Executor` without violating `import-linter` (`orchestrator` imports only `domain` and `ports`). |
| Atomic resume config override | Support `Command(resume={"decision": ..., "approver_id": ..., "agent_config": ...})` with checkpoint fallback | Lets Task `3.4` pass fresh resume-time `agent_config` atomically in one `Command` while keeping standalone resumes functional. |
| Post-approval reasoner cue | Append a transient user continuation message in `reasoner.py` when `has_succeeded_tool` and `llm_messages[-1].role == "assistant"` | Prevents LLM provider errors when resuming after the holding `AIMessage`, without mutating `state.messages`. |
| TTL setting & clock seam | Add `tools.approval_ttl_seconds` default `86400` (24h) and optional UTC `clock` in `build_graph()` | Provides a production 24h default while making TTL expiry tests deterministic without wall-clock sleeps. |

## 2. Contracts & pre-deploy prerequisites

### New payload & error contracts

Internal `Command(resume=...)` payload read by `approval_gate`; HTTP transport and `approval.required` / `approval.resolved` wire schemas remain unchanged in `docs/new_version/ai-service-contract.md` (§5.1, §5.2, §9).

| Interface | Input fields & bounds | Behavior & error handling |
| --- | --- | --- |
| `Command(resume=...)` payload | Mapping with `decision` (`"approved"` \| `"rejected"`), non-blank `approver_id`, optional `note`, optional `agent_config` (`AgentConfig`, `StrictAgentConfig`, or JSON `dict`, defaults to checkpointed `state.agent_config`) | Missing/non-mapping payload, invalid `decision`, blank `approver_id`, or invalid `agent_config` fails closed (`REJECTED`), emits `approval.resolved`, and skips `executor`. |

### Dependencies & pre-deploy

- **New packages:** None (`langgraph==1.2.16` and `langgraph-checkpoint-postgres==3.3.0` are already pinned).
- **Pre-deploy:**
  - Add `approval_ttl_seconds: 86400` to `config/default.yaml` under `tools:` and `approval_ttl_seconds: float = Field(default=86_400.0, gt=0, allow_inf_nan=False)` to `ToolsSettings` (`src/felops/app/settings.py`, overridable via `TOOLS__APPROVAL_TTL_SECONDS`).
  - Pass `approval_ttl_seconds=resolved_settings.tools.approval_ttl_seconds` into `build_graph()` from `src/felops/app/container.py`.
  - No Postgres SQL migration needed (`AsyncPostgresSaver` persists `AgentState` and interrupts in existing LangGraph checkpoint tables).
  - No Backend API or shared contract doc changes (`docs/new_version/` stays untouched).

## 3. Technical design & invariants

### Data, workspace scope & storage

- **`AgentState` additions (`src/felops/domain/state.py`):**
  - `active_approval_id: str | None = None` — links `approval_request` to the active `PENDING` record in `pending_approvals`.
  - `approved_by: str | None = None` — carries the verified `approver_id` to `executor` on approved resume, then cleared to `None`.
  - Both fields are transient and cleared at turn start in `guardrails_in._reset_transient_state()` (`src/felops/orchestrator/nodes/guardrails.py`).
  - Strict msgpack check: `FrozenDict`/`FrozenList` round-trip verification for `Approval` nested `params` under `LANGGRAPH_STRICT_MSGPACK=true` is part of Wave 2/3 (`STATE_TYPES` adds `FrozenDict`/`FrozenList` only if strict msgpack flags them during test verification).
- **`Job` addition (`src/felops/domain/job.py`):**
  - `approval_id: str | None = None` — populated on `WAITING_APPROVAL` pause for downstream Task `3.4`/`3.5` correlation.
- **Shared template helpers (`src/felops/domain/tools.py`):**
  - `render_template(template: str | None, values: Mapping[str, Any]) -> str`: flat `{field}` placeholder regex substitution that leaves dotted/indexed tokens literal and never raises.
  - `render_effect_summary(spec: ToolSpec, arguments: Mapping[str, Any]) -> str`: renders `spec.effect_summary` via `render_template`, or formats sorted `key=value` pairs deterministically when `spec.effect_summary is None` (read-only tools marked `requires_approval=true`).
  - `src/felops/services/executor.py` imports and reuses `render_template` for `{field}` substitution while retaining its own read-only `_params_summary` format for `tool.completed`.
- **Workspace scope & redaction:** Every checkpoint stays isolated under `thread_id = make_thread_id(workspace_id, conversation_id)`. Raw tool arguments are never logged; they live only in frozen `Approval.params` and Contract §5.1 `approval.required` payloads.

### Two-node approval flow & state transitions

```mermaid
flowchart TD
    PC["policy_check"] -->|ALLOW| EX["executor"]
    PC -->|REQUIRE_APPROVAL| AR["approval_request<br/>snapshot, approval.required, holding reply"]
    PC -->|DENY| RS["responder"]
    AR -->|"missing call / spec"| RS
    AR -->|pending approval committed| AG["approval_gate<br/>interrupt() + resume checks"]
    AG -->|"approved & verified"| EX
    AG -->|"rejected / expired / revoked / tampered / malformed"| RS
    EX -->|"succeeded, steps remain"| RE["reasoner"]
    EX -->|"failed / handoff"| RS
    RE --> RS
```

- **`approval_request` (`src/felops/orchestrator/nodes/approval_gate.py`, `make_approval_request_node`):**
  - Guard checks: if `selected_tool_call` is missing, `policy_decision` is not `REQUIRE_APPROVAL`, `tool_registry.get(call.tool_id)` is missing/deprecated, or `call.tool_id` is outside `tool_registry.effective_for(agent_ref, state.agent_config)`, fail closed to `responder` without emitting `approval.required` or creating an `Approval`.
  - Deterministic pause artifact creation (runs once per pause):
    - Generates `approval_id = f"apr_{uuid.uuid4().hex}"`.
    - Computes `expires_at = clock() + timedelta(seconds=approval_ttl_seconds)` (UTC) and formats `expires_at` in UTC ISO-8601 (`Z`).
    - Resolves `params_hash` from canonical JSON (`compute_params_hash(call.arguments)`) and freezes nested arguments onto `Approval.params` (`FrozenDict`/`FrozenList`).
    - Computes `effect_summary = render_effect_summary(spec, call.arguments)` and binds `action = spec.tool_id`, `integration = spec.connector_id`.
    - Appends `Approval(status=ApprovalStatus.PENDING, ...)` to `pending_approvals`, sets `active_approval_id = approval_id`, appends `approval.required` (exact §5.1 keys) to `execution_trace`, appends the localized EN/AR holding `AIMessage`, and emits holding `message.final` with that message ID.
- **`approval_gate` (`src/felops/orchestrator/nodes/approval_gate.py`, `make_approval_gate_node`):**
  - Zero side effects before `interrupt()`: locates the matching `PENDING` `Approval` by `state.active_approval_id` and confirms `state.selected_tool_call` matches `approval.call_id`/`approval.tool_id` (missing `Approval` fails closed cleanly; if `Approval` exists and `selected_tool_call` is missing/mismatched, marks `Approval` `REJECTED` and emits `approval.resolved` before routing to `responder` without calling `interrupt()`).
  - Builds a pure JSON-primitive payload (`dict` with `approval_id`, `call_id`, `tool_id`, `action`, `integration`, plain un-frozen `params`, `params_hash`, `effect_summary`, `expires_at`) and calls `resume_value = interrupt(payload)`.
  - Fail-closed resume verification sequence (every failure updates `pending_approvals`, appends `approval.resolved`, clears `selected_tool_call`, `active_approval_id`, `approved_by`, and routes to `responder` with zero Backend calls):
    1. **Invalid resume payload:** Non-mapping `resume_value`, invalid `decision` (not `"approved"` or `"rejected"`), missing/blank `approver_id`, or mismatched `approval_id` → mark `REJECTED`, emit `approval.resolved` (`decision="rejected"`, `approver_id="unknown"` when missing/blank else provided string), set `policy_decision = DENY("approval_invalid_resume")`.
    2. **Explicit rejection:** `decision == "rejected"` → mark `REJECTED` with `approver_id`, emit `approval.resolved` (`decision="rejected"`), set `policy_decision = DENY("approval_rejected")`.
    3. **TTL expiry:** `approval.expires_at is None or clock() >= approval.expires_at` → mark `EXPIRED` with `approver_id`, emit `approval.resolved` (`decision="expired"`), set `policy_decision = DENY("approval_expired")`.
    4. **Parameter integrity:** Verify `call.params_hash == approval.params_hash` and recomputed `compute_params_hash(call.arguments) == approval.params_hash == compute_params_hash(approval.params)` → mismatch marks `REJECTED` with `approver_id`, emits `approval.resolved` (`decision="rejected"`), sets `policy_decision = DENY("approval_params_mismatch")`.
    5. **Resume-time config & catalog check:** If `resume_value` supplies `agent_config`, normalize `StrictAgentConfig` / `AgentConfig` / `Mapping` into `AgentConfig` (malformed/invalid resume config fails closed as `REJECTED` / `approval_invalid_resume_config`); otherwise use `state.agent_config`. Confirm `active_config` and `tool_registry` are present, `call.tool_id in tool_registry.effective_for(agent_ref, resume_config)`, catalog `spec` exists and `not spec.deprecated`, and `tool_registry.validate_args(call)` is empty → any failure marks `REJECTED`, emits `approval.resolved` (`decision="rejected"`), and sets `policy_decision = DENY("approval_tool_revoked")`.
    6. **Approved pass:** Mark `ApprovalStatus.APPROVED` with `approver_id`, append `approval.resolved` (`decision="approved"`, `approver_id`), refresh `agent_config` and `effective_tools` once, set `policy_decision = Decision(PolicyDecision.ALLOW, f"approved:{approval.approval_id}")`, set `approved_by = approver_id`, clear `active_approval_id = None`, and route to `executor` (preserving `call.idem_key`).

### Executor attribution, Reasoner continuation & Responder copy

- **`executor.py`:** Sets `initiated_by = state.approved_by or "auto"`, executes with the original `call.idem_key`, and clears `"approved_by": None` on all exit paths (success, failed outcome, and exception).
- **`reasoner.py`:** When `has_succeeded_tool` is true and the bounded history ends with an `assistant` message (caused by the holding `AIMessage` committed before pause), appends a transient `LLMMessage(role="user", content=...)` instructing the model to summarize the verified tool result for the customer—never persisted to `state.messages`.
- **`responder.py`:** Defines localized EN/AR fallback copy for `approval_required` (alongside the holding copy emitted by `approval_request`) and adds localized EN/AR failure messages for `approval_rejected`, `approval_expired`, `approval_tool_revoked`, `approval_params_mismatch`, `approval_invalid_resume`, and `approval_invalid_resume_config` before falling back to generic `tool_denied`.

### `MessageService` pause lifecycle & shutdown safety

- **Interrupt detection (`src/felops/services/message_service.py`):** In `_run_graph()`, watches `mode == "updates"` payloads for `"__interrupt__"`. When an `approval_id` is extracted, immediately updates `job.status = JobStatus.WAITING_APPROVAL` and `job.approval_id = approval_id` (preserving them across `shutdown()` and post-interrupt cancellation), while non-approval interrupts are ignored rather than locking the conversation.
- **Lock, restart guard & event suppression:** When paused in `WAITING_APPROVAL`, returns without calling `_finish(job, ...)`—keeping `(workspace_id, conversation_id)` in `_active_jobs`—and on `submit_message()` also inspects the thread's checkpointer via `aget_state()` so a fresh `MessageService` after restart raises `ConversationBusy` (`409`) instead of overwriting a paused checkpoint. Suppresses `EventType.JOB_COMPLETED` while paused.
- **Shutdown preservation:** `shutdown()` skips cancelling `WAITING_APPROVAL` jobs in `self._active_jobs.values()` so paused approvals remain resumable across graceful restarts.
- **Task 3.5 update:** Task `3.5` replaced the in-memory `_active_jobs`/`_finish` tracking with `JobRepository` + `run_graph_job()` while preserving the `waiting_approval` conversation lock (`409`), checkpoint fallback guard, `job.completed` suppression, and `shutdown()` preservation invariants.

## 4. Delivery roadmap

### Slice 1 — Foundations & SDD (`gamal/feature/3.2-approval-gate`)

- [x] **Done** · **Depends on:** None · **Satisfies:** `AC-2 (partial)`, `AC-9 (partial)`
- **Scope:** Author Task `3.2` `brief.md`, `plan.md`, and `ADR-0009` (update `docs/adr/README.md`); extract `render_template`, `render_effect_summary`, and `unfreeze_value` into `domain/` and reuse `render_template` in `services/executor.py`; add `active_approval_id` and `approved_by` to `AgentState`, `approval_id` to `Job`, and `approval_ttl_seconds` to `config/default.yaml` / `ToolsSettings`; add `guardrails_in` reset fields and `responder.py` localized EN/AR approval messages.
- **Areas:** `docs/work/3.2-approval-gate/`, `docs/adr/`, `src/felops/domain/`, `src/felops/services/executor.py`, `src/felops/app/settings.py`, `config/default.yaml`, `src/felops/orchestrator/nodes/guardrails.py`, `src/felops/orchestrator/nodes/responder.py`.
- **Verification:** `uv run ruff check .`, `uv run lint-imports`, `uv run pytest -m "not live" -q`, `bash bin/check-agent-workflow.sh`.

### Slice 2 — Core two-node gate & service wiring (`gamal/feature/3.2-approval-gate`)

- [x] **Done** · **Depends on:** Slice 1 · **Satisfies:** `AC-1`, `AC-2`, `AC-3`, `AC-4`, `AC-5`, `AC-6`, `AC-7`, `AC-8`
- **Scope:** Implement `approval_request` and `approval_gate` nodes; wire `policy_check → approval_request → approval_gate → executor | responder` and injectable `clock` / `approval_ttl_seconds` in `graph.py` and `container.py`; wire `executor.py` `initiated_by` + `approved_by` cleanup and `reasoner.py` transient continuation message; wire `MessageService` `__interrupt__` handling, `WAITING_APPROVAL` slot locking, `job.completed` suppression, and `shutdown()` skip.
- **Areas:** `src/felops/orchestrator/nodes/approval_gate.py`, `src/felops/orchestrator/graph.py`, `src/felops/orchestrator/nodes/executor.py`, `src/felops/orchestrator/nodes/reasoner.py`, `src/felops/app/container.py`, `src/felops/services/message_service.py`.
- **Verification:** `uv run ruff check .`, `uv run lint-imports`, unit tests covering `AC-1`–`AC-8`.

### Slice 3 — Unit & live Postgres/LLM/HTTP verification (`gamal/feature/3.2-approval-gate`)

- [x] **Done** · **Depends on:** Slice 2 · **Satisfies:** `AC-1`, `AC-2`, `AC-3`, `AC-4`, `AC-5`, `AC-6`, `AC-7`, `AC-8`, `AC-9`
- **Scope:** Add comprehensive unit tests for pause, EN/AR localization, deterministic templates, replay idempotency, approved/rejected/expired/revoked/tampered/malformed resumes, `ConversationBusy` lock, and `shutdown()` preservation; add `LANGGRAPH_STRICT_MSGPACK=true` round-trip and real Postgres restart pause/resume + live LLM/HTTP Sara Ali approval integration tests; update `docs/project-context.md`, `docs/tree.txt`, and Task `3.2` status to `Done`.
- **Areas:** `tests/unit/orchestrator/`, `tests/unit/services/`, `tests/integration/`, `docs/project-context.md`, `docs/tree.txt`, `docs/work/3.2-approval-gate/`.
- **Verification:** Offline unit suite + strict msgpack checks (`uv run pytest -m "not live"`), live Postgres/LLM/HTTP integration tests (`uv run pytest -m live`), `uv run ruff check .`, `uv run lint-imports`, `bash bin/check-agent-workflow.sh`.

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **Replay duplicating `approval.required` or resetting TTL:** Eliminated structurally by committing all pause artifacts in `approval_request` before `approval_gate` calls `interrupt()` ([ADR-0009](../../adr/ADR-0009-two-node-approval-gate-interrupt.md)).
  - **Strict msgpack failure on `FrozenDict` / `FrozenList` or interrupt payload:** Mitigated by keeping `interrupt()` payloads pure JSON primitives and verifying `Approval` round-trips under `LANGGRAPH_STRICT_MSGPACK=true`.
  - **LLM provider rejection after holding `AIMessage`:** Mitigated by appending a transient continuation user message inside `reasoner.py` only in the outbound `LLMRequest`.
  - **Stale `approved_by` attribution leaking to later calls:** Mitigated by clearing `approved_by` on turn start in `guardrails_in` and on every `executor` exit path.
  - **Graceful shutdown cancelling paused jobs:** Mitigated by keeping `WAITING_APPROVAL` jobs untouched in `MessageService.shutdown()`.
- **Deploy order:** Standard deploy (additive `tools.approval_ttl_seconds` default; no SQL migration, no new packages, no Backend API change).
- **Rollback:** Clean `git revert` restores the prior fail-closed `REQUIRE_APPROVAL → responder` edge without breaking existing Postgres checkpoint data.
