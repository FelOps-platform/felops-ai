"""Planner node — bounded 2-step execution dispatch and pause-safe budget checks (task 3.8).

Initial entry calls ``PlannerPort.plan`` over the sub-agent's non-deprecated
effective tools ``E_s``, snapshots ``plan.created`` while all steps are
``"pending"``, stores un-traced candidate arguments in ``plan_step_args``, and
dispatches Step 0.  Re-entry advances through subsequent steps without
re-emitting ``plan.created``, enforces active duration and tool-step caps,
guards dependent steps away from ``tool_selector``, and fails closed without
replanning in v0 (ADR-0010).

Import rule: only ``felops.domain``, ``felops.ports``, and orchestrator helpers
(plus ``langchain_core`` and stdlib) may be imported here.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from felops.domain._freeze import unfreeze_value
from felops.domain.agent import AgentRef, HandoffReason
from felops.domain.events import EventType
from felops.domain.plan import Plan, PlanMessage, PlanRequest, PlanStep
from felops.domain.policy import Decision, PolicyDecision
from felops.domain.state import AgentState, TraceEvent
from felops.domain.tools import ProposedToolCall, ToolCall, ToolSpec
from felops.orchestrator.nodes._message_utils import content_to_text, latest_human_text
from felops.orchestrator.nodes._plan_utils import as_utc, utc_now
from felops.orchestrator.nodes.tool_selector import compute_params_hash
from felops.ports.planner import PlannerPort
from felops.ports.tools import ToolRegistryPort

logger = logging.getLogger(__name__)

_MAX_PLAN_STEPS_UPPER_BOUND = 2
_MAX_PLAN_HISTORY_TURNS = 6
_MAX_PLAN_CONTEXT_CHUNKS = 5


def _agent_ref(state: AgentState) -> AgentRef:
    return AgentRef(
        agent_id=state.agent_id,
        sub_agent_id=state.sub_agent_id,
        audience=state.audience,
    )


def _non_deprecated_effective_ids(
    tool_registry: ToolRegistryPort, state: AgentState
) -> set[str]:
    if state.agent_config is None:
        return set()
    effective = tool_registry.effective_for(_agent_ref(state), state.agent_config)
    return {
        tool_id
        for tool_id in effective
        if (spec := tool_registry.get(tool_id)) is not None and not spec.deprecated
    }


def _log_out_of_effective_set(
    tool_registry: ToolRegistryPort | None, tool_id: str
) -> None:
    catalog_spec = tool_registry.get(tool_id) if tool_registry is not None else None
    if catalog_spec is not None:
        logger.warning(
            "planner rejected out_of_effective_set tool_id=%s deprecated=%s",
            tool_id,
            catalog_spec.deprecated,
        )
    else:
        logger.warning(
            "planner rejected out_of_effective_set tool_id=<unknown> in_catalog=False"
        )


def _build_plan_history(
    messages: Sequence[BaseMessage], *, max_messages: int = _MAX_PLAN_HISTORY_TURNS
) -> tuple[PlanMessage, ...]:
    conversational = [msg for msg in messages if isinstance(msg, (HumanMessage, AIMessage))]
    last_human_idx: int | None = None
    for idx in range(len(conversational) - 1, -1, -1):
        if isinstance(conversational[idx], HumanMessage):
            last_human_idx = idx
            break
    if last_human_idx is not None:
        conversational = [
            msg for idx, msg in enumerate(conversational) if idx != last_human_idx
        ]
    bounded = conversational[-max_messages:] if max_messages > 0 else []
    return tuple(
        PlanMessage(
            role="user" if isinstance(msg, HumanMessage) else "assistant",
            content=content_to_text(msg.content, separator="\n"),
        )
        for msg in bounded
    )


def _sanitize_step_args(raw_step_args: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    sanitized: dict[str, dict[str, Any]] = {}
    for key, raw_value in raw_step_args.items():
        if not isinstance(key, str) or not key.strip():
            continue
        unfrozen = unfreeze_value(raw_value)
        if not isinstance(unfrozen, dict):
            continue
        try:
            plain = json.loads(json.dumps(unfrozen, allow_nan=False))
        except (TypeError, ValueError):
            continue
        if isinstance(plain, dict):
            sanitized[key] = plain
    return sanitized


def _is_duplicate_succeeded_call(
    state: AgentState, tool_id: str, params_hash: str
) -> bool:
    return any(
        prior.tool_id == tool_id
        and prior.params_hash == params_hash
        and (prior.outcome or {}).get("status") == "succeeded"
        for prior in state.turn_tool_calls
    )


def _low_confidence_no_plan() -> dict[str, Any]:
    return {
        "plan": None,
        "proposed_tool_call": None,
        "plan_started_at": None,
        "handoff": HandoffReason.LOW_CONFIDENCE,
        "draft_answer": None,
        "citations": [],
    }


def _empty_no_plan() -> dict[str, Any]:
    return {
        "plan": None,
        "proposed_tool_call": None,
        "plan_started_at": None,
    }


def _deny_out_of_effective_set(
    plan: Plan, *, is_initial_entry: bool
) -> dict[str, Any]:
    deny_decision = Decision(
        decision=PolicyDecision.DENY,
        reason="out_of_effective_set",
    )
    if is_initial_entry:
        return {
            **_empty_no_plan(),
            "policy_decision": deny_decision,
        }
    return {
        "plan": plan.mark_failed(),
        "plan_started_at": None,
        "draft_answer": None,
        "citations": [],
        "policy_decision": deny_decision,
        "proposed_tool_call": None,
    }


def _fail_closed_step(
    plan: Plan | None,
    *,
    handoff: HandoffReason = HandoffReason.TOOL_FAILED,
    mark_current_failed: bool = True,
) -> dict[str, Any]:
    updated_plan = plan
    if (
        mark_current_failed
        and plan is not None
        and (cur := plan.current_step()) is not None
        and cur.status != "failed"
    ):
        updated_plan = plan.mark_failed()
    return {
        "plan": updated_plan,
        "plan_started_at": None,
        "handoff": handoff,
        "draft_answer": None,
        "citations": [],
        "proposed_tool_call": None,
    }


def _validate_bounded_steps(
    raw_steps: Sequence[PlanStep],
    *,
    effective_ids: set[str],
    has_retriever: bool,
    max_plan_steps: int,
    tool_registry: ToolRegistryPort | None = None,
) -> tuple[str | None, list[PlanStep]]:
    """Re-verify E_s, DAG invariants, and retrieval filtering before truncation."""
    accepted_all_ids: set[str] = set()
    runnable_ids: set[str] = set()
    runnable: list[PlanStep] = []

    for step in raw_steps:
        if step.tool_id is not None and step.tool_id not in effective_ids:
            _log_out_of_effective_set(tool_registry, step.tool_id)
            return ("out_of_effective_set", [])

        step_id = step.step_id.strip() if isinstance(step.step_id, str) else ""
        if not step_id or step_id in accepted_all_ids:
            return ("invalid_plan", [])

        description = (
            " ".join(step.description.split())
            if isinstance(step.description, str)
            else ""
        )
        if not description:
            return ("invalid_plan", [])

        clean_deps: list[str] = []
        seen_deps: set[str] = set()
        for dep in step.depends_on:
            if not isinstance(dep, str):
                return ("invalid_plan", [])
            dep_id = dep.strip()
            if not dep_id or dep_id not in accepted_all_ids:
                return ("invalid_plan", [])
            if dep_id not in seen_deps:
                seen_deps.add(dep_id)
                clean_deps.append(dep_id)

        accepted_all_ids.add(step_id)
        if step.tool_id is None and not has_retriever:
            continue
        if any(dep_id not in runnable_ids for dep_id in clean_deps):
            return ("invalid_plan", [])

        runnable.append(
            step.model_copy(
                update={
                    "step_id": step_id,
                    "description": description,
                    "depends_on": clean_deps,
                    "status": "pending",
                }
            )
        )
        runnable_ids.add(step_id)

    return (None, runnable[:max_plan_steps])


def _validate_node_limits(
    max_plan_steps: int,
    max_tool_steps: int,
    max_plan_duration_seconds: float,
) -> float:
    if (
        isinstance(max_plan_steps, bool)
        or not isinstance(max_plan_steps, int)
        or not (1 <= max_plan_steps <= _MAX_PLAN_STEPS_UPPER_BOUND)
    ):
        raise ValueError(
            f"max_plan_steps must be an int between 1 and {_MAX_PLAN_STEPS_UPPER_BOUND}, "
            f"got {max_plan_steps!r}"
        )
    if (
        isinstance(max_tool_steps, bool)
        or not isinstance(max_tool_steps, int)
        or max_tool_steps < 1
    ):
        raise ValueError(f"max_tool_steps must be an int >= 1, got {max_tool_steps!r}")
    if (
        isinstance(max_plan_duration_seconds, bool)
        or not isinstance(max_plan_duration_seconds, (int, float))
        or not math.isfinite(float(max_plan_duration_seconds))
        or float(max_plan_duration_seconds) <= 0.0
    ):
        raise ValueError(
            "max_plan_duration_seconds must be a finite positive float, "
            f"got {max_plan_duration_seconds!r}"
        )
    return float(max_plan_duration_seconds)


def _build_direct_proposal(
    state: AgentState,
    step: PlanStep,
    spec: ToolSpec,
    step_args: Mapping[str, Any],
    tool_registry: ToolRegistryPort,
) -> ProposedToolCall | None:
    raw_args = step_args.get(step.step_id)
    if not isinstance(raw_args, Mapping):
        return None
    args_dict = unfreeze_value(raw_args)
    if not isinstance(args_dict, dict):
        return None
    try:
        params_hash = compute_params_hash(args_dict)
        candidate = ToolCall(
            call_id=f"plan-{step.step_id}",
            tool_id=spec.tool_id,
            connector_id=spec.connector_id,
            tool_name=spec.tool_id,
            arguments=args_dict,
            params_hash=params_hash,
            idem_key=f"plan-check-{step.step_id}",
        )
        violations = tool_registry.validate_args(candidate)
    except (TypeError, ValueError):
        return None
    if violations or _is_duplicate_succeeded_call(state, spec.tool_id, params_hash):
        return None
    return ProposedToolCall(tool_id=spec.tool_id, arguments=dict(args_dict))


def _dispatch_step(
    state: AgentState,
    plan: Plan,
    step_args: Mapping[str, Any],
    *,
    tool_registry: ToolRegistryPort | None,
    has_retriever: bool,
    initial_updates: dict[str, Any],
    extra_trace: list[TraceEvent],
) -> dict[str, Any]:
    step = plan.current_step()
    if step is None:
        return _fail_closed_step(plan, mark_current_failed=False)

    status_by_id = {candidate.step_id: candidate.status for candidate in plan.steps}
    if any(status_by_id.get(dep_id) != "done" for dep_id in step.depends_on):
        return _fail_closed_step(plan)

    is_initial_entry = state.plan is None or bool(extra_trace)
    if step.tool_id is None:
        if not has_retriever:
            return _fail_closed_step(plan)
        proposed: ProposedToolCall | None = None
    else:
        effective_ids = (
            tool_registry.effective_for(_agent_ref(state), state.agent_config)
            if tool_registry is not None and state.agent_config is not None
            else set()
        )
        spec = tool_registry.get(step.tool_id) if tool_registry is not None else None
        if (
            tool_registry is None
            or state.agent_config is None
            or step.tool_id not in effective_ids
            or spec is None
            or spec.deprecated
        ):
            _log_out_of_effective_set(tool_registry, step.tool_id)
            return _deny_out_of_effective_set(plan, is_initial_entry=is_initial_entry)

        # Dependent steps must always route through reasoner to bind prior step results.
        proposed = (
            None
            if step.depends_on
            else _build_direct_proposal(state, step, spec, step_args, tool_registry)
        )

    update: dict[str, Any] = {
        **initial_updates,
        "plan": plan.mark_running(),
        "proposed_tool_call": proposed,
    }
    if extra_trace:
        update["execution_trace"] = extra_trace
    return update


async def _handle_initial_entry(
    state: AgentState,
    *,
    planner: PlannerPort | None,
    tool_registry: ToolRegistryPort | None,
    max_plan_steps: int,
    has_retriever: bool,
    clock: Callable[[], datetime] | None,
) -> dict[str, Any]:
    if planner is None or tool_registry is None or state.agent_config is None:
        return _empty_no_plan()

    effective_ids = _non_deprecated_effective_ids(tool_registry, state)
    if not effective_ids and not has_retriever:
        return _empty_no_plan()

    request = PlanRequest(
        workspace_id=state.workspace_id,
        agent_id=state.agent_id,
        sub_agent_id=state.sub_agent_id,
        audience=state.audience,
        user_message=latest_human_text(state),
        history=_build_plan_history(state.messages),
        retrieved_context=tuple(state.retrieved_context[:_MAX_PLAN_CONTEXT_CHUNKS]),
        agent_config=state.agent_config,
        max_steps=max_plan_steps,
        has_retriever=has_retriever,
    )

    try:
        result = await planner.plan(request)
    except Exception as exc:
        logger.warning("planner failed with %s", type(exc).__name__)
        return _low_confidence_no_plan()

    result_versions = dict(result.prompt_versions)
    if not result_versions and result.prompt_version:
        result_versions["planner"] = result.prompt_version
    merged_versions = (
        {**state.prompt_versions, **result_versions}
        if result_versions
        else None
    )

    def _with_versions(update: dict[str, Any]) -> dict[str, Any]:
        if merged_versions is not None:
            return {**update, "prompt_versions": merged_versions}
        return update

    if result.rejection_reason == "out_of_effective_set":
        return _with_versions({
            **_empty_no_plan(),
            "policy_decision": Decision(
                decision=PolicyDecision.DENY,
                reason="out_of_effective_set",
            ),
        })
    if result.rejection_reason is not None:
        logger.warning("planner rejected plan: reason=%s", result.rejection_reason)
        return _with_versions(_low_confidence_no_plan())

    if not result.plan.steps:
        return _with_versions(_empty_no_plan())

    live_effective_ids = _non_deprecated_effective_ids(tool_registry, state)
    validation_err, bounded_steps = _validate_bounded_steps(
        result.plan.steps,
        effective_ids=live_effective_ids,
        has_retriever=has_retriever,
        max_plan_steps=max_plan_steps,
        tool_registry=tool_registry,
    )
    if validation_err == "out_of_effective_set":
        return _with_versions({
            **_empty_no_plan(),
            "policy_decision": Decision(
                decision=PolicyDecision.DENY,
                reason="out_of_effective_set",
            ),
        })
    if validation_err is not None:
        logger.warning("planner node rejected bounded steps: %s", validation_err)
        return _with_versions(_low_confidence_no_plan())
    if not bounded_steps:
        return _with_versions(_empty_no_plan())

    initial_plan = Plan(steps=bounded_steps, cursor=0)
    plan_created_event = TraceEvent(
        event_type=EventType.PLAN_CREATED.value,
        data={"steps": initial_plan.to_trace_steps()},
    )
    started_at = utc_now(clock)
    kept_ids = {step.step_id for step in bounded_steps}
    step_args = {
        key: value
        for key, value in _sanitize_step_args(result.step_arguments).items()
        if key in kept_ids
    }
    initial_updates: dict[str, Any] = {
        "plan_step_args": step_args,
        "plan_started_at": started_at,
        "plan_elapsed_seconds": 0.0,
    }
    if merged_versions is not None:
        initial_updates["prompt_versions"] = merged_versions
    return _dispatch_step(
        state,
        initial_plan,
        step_args,
        tool_registry=tool_registry,
        has_retriever=has_retriever,
        initial_updates=initial_updates,
        extra_trace=[plan_created_event],
    )


def _handle_reentry(
    state: AgentState,
    *,
    tool_registry: ToolRegistryPort | None,
    max_tool_steps: int,
    duration_cap: float,
    has_retriever: bool,
    clock: Callable[[], datetime] | None,
) -> dict[str, Any]:
    # Never re-emit plan.created and never mutate plan_elapsed_seconds here.
    assert state.plan is not None
    plan = state.plan
    active_elapsed = state.plan_elapsed_seconds + (
        max(0.0, (utc_now(clock) - as_utc(state.plan_started_at)).total_seconds())
        if state.plan_started_at is not None
        else 0.0
    )

    any_failed_call = any(
        (call.outcome or {}).get("status") == "failed"
        for call in state.turn_tool_calls
    )
    if state.handoff is not None or plan.has_failed_step() or any_failed_call:
        return _fail_closed_step(
            plan,
            handoff=state.handoff or HandoffReason.TOOL_FAILED,
        )

    if plan.is_complete():
        return {
            "plan_started_at": None,
            "proposed_tool_call": None,
        }

    current = plan.current_step()
    if current is None or current.status != "pending":
        return _fail_closed_step(plan)

    if active_elapsed >= duration_cap or (
        current.tool_id is not None and len(state.turn_tool_calls) >= max_tool_steps
    ):
        return _fail_closed_step(plan)

    return _dispatch_step(
        state,
        plan,
        state.plan_step_args,
        tool_registry=tool_registry,
        has_retriever=has_retriever,
        initial_updates={},
        extra_trace=[],
    )


def make_planner_node(
    planner: PlannerPort | None = None,
    tool_registry: ToolRegistryPort | None = None,
    *,
    max_plan_steps: int = 2,
    max_tool_steps: int = 2,
    max_plan_duration_seconds: float = 45.0,
    has_retriever: bool = False,
    clock: Callable[[], datetime] | None = None,
) -> Callable[[AgentState], Awaitable[dict[str, Any]]]:
    """Build the LangGraph ``planner`` node around ``PlannerPort`` and ``ToolRegistryPort``."""
    duration_cap = _validate_node_limits(
        max_plan_steps, max_tool_steps, max_plan_duration_seconds
    )

    async def planner_node(state: AgentState) -> dict[str, Any]:
        if state.plan is None:
            return await _handle_initial_entry(
                state,
                planner=planner,
                tool_registry=tool_registry,
                max_plan_steps=max_plan_steps,
                has_retriever=has_retriever,
                clock=clock,
            )
        return _handle_reentry(
            state,
            tool_registry=tool_registry,
            max_tool_steps=max_tool_steps,
            duration_cap=duration_cap,
            has_retriever=has_retriever,
            clock=clock,
        )

    return planner_node


planner = make_planner_node()

__all__ = ["make_planner_node", "planner"]
