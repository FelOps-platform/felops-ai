"""Two-node approval_request and approval_gate orchestration (ADR-0009, Task 3.2).

``approval_request`` runs once when ``policy_check`` returns ``REQUIRE_APPROVAL``:
it freezes parameters, renders a deterministic ``effect_summary``, computes
``expires_at``, appends an ``Approval(status=PENDING)`` snapshot, emits
``approval.required``, and emits the localized holding ``AIMessage`` and
``message.final``.

``approval_gate`` performs zero side effects before calling LangGraph
``interrupt()`` so ``Command(resume=...)`` replay never duplicates
``approval.required`` or resets TTL.  On resume it enforces fail-closed
verification (payload shape, rejection, TTL expiry, ``params_hash`` integrity,
and resume-time ``agent_config`` / effective set / catalog / schema checks).

Import rule: only ``felops.domain``, ``felops.ports``, and orchestrator helpers
(plus ``langchain_core``, ``langgraph``, ``pydantic``, and stdlib) may be
imported here.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from felops.domain._freeze import unfreeze_value
from felops.domain.agent import AgentConfig, AgentRef, StrictAgentConfig
from felops.domain.events import EventType
from felops.domain.policy import Decision, PolicyDecision
from felops.domain.state import AgentState, Approval, ApprovalStatus, TraceEvent
from felops.domain.tools import render_effect_summary
from felops.orchestrator.nodes._message_utils import resolve_expected_language
from felops.orchestrator.nodes._plan_utils import as_utc, fail_active_plan, utc_now
from felops.orchestrator.nodes.tool_selector import compute_params_hash
from felops.ports.tools import ToolRegistryPort

_HOLDING_MESSAGE_EN = (
    "This action requires approval from an authorized team member. "
    "I've submitted the request and will follow up once it's reviewed."
)
_HOLDING_MESSAGE_AR = (
    "يتطلب هذا الإجراء موافقة أحد أعضاء الفريق المخوّلين. "
    "لقد أرسلت الطلب للمراجعة وسأتابع معك فور اتخاذ القرار."
)


def _format_utc_iso(value: datetime) -> str:
    return as_utc(value).isoformat().replace("+00:00", "Z")


def _update_approval(
    pending_approvals: Sequence[Approval],
    approval_id: str,
    status: ApprovalStatus,
    approver_id: str | None,
) -> list[Approval]:
    updated: list[Approval] = []
    for item in pending_approvals:
        if item.approval_id == approval_id:
            updated.append(
                item.model_copy(update={"status": status, "approver_id": approver_id})
            )
        else:
            updated.append(item)
    return updated


def _recompute_effective_tools(
    tool_registry: ToolRegistryPort,
    config: AgentConfig,
    state: AgentState,
) -> dict[str, list[str]]:
    """Compute sorted per-sub-agent effective tool lists for state updates."""
    return {
        sub_id: sorted(ids)
        for sub_id, ids in tool_registry.recompute(
            config,
            agent_id=state.agent_id,
            audience=state.audience,
        ).items()
    }


def _deny_with_resolution(
    state: AgentState,
    approval: Approval,
    *,
    status: ApprovalStatus,
    event_decision: str,
    deny_reason: str,
    approver_id: str | None,
    extra_updates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a fail-closed state update that resolves ``approval`` and emits an event."""
    clean_approver = (
        approver_id.strip()
        if isinstance(approver_id, str) and approver_id.strip()
        else None
    )
    update: dict[str, Any] = {
        "pending_approvals": _update_approval(
            state.pending_approvals,
            approval.approval_id,
            status,
            clean_approver,
        ),
        "execution_trace": [
            TraceEvent(
                event_type=EventType.APPROVAL_RESOLVED.value,
                data={
                    "approval_id": approval.approval_id,
                    "decision": event_decision,
                    "approver_id": clean_approver or "unknown",
                },
            )
        ],
        "selected_tool_call": None,
        "active_approval_id": None,
        "approved_by": None,
        "policy_decision": Decision(
            decision=PolicyDecision.DENY,
            reason=deny_reason,
        ),
        **fail_active_plan(state),
    }
    if extra_updates:
        update.update(extra_updates)
    return update


def _parse_resume_payload(
    resume_value: Any,
    approval_id: str,
) -> tuple[bool, str | None, str | None]:
    """Validate and extract ``(is_valid, decision, approver_id)`` from resume input."""
    if not isinstance(resume_value, Mapping):
        return (False, None, None)

    raw_decision = resume_value.get("decision")
    raw_approver = resume_value.get("approver_id")
    raw_approval_id = resume_value.get("approval_id")
    approver_id = (
        raw_approver.strip()
        if isinstance(raw_approver, str) and raw_approver.strip()
        else None
    )
    approval_id_ok = raw_approval_id is None or (
        isinstance(raw_approval_id, str) and raw_approval_id == approval_id
    )
    if (
        not isinstance(raw_decision, str)
        or raw_decision not in {"approved", "rejected"}
        or approver_id is None
        or not approval_id_ok
    ):
        return (False, None, approver_id)
    return (True, raw_decision, approver_id)


def _resolve_resume_config(
    resume_value: Mapping[str, Any],
    state: AgentState,
    tool_registry: ToolRegistryPort | None,
) -> tuple[bool, AgentConfig | None, dict[str, list[str]] | None, dict[str, Any] | None]:
    """Resolve the active ``agent_config`` and effective tool map once on resume."""
    if "agent_config" not in resume_value:
        active_config = state.agent_config
        effective_tools = (
            _recompute_effective_tools(tool_registry, active_config, state)
            if active_config is not None and tool_registry is not None
            else None
        )
        return (True, active_config, effective_tools, None)

    raw_config = resume_value["agent_config"]
    if isinstance(raw_config, StrictAgentConfig):
        active_config = raw_config.to_agent_config()
    elif isinstance(raw_config, AgentConfig):
        active_config = raw_config.model_copy(deep=True)
    elif isinstance(raw_config, Mapping):
        try:
            active_config = AgentConfig.model_validate(raw_config)
        except ValidationError:
            return (False, None, None, None)
    else:
        return (False, None, None, None)

    config_updates: dict[str, Any] = {"agent_config": active_config.model_copy(deep=True)}
    effective_tools = None
    if tool_registry is not None:
        effective_tools = _recompute_effective_tools(tool_registry, active_config, state)
        config_updates["effective_tools"] = effective_tools
    return (True, active_config, effective_tools, config_updates)


def make_approval_request_node(
    tool_registry: ToolRegistryPort | None = None,
    *,
    approval_ttl_seconds: float = 86_400.0,
    clock: Callable[[], datetime] | None = None,
) -> Callable[[AgentState], dict[str, Any]]:
    """Build the pre-interrupt ``approval_request`` node."""
    if (
        isinstance(approval_ttl_seconds, bool)
        or not math.isfinite(approval_ttl_seconds)
        or approval_ttl_seconds <= 0
    ):
        raise ValueError("approval_ttl_seconds must be a finite positive number")

    def _fail_closed(state: AgentState, reason: str) -> dict[str, Any]:
        return {
            "selected_tool_call": None,
            "policy_decision": Decision(decision=PolicyDecision.DENY, reason=reason),
            "active_approval_id": None,
            "approved_by": None,
            **fail_active_plan(state),
        }

    def approval_request_node(state: AgentState) -> dict[str, Any]:
        call = state.selected_tool_call
        if call is None:
            return _fail_closed(state, state.tool_selection_error or "missing_tool_call")

        decision = state.policy_decision
        if decision is None or decision.decision is not PolicyDecision.REQUIRE_APPROVAL:
            return _fail_closed(state, "approval_not_required")

        if tool_registry is None:
            return _fail_closed(state, "tool_registry_unconfigured")

        if state.agent_config is None:
            return _fail_closed(state, "missing_agent_config")

        spec = tool_registry.get(call.tool_id)
        if spec is None or spec.deprecated:
            return _fail_closed(state, "out_of_effective_set")

        agent_ref = AgentRef(
            agent_id=state.agent_id,
            sub_agent_id=state.sub_agent_id,
            audience=state.audience,
        )
        if call.tool_id not in tool_registry.effective_for(agent_ref, state.agent_config):
            return _fail_closed(state, "out_of_effective_set")

        plain_params = unfreeze_value(call.arguments)
        if not isinstance(plain_params, dict):
            return _fail_closed(state, "approval_params_mismatch")

        try:
            expected_hash = compute_params_hash(plain_params)
        except (TypeError, ValueError):
            return _fail_closed(state, "approval_params_mismatch")

        if call.params_hash != expected_hash:
            return _fail_closed(state, "approval_params_mismatch")

        now = utc_now(clock)
        approval_id = f"apr_{uuid.uuid4().hex}"
        effect_summary = render_effect_summary(spec, plain_params)
        expires_at = now + timedelta(seconds=approval_ttl_seconds)
        expires_at_iso = _format_utc_iso(expires_at)

        approval = Approval(
            approval_id=approval_id,
            call_id=call.call_id,
            tool_id=spec.tool_id,
            action=spec.tool_id,
            integration=spec.connector_id,
            params=plain_params,
            params_hash=expected_hash,
            effect_summary=effect_summary,
            status=ApprovalStatus.PENDING,
            expires_at=expires_at,
            approver_id=None,
        )

        is_arabic = resolve_expected_language(state) == "ar"
        holding_text = _HOLDING_MESSAGE_AR if is_arabic else _HOLDING_MESSAGE_EN
        holding_msg_id = str(uuid.uuid4())
        holding_ai_msg = AIMessage(content=holding_text, id=holding_msg_id)

        approval_required_event = TraceEvent(
            event_type=EventType.APPROVAL_REQUIRED.value,
            data={
                "approval_id": approval_id,
                "action": spec.tool_id,
                "integration": spec.connector_id,
                "params": plain_params,
                "params_hash": expected_hash,
                "effect_summary": effect_summary,
                "expires_at": expires_at_iso,
            },
        )
        holding_final_event = TraceEvent(
            event_type=EventType.MESSAGE_FINAL.value,
            data={
                "message_id": holding_msg_id,
                "text": holding_text,
                "citations": [],
            },
        )

        update: dict[str, Any] = {
            "pending_approvals": [*state.pending_approvals, approval],
            "active_approval_id": approval_id,
            "approved_by": None,
            "messages": [holding_ai_msg],
            "execution_trace": [approval_required_event, holding_final_event],
        }
        if state.plan is not None and state.plan_started_at is not None:
            active_delta = max(
                0.0, (now - as_utc(state.plan_started_at)).total_seconds()
            )
            update["plan_elapsed_seconds"] = state.plan_elapsed_seconds + active_delta
            update["plan_started_at"] = None
        return update

    return approval_request_node


def make_approval_gate_node(
    tool_registry: ToolRegistryPort | None = None,
    *,
    clock: Callable[[], datetime] | None = None,
) -> Callable[[AgentState], dict[str, Any]]:
    """Build the replay-safe ``approval_gate`` node wrapping ``interrupt()``."""

    def approval_gate_node(state: AgentState) -> dict[str, Any]:
        approval = next(
            (
                appr
                for appr in reversed(state.pending_approvals)
                if state.active_approval_id is not None
                and appr.approval_id == state.active_approval_id
                and appr.status is ApprovalStatus.PENDING
            ),
            None,
        )
        call = state.selected_tool_call
        if approval is None:
            return {
                "selected_tool_call": None,
                "policy_decision": Decision(
                    decision=PolicyDecision.DENY,
                    reason="approval_missing",
                ),
                "active_approval_id": None,
                "approved_by": None,
                **fail_active_plan(state),
            }
        if (
            call is None
            or call.call_id != approval.call_id
            or call.tool_id != approval.tool_id
        ):
            deny_reason = "approval_params_mismatch" if call is not None else "approval_missing"
            return _deny_with_resolution(
                state,
                approval,
                status=ApprovalStatus.REJECTED,
                event_decision="rejected",
                deny_reason=deny_reason,
                approver_id=None,
            )

        interrupt_payload = {
            "approval_id": approval.approval_id,
            "call_id": approval.call_id,
            "tool_id": approval.tool_id,
            "action": approval.action,
            "integration": approval.integration,
            "params": unfreeze_value(approval.params),
            "params_hash": approval.params_hash,
            "effect_summary": approval.effect_summary,
            "expires_at": _format_utc_iso(approval.expires_at) if approval.expires_at else None,
        }
        resume_value = interrupt(interrupt_payload)

        # Step A: malformed resume payload check.
        payload_ok, raw_decision, approver_id = _parse_resume_payload(
            resume_value, approval.approval_id
        )
        if not payload_ok or raw_decision is None or approver_id is None:
            return _deny_with_resolution(
                state,
                approval,
                status=ApprovalStatus.REJECTED,
                event_decision="rejected",
                deny_reason="approval_invalid_resume",
                approver_id=approver_id,
            )

        # Step B: explicit rejection (Contract §5.2).
        if raw_decision == "rejected":
            return _deny_with_resolution(
                state,
                approval,
                status=ApprovalStatus.REJECTED,
                event_decision="rejected",
                deny_reason="approval_rejected",
                approver_id=approver_id,
            )

        # Step C: TTL expiry check.
        if approval.expires_at is None:
            return _deny_with_resolution(
                state,
                approval,
                status=ApprovalStatus.EXPIRED,
                event_decision="expired",
                deny_reason="approval_expired",
                approver_id=approver_id,
            )
        resume_now = utc_now(clock)
        if resume_now >= as_utc(approval.expires_at):
            return _deny_with_resolution(
                state,
                approval,
                status=ApprovalStatus.EXPIRED,
                event_decision="expired",
                deny_reason="approval_expired",
                approver_id=approver_id,
            )

        # Step D: params_hash integrity check.
        plain_params = unfreeze_value(approval.params)
        call_params = unfreeze_value(call.arguments)
        if not isinstance(plain_params, dict) or not isinstance(call_params, dict):
            return _deny_with_resolution(
                state,
                approval,
                status=ApprovalStatus.REJECTED,
                event_decision="rejected",
                deny_reason="approval_params_mismatch",
                approver_id=approver_id,
            )
        try:
            h_approval = compute_params_hash(plain_params)
            h_call = compute_params_hash(call_params)
        except (TypeError, ValueError):
            return _deny_with_resolution(
                state,
                approval,
                status=ApprovalStatus.REJECTED,
                event_decision="rejected",
                deny_reason="approval_params_mismatch",
                approver_id=approver_id,
            )
        if not (h_approval == approval.params_hash == call.params_hash == h_call):
            return _deny_with_resolution(
                state,
                approval,
                status=ApprovalStatus.REJECTED,
                event_decision="rejected",
                deny_reason="approval_params_mismatch",
                approver_id=approver_id,
            )

        # Step E: resume-time agent_config, effective tool set E_s, catalog & schema check.
        config_ok, active_config, effective_tools, config_updates = _resolve_resume_config(
            resume_value, state, tool_registry
        )
        if not config_ok:
            return _deny_with_resolution(
                state,
                approval,
                status=ApprovalStatus.REJECTED,
                event_decision="rejected",
                deny_reason="approval_invalid_resume_config",
                approver_id=approver_id,
            )
        if active_config is None or tool_registry is None:
            return _deny_with_resolution(
                state,
                approval,
                status=ApprovalStatus.REJECTED,
                event_decision="rejected",
                deny_reason="approval_tool_revoked",
                approver_id=approver_id,
                extra_updates=config_updates,
            )

        spec = tool_registry.get(approval.tool_id)
        if spec is None or spec.deprecated:
            return _deny_with_resolution(
                state,
                approval,
                status=ApprovalStatus.REJECTED,
                event_decision="rejected",
                deny_reason="approval_tool_revoked",
                approver_id=approver_id,
                extra_updates=config_updates,
            )

        agent_ref = AgentRef(
            agent_id=state.agent_id,
            sub_agent_id=state.sub_agent_id,
            audience=state.audience,
        )
        if approval.tool_id not in tool_registry.effective_for(agent_ref, active_config):
            return _deny_with_resolution(
                state,
                approval,
                status=ApprovalStatus.REJECTED,
                event_decision="rejected",
                deny_reason="approval_tool_revoked",
                approver_id=approver_id,
                extra_updates=config_updates,
            )

        verified_call = call.model_copy(
            update={
                "arguments": plain_params,
                "params_hash": approval.params_hash,
                "connector_id": spec.connector_id,
            },
            deep=True,
        )
        if tool_registry.validate_args(verified_call):
            return _deny_with_resolution(
                state,
                approval,
                status=ApprovalStatus.REJECTED,
                event_decision="rejected",
                deny_reason="approval_tool_revoked",
                approver_id=approver_id,
                extra_updates=config_updates,
            )

        # Step F: approved and verified.
        approved_update: dict[str, Any] = {
            "pending_approvals": _update_approval(
                state.pending_approvals,
                approval.approval_id,
                ApprovalStatus.APPROVED,
                approver_id,
            ),
            "execution_trace": [
                TraceEvent(
                    event_type=EventType.APPROVAL_RESOLVED.value,
                    data={
                        "approval_id": approval.approval_id,
                        "decision": "approved",
                        "approver_id": approver_id,
                    },
                )
            ],
            "agent_config": active_config.model_copy(deep=True),
            "effective_tools": effective_tools if effective_tools is not None else {},
            "selected_tool_call": verified_call,
            "policy_decision": Decision(
                decision=PolicyDecision.ALLOW,
                reason=f"approved:{approval.approval_id}",
            ),
            "approved_by": approver_id,
            "active_approval_id": None,
        }
        if state.plan is not None:
            approved_update["plan_started_at"] = resume_now
        return approved_update

    return approval_gate_node


approval_request = make_approval_request_node()
approval_gate = make_approval_gate_node()

__all__ = [
    "approval_gate",
    "approval_request",
    "make_approval_gate_node",
    "make_approval_request_node",
]
