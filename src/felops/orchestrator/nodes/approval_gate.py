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
from datetime import datetime, timedelta, timezone
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from felops.domain.agent import AgentConfig, AgentRef
from felops.domain.events import EventType
from felops.domain.policy import Decision, PolicyDecision
from felops.domain.state import AgentState, Approval, ApprovalStatus, TraceEvent
from felops.domain.tools import render_effect_summary
from felops.orchestrator.nodes._message_utils import is_arabic_conversation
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


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _utc_now(clock: Callable[[], datetime] | None) -> datetime:
    now = clock() if clock is not None else datetime.now(timezone.utc)
    return _as_utc(now)


def _format_utc_iso(value: datetime) -> str:
    return _as_utc(value).isoformat().replace("+00:00", "Z")


def _unfreeze(value: Any) -> Any:
    """Recursively convert frozen/immutable containers back to plain JSON primitives."""
    if isinstance(value, Mapping):
        return {str(key): _unfreeze(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_unfreeze(item) for item in value]
    return value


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

    def _fail_closed(reason: str) -> dict[str, Any]:
        return {
            "selected_tool_call": None,
            "policy_decision": Decision(decision=PolicyDecision.DENY, reason=reason),
            "active_approval_id": None,
            "approved_by": None,
        }

    def approval_request_node(state: AgentState) -> dict[str, Any]:
        call = state.selected_tool_call
        if call is None:
            return _fail_closed(state.tool_selection_error or "missing_tool_call")

        decision = state.policy_decision
        if decision is None or decision.decision is not PolicyDecision.REQUIRE_APPROVAL:
            return _fail_closed("approval_not_required")

        if tool_registry is None:
            return _fail_closed("tool_registry_unconfigured")

        if state.agent_config is None:
            return _fail_closed("missing_agent_config")

        spec = tool_registry.get(call.tool_id)
        if spec is None or spec.deprecated:
            return _fail_closed("out_of_effective_set")

        plain_params = _unfreeze(call.arguments)
        if not isinstance(plain_params, dict):
            return _fail_closed("approval_params_mismatch")

        try:
            expected_hash = compute_params_hash(plain_params)
        except (TypeError, ValueError):
            return _fail_closed("approval_params_mismatch")

        if call.params_hash != expected_hash:
            return _fail_closed("approval_params_mismatch")

        approval_id = f"apr_{uuid.uuid4().hex}"
        effect_summary = render_effect_summary(spec, plain_params)
        expires_at = _utc_now(clock) + timedelta(seconds=approval_ttl_seconds)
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

        holding_text = (
            _HOLDING_MESSAGE_AR if is_arabic_conversation(state) else _HOLDING_MESSAGE_EN
        )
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

        return {
            "pending_approvals": [*state.pending_approvals, approval],
            "active_approval_id": approval_id,
            "approved_by": None,
            "messages": [holding_ai_msg],
            "execution_trace": [approval_required_event, holding_final_event],
        }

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
        if (
            approval is None
            or call is None
            or call.call_id != approval.call_id
            or call.tool_id != approval.tool_id
        ):
            return {
                "selected_tool_call": None,
                "policy_decision": Decision(
                    decision=PolicyDecision.DENY,
                    reason="approval_missing",
                ),
                "active_approval_id": None,
                "approved_by": None,
            }

        interrupt_payload = {
            "approval_id": approval.approval_id,
            "call_id": approval.call_id,
            "tool_id": approval.tool_id,
            "action": approval.action,
            "integration": approval.integration,
            "params": _unfreeze(approval.params),
            "params_hash": approval.params_hash,
            "effect_summary": approval.effect_summary,
            "expires_at": _format_utc_iso(approval.expires_at) if approval.expires_at else None,
        }
        resume_value = interrupt(interrupt_payload)

        def _fail_closed(
            status: ApprovalStatus,
            event_decision: str,
            deny_reason: str,
            approver_id: str | None,
            *,
            extra_updates: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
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
            }
            if extra_updates:
                update.update(extra_updates)
            return update

        # Step A: malformed resume payload check.
        if not isinstance(resume_value, Mapping):
            return _fail_closed(
                ApprovalStatus.REJECTED,
                "rejected",
                "approval_invalid_resume",
                None,
            )

        raw_decision = resume_value.get("decision")
        raw_approver = resume_value.get("approver_id")
        raw_approval_id = resume_value.get("approval_id")
        approver_id = (
            raw_approver.strip()
            if isinstance(raw_approver, str) and raw_approver.strip()
            else None
        )
        approval_id_ok = raw_approval_id is None or (
            isinstance(raw_approval_id, str) and raw_approval_id == approval.approval_id
        )
        if (
            not isinstance(raw_decision, str)
            or raw_decision not in {"approved", "rejected"}
            or approver_id is None
            or not approval_id_ok
        ):
            return _fail_closed(
                ApprovalStatus.REJECTED,
                "rejected",
                "approval_invalid_resume",
                approver_id,
            )

        # Step B: explicit rejection (Contract §5.2).
        if raw_decision == "rejected":
            return _fail_closed(
                ApprovalStatus.REJECTED,
                "rejected",
                "approval_rejected",
                approver_id,
            )

        # Step C: TTL expiry check.
        if approval.expires_at is None or _utc_now(clock) >= _as_utc(approval.expires_at):
            return _fail_closed(
                ApprovalStatus.EXPIRED,
                "expired",
                "approval_expired",
                approver_id,
            )

        # Step D: params_hash integrity check.
        plain_params = _unfreeze(approval.params)
        call_params = _unfreeze(call.arguments)
        if not isinstance(plain_params, dict) or not isinstance(call_params, dict):
            return _fail_closed(
                ApprovalStatus.REJECTED,
                "rejected",
                "approval_params_mismatch",
                approver_id,
            )
        try:
            h_approval = compute_params_hash(plain_params)
            h_call = compute_params_hash(call_params)
        except (TypeError, ValueError):
            return _fail_closed(
                ApprovalStatus.REJECTED,
                "rejected",
                "approval_params_mismatch",
                approver_id,
            )
        if not (h_approval == approval.params_hash == call.params_hash == h_call):
            return _fail_closed(
                ApprovalStatus.REJECTED,
                "rejected",
                "approval_params_mismatch",
                approver_id,
            )

        # Step E: resume-time agent_config, effective tool set E_s, catalog & schema check.
        config_updates: dict[str, Any] = {}
        if "agent_config" in resume_value:
            raw_config = resume_value["agent_config"]
            if isinstance(raw_config, AgentConfig):
                active_config: AgentConfig | None = raw_config.model_copy(deep=True)
            elif isinstance(raw_config, Mapping):
                try:
                    active_config = AgentConfig.model_validate(raw_config)
                except ValidationError:
                    return _fail_closed(
                        ApprovalStatus.REJECTED,
                        "rejected",
                        "approval_tool_revoked",
                        approver_id,
                    )
            else:
                return _fail_closed(
                    ApprovalStatus.REJECTED,
                    "rejected",
                    "approval_tool_revoked",
                    approver_id,
                )
            config_updates["agent_config"] = active_config.model_copy(deep=True)
            if tool_registry is not None:
                config_updates["effective_tools"] = {
                    sub_id: sorted(ids)
                    for sub_id, ids in tool_registry.recompute(
                        active_config,
                        agent_id=state.agent_id,
                        audience=state.audience,
                    ).items()
                }
        else:
            active_config = state.agent_config

        if active_config is None or tool_registry is None:
            return _fail_closed(
                ApprovalStatus.REJECTED,
                "rejected",
                "approval_tool_revoked",
                approver_id,
                extra_updates=config_updates or None,
            )

        spec = tool_registry.get(approval.tool_id)
        if spec is None or spec.deprecated:
            return _fail_closed(
                ApprovalStatus.REJECTED,
                "rejected",
                "approval_tool_revoked",
                approver_id,
                extra_updates=config_updates or None,
            )

        agent_ref = AgentRef(
            agent_id=state.agent_id,
            sub_agent_id=state.sub_agent_id,
            audience=state.audience,
        )
        if approval.tool_id not in tool_registry.effective_for(agent_ref, active_config):
            return _fail_closed(
                ApprovalStatus.REJECTED,
                "rejected",
                "approval_tool_revoked",
                approver_id,
                extra_updates=config_updates or None,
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
            return _fail_closed(
                ApprovalStatus.REJECTED,
                "rejected",
                "approval_tool_revoked",
                approver_id,
                extra_updates=config_updates or None,
            )

        # Step F: approved and verified.
        effective_tools = {
            sub_id: sorted(ids)
            for sub_id, ids in tool_registry.recompute(
                active_config,
                agent_id=state.agent_id,
                audience=state.audience,
            ).items()
        }
        return {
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
            "effective_tools": effective_tools,
            "selected_tool_call": verified_call,
            "policy_decision": Decision(
                decision=PolicyDecision.ALLOW,
                reason=f"approved:{approval.approval_id}",
            ),
            "approved_by": approver_id,
            "active_approval_id": None,
        }

    return approval_gate_node


approval_request = make_approval_request_node()
approval_gate = make_approval_gate_node()

__all__ = [
    "approval_gate",
    "approval_request",
    "make_approval_gate_node",
    "make_approval_request_node",
]
