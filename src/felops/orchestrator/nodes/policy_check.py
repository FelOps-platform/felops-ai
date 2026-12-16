"""policy_check node — evaluate the selected call against policy (§6.2, §4 Policy).

The decision comes from the injected ``PolicyEvaluator``; this node adds only
the fail-closed guards: a call that never made it through ``tool_selector``, or
a missing evaluator, is a ``DENY``.  ``REQUIRE_APPROVAL`` is routed to
``approval_request`` and ``approval_gate`` (ADR-0009).

Import rule: only felops.domain and felops.ports are imported here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from felops.domain.agent import AgentRef
from felops.domain.policy import Decision, PolicyDecision
from felops.domain.state import AgentState
from felops.orchestrator.nodes._plan_utils import fail_active_plan
from felops.ports.policy import PolicyEvaluator


def _deny(state: AgentState, reason: str) -> dict[str, Any]:
    return {
        "policy_decision": Decision(decision=PolicyDecision.DENY, reason=reason),
        **fail_active_plan(state),
    }


def make_policy_check_node(
    policy_evaluator: PolicyEvaluator | None = None,
) -> Callable[[AgentState], dict[str, Any]]:
    """Build the policy_check node around an optional ``PolicyEvaluator``."""

    def policy_check_node(state: AgentState) -> dict[str, Any]:
        call = state.selected_tool_call
        if call is None:
            return _deny(state, state.tool_selection_error or "missing_tool_call")
        if policy_evaluator is None:
            return _deny(state, "policy_unconfigured")
        agent_ref = AgentRef(
            agent_id=state.agent_id,
            sub_agent_id=state.sub_agent_id,
            audience=state.audience,
        )
        decision = policy_evaluator.evaluate(call, agent_ref, state.agent_config)
        update: dict[str, Any] = {"policy_decision": decision}
        if decision.decision is PolicyDecision.DENY:
            update.update(fail_active_plan(state))
        return update

    return policy_check_node


policy_check = make_policy_check_node()
