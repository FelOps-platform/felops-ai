"""Tests for Policy Engine v1 (tasks 2.3 and 3.3, §4 Policy).

Covers both rules in order:

1. Allowlist — the active sub-agent's effective tool set (missing config,
   deselected, unknown to the catalog, absent from manifest, deprecated,
   wrong sub-agent, or wrong audience all return ``DENY``).
2. Approval — per-(agent, tool) ``requires_approval`` checked after the
   allowlist, so losing effective access also revokes pending approval.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from felops.domain.agent import AgentConfig, AgentRef, AgentToolConfig, SubAgentSpec
from felops.domain.policy import Decision, PolicyDecision
from felops.domain.tools import CatalogSnapshot, ToolCall
from felops.ports.policy import PolicyEvaluator
from felops.services.policy import PolicyEngine
from felops.services.tool_registry import ToolRegistry, load_subagent_specs

_ROOT = Path(__file__).resolve().parents[3]
_CATALOG_PATH = _ROOT / "fixtures" / "catalog" / "catalog.json"
_MANIFEST_DIR = _ROOT / "config" / "subagents"
_TOOL_IDS = (
    "lookup_order",
    "refund_order",
    "send_invoice",
    "get_invoice",
    "create_case",
    "get_case",
)


def _catalog_payload() -> dict[str, Any]:
    return json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))


def _registry() -> ToolRegistry:
    return ToolRegistry(
        CatalogSnapshot.model_validate(_catalog_payload()),
        load_subagent_specs(_MANIFEST_DIR),
    )


def _config(*tool_ids: str, approval: str | tuple[str, ...] = ()) -> AgentConfig:
    approved = {approval} if isinstance(approval, str) else set(approval)
    unknown = approved - set(tool_ids)
    if unknown:
        raise ValueError(f"approval ids must also be selected: {sorted(unknown)}")
    return AgentConfig(
        tools=[
            AgentToolConfig(tool_id=tool_id, requires_approval=tool_id in approved)
            for tool_id in tool_ids
        ]
    )


def _call(tool_id: str) -> ToolCall:
    return ToolCall(tool_id=tool_id, idem_key="idem-policy")


_AGENT_REF = AgentRef(agent_id="agent-1")


def test_call_inside_the_effective_set_is_allowed() -> None:
    verdict = PolicyEngine(_registry()).evaluate(
        _call("lookup_order"), _AGENT_REF, _config(*_TOOL_IDS)
    )

    assert verdict.decision is PolicyDecision.ALLOW
    assert verdict.reason == "in_effective_set"


def test_deselected_tool_is_denied() -> None:
    verdict = PolicyEngine(_registry()).evaluate(
        _call("refund_order"), _AGENT_REF, _config("lookup_order", "get_invoice")
    )

    assert verdict.decision is PolicyDecision.DENY
    assert verdict.reason == "out_of_effective_set"


def test_unknown_tool_is_denied() -> None:
    verdict = PolicyEngine(_registry()).evaluate(
        _call("delete_everything"), _AGENT_REF, _config(*_TOOL_IDS)
    )

    assert verdict.decision is PolicyDecision.DENY
    assert verdict.reason == "out_of_effective_set"


def test_tool_outside_the_manifest_is_denied() -> None:
    agent_ref = AgentRef(agent_id="agent-1", sub_agent_id="billing")

    verdict = PolicyEngine(_registry()).evaluate(
        _call("refund_order"), agent_ref, _config(*_TOOL_IDS)
    )

    assert verdict.decision is PolicyDecision.DENY
    assert verdict.reason == "out_of_effective_set"


def test_registered_subagent_excluding_selected_catalog_tool_is_denied() -> None:
    registry = ToolRegistry(
        CatalogSnapshot.model_validate(_catalog_payload()),
        {
            "customer_support": SubAgentSpec(
                sub_agent_id="customer_support",
                predefined_tool_ids=("lookup_order",),
            )
        },
    )
    engine = PolicyEngine(registry)
    config = _config("lookup_order", "refund_order")

    allowed = engine.evaluate(_call("lookup_order"), _AGENT_REF, config)
    denied = engine.evaluate(_call("refund_order"), _AGENT_REF, config)

    assert allowed.decision is PolicyDecision.ALLOW
    assert allowed.reason == "in_effective_set"
    assert denied.decision is PolicyDecision.DENY
    assert denied.reason == "out_of_effective_set"


def test_deprecated_tool_is_denied() -> None:
    payload = _catalog_payload()
    for tool in payload["tools"]:
        if tool["tool_id"] == "refund_order":
            tool["deprecated"] = True
    registry = ToolRegistry(
        CatalogSnapshot.model_validate(payload), load_subagent_specs(_MANIFEST_DIR)
    )

    verdict = PolicyEngine(registry).evaluate(
        _call("refund_order"), _AGENT_REF, _config(*_TOOL_IDS)
    )

    assert verdict.decision is PolicyDecision.DENY
    assert verdict.reason == "out_of_effective_set"


def test_audience_mismatch_is_denied() -> None:
    agent_ref = AgentRef(agent_id="agent-1", audience="internal")

    verdict = PolicyEngine(_registry()).evaluate(
        _call("lookup_order"), agent_ref, _config(*_TOOL_IDS)
    )

    assert verdict.decision is PolicyDecision.DENY
    assert verdict.reason == "out_of_effective_set"


def test_empty_user_selection_denies_call() -> None:
    verdict = PolicyEngine(_registry()).evaluate(_call("lookup_order"), _AGENT_REF, _config())

    assert verdict.decision is PolicyDecision.DENY
    assert verdict.reason == "out_of_effective_set"


def test_tool_missing_from_catalog_is_denied() -> None:
    payload = _catalog_payload()
    payload["tools"] = [tool for tool in payload["tools"] if tool["tool_id"] != "refund_order"]
    registry = ToolRegistry(
        CatalogSnapshot.model_validate(payload), load_subagent_specs(_MANIFEST_DIR)
    )

    verdict = PolicyEngine(registry).evaluate(
        _call("refund_order"), _AGENT_REF, _config(*_TOOL_IDS)
    )

    assert verdict.decision is PolicyDecision.DENY
    assert verdict.reason == "out_of_effective_set"


def test_catalog_replacement_immediately_revokes_removed_or_deprecated_tool() -> None:
    registry = _registry()
    engine = PolicyEngine(registry)
    config = _config(*_TOOL_IDS)

    assert (
        engine.evaluate(_call("refund_order"), _AGENT_REF, config).decision is PolicyDecision.ALLOW
    )

    updated_payload = _catalog_payload()
    for tool in updated_payload["tools"]:
        if tool["tool_id"] == "refund_order":
            tool["deprecated"] = True
    registry.apply_catalog(updated_payload)

    after_deprecation = engine.evaluate(_call("refund_order"), _AGENT_REF, config)
    assert after_deprecation.decision is PolicyDecision.DENY
    assert after_deprecation.reason == "out_of_effective_set"

    removed_payload = _catalog_payload()
    removed_payload["tools"] = [
        tool for tool in removed_payload["tools"] if tool["tool_id"] != "send_invoice"
    ]
    registry.apply_catalog(removed_payload)

    after_removal = engine.evaluate(_call("send_invoice"), _AGENT_REF, config)
    assert after_removal.decision is PolicyDecision.DENY
    assert after_removal.reason == "out_of_effective_set"


def test_per_request_agent_config_change_revokes_deselected_tool() -> None:
    engine = PolicyEngine(_registry())

    first = engine.evaluate(
        _call("refund_order"), _AGENT_REF, _config("lookup_order", "refund_order")
    )
    second = engine.evaluate(_call("refund_order"), _AGENT_REF, _config("lookup_order"))

    assert first.decision is PolicyDecision.ALLOW
    assert second.decision is PolicyDecision.DENY
    assert second.reason == "out_of_effective_set"


def test_missing_agent_config_fails_closed() -> None:
    verdict = PolicyEngine(_registry()).evaluate(_call("lookup_order"), _AGENT_REF, None)

    assert verdict.decision is PolicyDecision.DENY
    assert verdict.reason == "missing_agent_config"


def test_decision_and_policy_decision_invariants() -> None:
    assert PolicyDecision.ALLOW == "allow"
    assert PolicyDecision.REQUIRE_APPROVAL == "require_approval"
    assert PolicyDecision.DENY == "deny"

    decision = Decision(decision=PolicyDecision.ALLOW, reason="  in_effective_set  ")
    assert decision.reason == "in_effective_set"

    with pytest.raises(ValidationError):
        decision.reason = "changed"  # type: ignore[misc]

    for bad_reason in ("", "   "):
        with pytest.raises(ValidationError):
            Decision(decision=PolicyDecision.DENY, reason=bad_reason)


def test_policy_engine_conforms_to_policy_evaluator_protocol() -> None:
    assert isinstance(PolicyEngine(_registry()), PolicyEvaluator)


def test_every_selected_tool_is_allowed() -> None:
    engine = PolicyEngine(_registry())

    decisions = {
        tool_id: engine.evaluate(_call(tool_id), _AGENT_REF, _config(*_TOOL_IDS)).decision
        for tool_id in _TOOL_IDS
    }

    assert set(decisions.values()) == {PolicyDecision.ALLOW}


# ---------------------------------------------------------------------------
# requires_approval (task 3.3)
# ---------------------------------------------------------------------------


def test_requires_approval_returns_require_approval() -> None:
    verdict = PolicyEngine(_registry()).evaluate(
        _call("refund_order"),
        _AGENT_REF,
        _config(*_TOOL_IDS, approval="refund_order"),
    )

    assert verdict.decision is PolicyDecision.REQUIRE_APPROVAL
    assert verdict.reason == "requires_approval"


def test_requires_approval_does_not_affect_other_tools() -> None:
    engine = PolicyEngine(_registry())
    config = _config(*_TOOL_IDS, approval="refund_order")

    lookup = engine.evaluate(_call("lookup_order"), _AGENT_REF, config)
    refund = engine.evaluate(_call("refund_order"), _AGENT_REF, config)

    assert lookup.decision is PolicyDecision.ALLOW
    assert refund.decision is PolicyDecision.REQUIRE_APPROVAL


def test_removing_the_tool_revokes_its_approval() -> None:
    """Removing a tool from S removes it from E, so a pending approval is void."""
    engine = PolicyEngine(_registry())
    approved = _config(*_TOOL_IDS, approval="refund_order")
    revoked = _config("lookup_order")

    assert (
        engine.evaluate(_call("refund_order"), _AGENT_REF, approved).decision
        is PolicyDecision.REQUIRE_APPROVAL
    )
    verdict = engine.evaluate(_call("refund_order"), _AGENT_REF, revoked)
    assert verdict.decision is PolicyDecision.DENY
    assert verdict.reason == "out_of_effective_set"


def test_allowlist_wins_over_approval_for_a_deprecated_tool() -> None:
    payload = _catalog_payload()
    for tool in payload["tools"]:
        if tool["tool_id"] == "refund_order":
            tool["deprecated"] = True
    registry = ToolRegistry(
        CatalogSnapshot.model_validate(payload), load_subagent_specs(_MANIFEST_DIR)
    )

    verdict = PolicyEngine(registry).evaluate(
        _call("refund_order"),
        _AGENT_REF,
        _config(*_TOOL_IDS, approval="refund_order"),
    )

    assert verdict.decision is PolicyDecision.DENY
    assert verdict.reason == "out_of_effective_set"


def test_approval_applies_to_every_sub_agent_holding_the_tool() -> None:
    """requires_approval is per (agent, tool), not per sub-agent (§4.1 inv. 5)."""
    subagents = load_subagent_specs(_MANIFEST_DIR)
    subagents["billing"] = SubAgentSpec(
        sub_agent_id="billing",
        predefined_tool_ids=("lookup_order", "refund_order"),
    )
    engine = PolicyEngine(
        ToolRegistry(CatalogSnapshot.model_validate(_catalog_payload()), subagents)
    )
    config = _config(*_TOOL_IDS, approval="refund_order")

    for sub_agent_id in ("customer_support", "billing"):
        verdict = engine.evaluate(
            _call("refund_order"),
            AgentRef(agent_id="agent-1", sub_agent_id=sub_agent_id),
            config,
        )
        assert verdict.decision is PolicyDecision.REQUIRE_APPROVAL, sub_agent_id
        assert verdict.reason == "requires_approval"


def test_requires_approval_is_ignored_when_the_sub_agent_lacks_the_tool() -> None:
    subagents = load_subagent_specs(_MANIFEST_DIR)
    subagents["customer_support"] = subagents["customer_support"].model_copy(
        update={"predefined_tool_ids": ("lookup_order",)}
    )
    registry = ToolRegistry(CatalogSnapshot.model_validate(_catalog_payload()), subagents)

    verdict = PolicyEngine(registry).evaluate(
        _call("refund_order"),
        _AGENT_REF,
        _config(*_TOOL_IDS, approval="refund_order"),
    )

    assert verdict.decision is PolicyDecision.DENY
    assert verdict.reason == "out_of_effective_set"


def test_allowlist_wins_over_approval_on_audience_mismatch() -> None:
    agent_ref = AgentRef(agent_id="agent-1", audience="internal")

    verdict = PolicyEngine(_registry()).evaluate(
        _call("lookup_order"),
        agent_ref,
        _config(*_TOOL_IDS, approval="lookup_order"),
    )

    assert verdict.decision is PolicyDecision.DENY
    assert verdict.reason == "out_of_effective_set"


def test_allowlist_wins_over_approval_for_unknown_sub_agent() -> None:
    agent_ref = AgentRef(agent_id="agent-1", sub_agent_id="billing")

    verdict = PolicyEngine(_registry()).evaluate(
        _call("refund_order"),
        agent_ref,
        _config(*_TOOL_IDS, approval="refund_order"),
    )

    assert verdict.decision is PolicyDecision.DENY
    assert verdict.reason == "out_of_effective_set"


def test_allowlist_wins_over_approval_when_tool_missing_from_catalog() -> None:
    payload = _catalog_payload()
    payload["tools"] = [tool for tool in payload["tools"] if tool["tool_id"] != "refund_order"]
    registry = ToolRegistry(
        CatalogSnapshot.model_validate(payload), load_subagent_specs(_MANIFEST_DIR)
    )

    verdict = PolicyEngine(registry).evaluate(
        _call("refund_order"),
        _AGENT_REF,
        _config(*_TOOL_IDS, approval="refund_order"),
    )

    assert verdict.decision is PolicyDecision.DENY
    assert verdict.reason == "out_of_effective_set"


def test_catalog_replacement_revokes_approval_for_deprecated_or_removed_tool() -> None:
    registry = _registry()
    engine = PolicyEngine(registry)
    config = _config(*_TOOL_IDS, approval=("refund_order", "send_invoice"))

    assert (
        engine.evaluate(_call("refund_order"), _AGENT_REF, config).decision
        is PolicyDecision.REQUIRE_APPROVAL
    )
    assert (
        engine.evaluate(_call("send_invoice"), _AGENT_REF, config).decision
        is PolicyDecision.REQUIRE_APPROVAL
    )

    deprecated_payload = _catalog_payload()
    for tool in deprecated_payload["tools"]:
        if tool["tool_id"] == "refund_order":
            tool["deprecated"] = True
    registry.apply_catalog(deprecated_payload)

    after_dep = engine.evaluate(_call("refund_order"), _AGENT_REF, config)
    assert after_dep.decision is PolicyDecision.DENY
    assert after_dep.reason == "out_of_effective_set"

    removed_payload = _catalog_payload()
    removed_payload["tools"] = [
        tool for tool in removed_payload["tools"] if tool["tool_id"] != "send_invoice"
    ]
    registry.apply_catalog(removed_payload)

    after_rem = engine.evaluate(_call("send_invoice"), _AGENT_REF, config)
    assert after_rem.decision is PolicyDecision.DENY
    assert after_rem.reason == "out_of_effective_set"


@pytest.mark.parametrize("flags", [(False, True), (True, False)])
def test_duplicate_tool_entries_fail_safe_to_require_approval(flags: tuple[bool, bool]) -> None:
    config = AgentConfig(
        tools=[AgentToolConfig(tool_id="refund_order", requires_approval=flag) for flag in flags]
    )

    verdict = PolicyEngine(_registry()).evaluate(_call("refund_order"), _AGENT_REF, config)

    assert verdict.decision is PolicyDecision.REQUIRE_APPROVAL
    assert verdict.reason == "requires_approval"


def test_multiple_approval_tools_and_per_request_toggle() -> None:
    engine = PolicyEngine(_registry())
    gated_config = _config(*_TOOL_IDS, approval=("refund_order", "send_invoice"))

    assert (
        engine.evaluate(_call("refund_order"), _AGENT_REF, gated_config).decision
        is PolicyDecision.REQUIRE_APPROVAL
    )
    assert (
        engine.evaluate(_call("send_invoice"), _AGENT_REF, gated_config).decision
        is PolicyDecision.REQUIRE_APPROVAL
    )
    assert (
        engine.evaluate(_call("lookup_order"), _AGENT_REF, gated_config).decision
        is PolicyDecision.ALLOW
    )

    ungated_config = _config(*_TOOL_IDS, approval="send_invoice")
    toggled = engine.evaluate(_call("refund_order"), _AGENT_REF, ungated_config)
    assert toggled.decision is PolicyDecision.ALLOW
    assert toggled.reason == "in_effective_set"


def test_mock_backend_agent_config_fixture_parity() -> None:
    fixture_path = _ROOT / "mocks" / "mock_backend" / "fixtures" / "agent_config.json"
    config = AgentConfig.model_validate(json.loads(fixture_path.read_text(encoding="utf-8")))
    engine = PolicyEngine(_registry())

    lookup = engine.evaluate(_call("lookup_order"), _AGENT_REF, config)
    invoice = engine.evaluate(_call("send_invoice"), _AGENT_REF, config)
    refund = engine.evaluate(_call("refund_order"), _AGENT_REF, config)

    assert lookup.decision is PolicyDecision.ALLOW
    assert lookup.reason == "in_effective_set"
    assert invoice.decision is PolicyDecision.REQUIRE_APPROVAL
    assert invoice.reason == "requires_approval"
    assert refund.decision is PolicyDecision.DENY
    assert refund.reason == "out_of_effective_set"
