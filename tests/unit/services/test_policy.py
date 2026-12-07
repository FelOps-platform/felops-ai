"""Tests for Policy Engine v0 (task 2.3, §4 Policy).

The allowlist is the active sub-agent's effective tool set, so this suite
covers each way a call can fall outside it: deselected, unknown to the
catalog, deprecated, wrong sub-agent or wrong audience.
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


def _config(*tool_ids: str) -> AgentConfig:
    return AgentConfig(tools=[AgentToolConfig(tool_id=tool_id) for tool_id in tool_ids])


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
