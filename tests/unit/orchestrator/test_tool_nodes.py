"""Unit tests for the Graph v2 tool_selector, policy_check and executor nodes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph

from felops.domain.agent import AgentConfig, AgentToolConfig, HandoffReason
from felops.domain.events import EventType
from felops.domain.policy import Decision, PolicyDecision
from felops.domain.state import AgentState, TraceEvent
from felops.domain.tools import (
    CatalogSnapshot,
    ProposedToolCall,
    ToolCall,
    ToolError,
    ToolOutcome,
    ToolResult,
)
from felops.orchestrator.nodes.executor import make_executor_node
from felops.orchestrator.nodes.policy_check import make_policy_check_node
from felops.orchestrator.nodes.tool_selector import (
    compute_idem_key,
    compute_params_hash,
    make_tool_selector_node,
)
from felops.ports.tools import ToolExecutor, ToolRegistryPort
from felops.services.executor import Executor
from felops.services.policy import PolicyEngine
from felops.services.tool_registry import ToolRegistry, load_subagent_specs

_ROOT = Path(__file__).resolve().parents[3]
_CATALOG = _ROOT / "fixtures" / "catalog" / "catalog.json"
_MANIFESTS = _ROOT / "config" / "subagents"


def _registry(**overrides: Any) -> ToolRegistry:
    payload = json.loads(_CATALOG.read_text(encoding="utf-8"))
    for tool in payload["tools"]:
        if tool["tool_id"] in overrides:
            tool.update(overrides[tool["tool_id"]])
    return ToolRegistry(CatalogSnapshot.model_validate(payload), load_subagent_specs(_MANIFESTS))


def _config(*tools: tuple[str, bool]) -> AgentConfig:
    return AgentConfig(
        tools=[AgentToolConfig(tool_id=t, requires_approval=a) for t, a in tools]
    )


def _state(**kwargs: Any) -> AgentState:
    base: dict[str, Any] = {
        "workspace_id": "ws-1",
        "agent_id": "agent-1",
        "conversation_id": "conv-1",
        "agent_config": _config(("lookup_order", False), ("send_invoice", True)),
    }
    base.update(kwargs)
    return AgentState(**base)


def _proposed(tool_id: str = "lookup_order", **arguments: Any) -> ProposedToolCall:
    return ProposedToolCall(call_id="call-1", tool_id=tool_id, arguments=arguments)


# -- ports -----------------------------------------------------------------


def test_real_services_satisfy_the_tool_ports() -> None:
    registry = _registry()
    assert isinstance(registry, ToolRegistryPort)
    assert isinstance(Executor(registry, object()), ToolExecutor)  # type: ignore[arg-type]


# -- tool_selector ---------------------------------------------------------


def test_selector_builds_a_catalog_bound_call() -> None:
    node = make_tool_selector_node(_registry())
    update = node(_state(proposed_tool_call=_proposed(order_number="#1042")))

    call = update["selected_tool_call"]
    assert call.tool_id == "lookup_order"
    assert call.connector_id == "shopify"
    assert call.call_id == "call-1"
    assert call.params_hash == compute_params_hash({"order_number": "#1042"})
    assert call.params_hash.startswith("sha256:")
    assert call.idem_key.startswith("sha256:")
    assert update["tool_selection_error"] is None
    assert update["proposed_tool_call"] is None


def test_params_hash_is_canonical_and_idem_key_is_unique_per_attempt() -> None:
    assert compute_params_hash({"a": 1, "b": 2}) == compute_params_hash({"b": 2, "a": 1})
    kwargs = {
        "workspace_id": "w",
        "conversation_id": "c",
        "call_id": "k",
        "tool_id": "lookup_order",
        "params_hash": "sha256:x",
    }
    assert compute_idem_key(**kwargs) != compute_idem_key(**kwargs)


@pytest.mark.parametrize(
    ("state_kwargs", "registry", "reason"),
    [
        ({}, _registry(), "missing_tool_call"),
        (
            {"proposed_tool_call": _proposed(order_number="#1042")},
            None,
            "tool_registry_unconfigured",
        ),
        (
            {
                "proposed_tool_call": _proposed(order_number="#1042"),
                "agent_config": None,
            },
            _registry(),
            "missing_agent_config",
        ),
        (
            {"proposed_tool_call": _proposed("refund_order", order_number="#1042")},
            _registry(),
            "out_of_effective_set",
        ),
        (
            {"proposed_tool_call": _proposed("delete_everything")},
            _registry(),
            "out_of_effective_set",
        ),
        (
            {"proposed_tool_call": _proposed(order_number="#1042")},
            _registry(lookup_order={"deprecated": True}),
            "out_of_effective_set",
        ),
        (
            {"proposed_tool_call": _proposed(order_number="not-a-number")},
            _registry(),
            "invalid_arguments",
        ),
        (
            {"proposed_tool_call": _proposed(order_number="#1042", extra="x")},
            _registry(),
            "invalid_arguments",
        ),
    ],
)
def test_selector_fails_closed(state_kwargs: dict[str, Any], registry: Any, reason: str) -> None:
    update = make_tool_selector_node(registry)(_state(**state_kwargs))

    assert update["selected_tool_call"] is None
    assert update["tool_selection_error"] == reason
    assert update["proposed_tool_call"] is None


def test_selector_never_logs_raw_arguments(caplog: pytest.LogCaptureFixture) -> None:
    secret = "sara.private@example.com"
    node = make_tool_selector_node(_registry())
    with caplog.at_level("DEBUG"):
        node(_state(proposed_tool_call=_proposed(order_number=secret)))
    assert secret not in caplog.text


def test_selector_rejects_same_turn_duplicate_succeeded_call() -> None:
    params_hash = compute_params_hash({"order_number": "#1042"})
    prior = ToolCall(
        call_id="call-prev",
        tool_id="lookup_order",
        arguments={"order_number": "#1042"},
        params_hash=params_hash,
        idem_key="idem-prev",
        outcome={"status": "succeeded", "data": {"status": "shipped"}},
    )
    node = make_tool_selector_node(_registry())
    update = node(
        _state(
            proposed_tool_call=_proposed(order_number="#1042"),
            turn_tool_calls=[prior],
        )
    )
    assert update["selected_tool_call"] is None
    assert update["tool_selection_error"] == "duplicate_tool_call"


def test_selector_rejects_non_finite_floats_fail_closed() -> None:
    node = make_tool_selector_node(_registry())
    cfg = _config(("send_invoice", False))
    update = node(
        _state(
            agent_config=cfg,
            proposed_tool_call=_proposed(
                "send_invoice",
                invoice_number="INV-2210",
                amount=float("nan"),
                recipient_email="sara@example.com",
            ),
        )
    )
    assert update["selected_tool_call"] is None
    assert update["tool_selection_error"] == "invalid_arguments"


# -- policy_check ----------------------------------------------------------


def _selected(tool_id: str = "lookup_order") -> ToolCall:
    return ToolCall(tool_id=tool_id, arguments={}, idem_key="idem-1")


def test_policy_allows_an_effective_tool() -> None:
    node = make_policy_check_node(PolicyEngine(_registry()))
    decision = node(_state(selected_tool_call=_selected()))["policy_decision"]
    assert decision.decision is PolicyDecision.ALLOW


def test_policy_requires_approval_when_the_user_flagged_it() -> None:
    node = make_policy_check_node(PolicyEngine(_registry()))
    decision = node(_state(selected_tool_call=_selected("send_invoice")))["policy_decision"]
    assert decision.decision is PolicyDecision.REQUIRE_APPROVAL


def test_policy_denies_outside_the_effective_set() -> None:
    node = make_policy_check_node(PolicyEngine(_registry()))
    decision = node(_state(selected_tool_call=_selected("refund_order")))["policy_decision"]
    assert decision.decision is PolicyDecision.DENY


def test_policy_denies_with_the_selection_error_when_no_call_was_selected() -> None:
    node = make_policy_check_node(PolicyEngine(_registry()))
    decision = node(_state(tool_selection_error="invalid_arguments"))["policy_decision"]
    assert decision.decision is PolicyDecision.DENY
    assert decision.reason == "invalid_arguments"
    missing = node(_state())["policy_decision"]
    assert missing.reason == "missing_tool_call"


def test_policy_without_an_evaluator_fails_closed() -> None:
    decision = make_policy_check_node(None)(_state(selected_tool_call=_selected()))
    assert decision["policy_decision"].decision is PolicyDecision.DENY
    assert decision["policy_decision"].reason == "policy_unconfigured"


# -- executor node ---------------------------------------------------------


class FakeExecutor:
    def __init__(self, result: ToolResult | Exception) -> None:
        self.result = result
        self.calls: list[tuple[Any, Any, Any]] = []

    async def execute(self, call, ctx, scope, *, emit=None):  # noqa: ANN001
        self.calls.append((call, ctx, scope))
        if isinstance(self.result, Exception):
            raise self.result
        if emit is not None:
            emit(EventType.TOOL_STARTED, {"call_id": call.call_id})
            emit(EventType.TOOL_COMPLETED, {"call_id": call.call_id, "status": "ok"})
        return ToolOutcome(
            call_id=call.call_id,
            tool_id=call.tool_id,
            side_effect_class="read_only",  # type: ignore[arg-type]
            attempts=1,
            result=self.result,
        )


def _allowed_state(**kwargs: Any) -> AgentState:
    return _state(
        selected_tool_call=ToolCall(
            call_id="call-1",
            tool_id="lookup_order",
            arguments={"order_number": "#1042"},
            idem_key="idem-1",
        ),
        policy_decision=Decision(decision=PolicyDecision.ALLOW, reason="in_effective_set"),
        **kwargs,
    )


def _ok(data: dict[str, Any]) -> ToolResult:
    return ToolResult(status="succeeded", data=data)


async def _run_executor_graph(
    tool_executor: Any, state: AgentState
) -> tuple[dict[str, Any], list[TraceEvent]]:
    builder = StateGraph(AgentState)
    builder.add_node("executor", make_executor_node(tool_executor))
    builder.add_edge(START, "executor")
    builder.add_edge("executor", END)
    graph = builder.compile()
    update: dict[str, Any] = {}
    custom: list[TraceEvent] = []
    async for mode, payload in graph.astream(state, stream_mode=["updates", "custom"]):
        if mode == "custom" and isinstance(payload, TraceEvent):
            custom.append(payload)
        elif mode == "updates" and isinstance(payload, dict) and "executor" in payload:
            update = payload["executor"]
    return update, custom


@pytest.mark.asyncio
async def test_executor_runs_the_call_and_records_history_and_events() -> None:
    fake = FakeExecutor(_ok({"status": "shipped"}))
    update, custom = await _run_executor_graph(fake, _allowed_state())

    call, ctx, scope = fake.calls[0]
    assert ctx.workspace_id == "ws-1"
    assert (scope.agent_id, scope.conversation_id, scope.preview) == ("agent-1", "conv-1", False)
    assert scope.initiated_by == "auto"
    assert update["handoff"] is None
    assert update["selected_tool_call"] is None
    assert update["policy_decision"] is None
    assert update["turn_tool_calls"][0].outcome["status"] == "succeeded"
    assert update["tool_calls"][0].outcome["data"] == {"status": "shipped"}
    assert "execution_trace" not in update
    assert [e.event_type for e in custom] == ["tool.started", "tool.completed"]


@pytest.mark.asyncio
async def test_executor_direct_call_outside_graph_noops_stream_without_raising() -> None:
    fake = FakeExecutor(_ok({"status": "shipped"}))
    update = await make_executor_node(fake)(_allowed_state())
    assert update["handoff"] is None
    assert update["turn_tool_calls"][0].outcome["status"] == "succeeded"
    assert "execution_trace" not in update


@pytest.mark.asyncio
async def test_executor_preview_omits_the_conversation_id() -> None:
    fake = FakeExecutor(_ok({}))
    await make_executor_node(fake)(_allowed_state(preview=True, conversation_id=""))
    assert fake.calls[0][2].conversation_id is None
    assert fake.calls[0][2].preview is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "handoff"),
    [
        ("provider_error", HandoffReason.TOOL_FAILED),
        ("connector_not_connected", HandoffReason.CONNECTOR_NOT_CONNECTED),
    ],
)
async def test_executor_failure_hands_off_and_never_succeeds(
    code: str, handoff: HandoffReason
) -> None:
    failed = ToolResult(status="failed", error=ToolError(code=code, message="boom"))
    update = await make_executor_node(FakeExecutor(failed))(_allowed_state())

    assert update["handoff"] is handoff
    assert update["draft_answer"] is None
    assert update["turn_tool_calls"][0].outcome["status"] == "failed"


@pytest.mark.asyncio
async def test_executor_exception_fails_closed_without_leaking_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeExecutor(RuntimeError("secret-token-123"))
    with caplog.at_level("DEBUG"):
        update = await make_executor_node(fake)(_allowed_state())
    assert update["handoff"] is HandoffReason.TOOL_FAILED
    assert "secret-token-123" not in caplog.text


@pytest.mark.asyncio
async def test_executor_exception_after_started_emits_synthetic_completed() -> None:
    class CrashAfterStartExecutor:
        async def execute(self, call, ctx, scope, *, emit=None):  # noqa: ANN001
            if emit is not None:
                emit(EventType.TOOL_STARTED, {"call_id": call.call_id})
            raise RuntimeError("boom")

    update, custom = await _run_executor_graph(CrashAfterStartExecutor(), _allowed_state())
    assert update["handoff"] is HandoffReason.TOOL_FAILED
    assert "execution_trace" not in update
    types = [e.event_type for e in custom]
    assert types == ["tool.started", "tool.completed"]
    assert custom[1].data["status"] == "failed"
    assert custom[1].data["call_id"] == "call-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", [PolicyDecision.DENY, PolicyDecision.REQUIRE_APPROVAL, None])
async def test_executor_refuses_anything_but_an_explicit_allow(
    decision: PolicyDecision | None,
) -> None:
    fake = FakeExecutor(_ok({}))
    state = _allowed_state()
    state.policy_decision = (
        None if decision is None else Decision(decision=decision, reason="test")
    )
    update = await make_executor_node(fake)(state)
    assert fake.calls == []
    assert update["handoff"] is HandoffReason.TOOL_FAILED


@pytest.mark.asyncio
async def test_executor_without_an_executor_or_conversation_fails_closed() -> None:
    update_no_exec = await make_executor_node(None)(_allowed_state())
    assert update_no_exec["handoff"] is HandoffReason.TOOL_FAILED
    fake = FakeExecutor(_ok({}))
    update = await make_executor_node(fake)(_allowed_state(conversation_id=" "))
    assert fake.calls == []
    assert update["handoff"] is HandoffReason.TOOL_FAILED


@pytest.mark.asyncio
async def test_executor_passes_approved_by_as_initiated_by_and_clears_on_all_exits() -> None:
    fake = FakeExecutor(_ok({"status": "shipped"}))
    update = await make_executor_node(fake)(_allowed_state(approved_by="  usr_approver_42  "))
    assert fake.calls[0][2].initiated_by == "usr_approver_42"
    assert update["approved_by"] is None

    # Blank approved_by falls back to "auto".
    fake_blank = FakeExecutor(_ok({"status": "shipped"}))
    update_blank = await make_executor_node(fake_blank)(_allowed_state(approved_by="   "))
    assert fake_blank.calls[0][2].initiated_by == "auto"
    assert update_blank["approved_by"] is None

    # Failed ToolResult clears approved_by.
    failed = ToolResult(status="failed", error=ToolError(code="provider_error", message="boom"))
    update_failed = await make_executor_node(FakeExecutor(failed))(
        _allowed_state(approved_by="usr_approver_42")
    )
    assert update_failed["approved_by"] is None

    # Exception clears approved_by and synthetic tool.completed carries initiated_by.
    class CrashAfterStartExecutor:
        async def execute(self, call, ctx, scope, *, emit=None):  # noqa: ANN001
            if emit is not None:
                emit(EventType.TOOL_STARTED, {"call_id": call.call_id})
            raise RuntimeError("boom")

    update_exc, custom = await _run_executor_graph(
        CrashAfterStartExecutor(),
        _allowed_state(approved_by="usr_approver_42"),
    )
    assert update_exc["approved_by"] is None
    assert custom[1].data["initiated_by"] == "usr_approver_42"
