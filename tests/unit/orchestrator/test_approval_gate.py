"""Unit tests for the two-node approval_request and approval_gate orchestration (Task 3.2)."""

from __future__ import annotations

import copy
import importlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command

from felops.adapters.prompts.file_store import FilePromptStore
from felops.domain._freeze import FrozenDict, FrozenList
from felops.domain.agent import (
    AgentConfig,
    AgentInstructions,
    AgentToolConfig,
    HandoffReason,
    StrictAgentConfig,
    StrictAgentInstructions,
    StrictAgentToolConfig,
)
from felops.domain.events import EventType
from felops.domain.policy import Decision, PolicyDecision
from felops.domain.state import (
    STATE_TYPES,
    AgentState,
    Approval,
    ApprovalStatus,
    TraceEvent,
)
from felops.domain.tools import (
    CatalogSnapshot,
    ExecutionScope,
    ToolCall,
    ToolCallRequest,
    ToolError,
    ToolResult,
    ToolSpec,
)
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import build_graph, make_thread_config
from felops.orchestrator.nodes import (
    approval_gate,
    approval_request,
    make_approval_gate_node,
    make_approval_request_node,
)
from felops.orchestrator.nodes.tool_selector import compute_params_hash
from felops.services.executor import Executor, ExecutorOptions
from felops.services.policy import PolicyEngine
from felops.services.tool_registry import ToolRegistry, load_subagent_specs
from tests.fakes.scripted_llm import ScriptedLLM, answer_step, tool_step

_ROOT = Path(__file__).resolve().parents[3]
_CATALOG = _ROOT / "fixtures" / "catalog" / "catalog.json"
_MANIFESTS = _ROOT / "config" / "subagents"
_PROMPTS = _ROOT / "prompts"

_BASE_TIME = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
_SEND_INVOICE_ARGS: dict[str, Any] = {
    "invoice_number": "INV-2210",
    "amount": 349.0,
    "recipient_email": "sara.ali@example.com",
    "order_number": "#1042",
}


class _MutableClock:
    def __init__(self, initial: datetime = _BASE_TIME) -> None:
        self.now = initial

    def __call__(self) -> datetime:
        return self.now


class _RecordingConnector:
    def __init__(self, result: ToolResult | None = None) -> None:
        self.calls: list[tuple[ToolCallRequest, WorkspaceContext]] = []
        self._result = result

    async def call(self, request: ToolCallRequest, ctx: WorkspaceContext) -> ToolResult:
        self.calls.append((request, ctx))
        if self._result is not None:
            return self._result
        if request.tool_id == "send_invoice":
            return ToolResult(
                status="succeeded",
                data={
                    "invoice_number": request.arguments.get("invoice_number", "INV-2210"),
                    "status": "sent",
                    "recipient_email": request.arguments.get("recipient_email", "sara@example.com"),
                },
                error=None,
            )
        return ToolResult(
            status="succeeded",
            data={"order_number": "#1042", "status": "shipped", "tracking_number": "TRK8812"},
            error=None,
        )


class _CapturingExecutor:
    """Executor wrapper that records ExecutionScope (including initiated_by)."""

    def __init__(self, inner: Executor) -> None:
        self._inner = inner
        self.scopes: list[ExecutionScope] = []
        self.calls: list[ToolCall] = []

    async def execute(self, call, ctx, scope, *, emit=None):  # noqa: ANN001
        self.scopes.append(scope)
        self.calls.append(call)
        return await self._inner.execute(call, ctx, scope, emit=emit)


def _registry(
    *,
    overrides: dict[str, dict[str, Any]] | None = None,
    extra_tools: list[dict[str, Any]] | None = None,
    extra_customer_support_tools: list[str] | None = None,
) -> ToolRegistry:
    payload = json.loads(_CATALOG.read_text(encoding="utf-8"))
    if overrides:
        for tool in payload["tools"]:
            if tool["tool_id"] in overrides:
                tool.update(overrides[tool["tool_id"]])
    if extra_tools:
        payload["tools"].extend(extra_tools)
    specs = dict(load_subagent_specs(_MANIFESTS))
    if extra_customer_support_tools:
        cs = specs["customer_support"]
        specs["customer_support"] = cs.model_copy(
            update={"predefined_tool_ids": (*cs.predefined_tool_ids, *extra_customer_support_tools)}
        )
    return ToolRegistry(CatalogSnapshot.model_validate(payload), specs)


def _agent_config(*tools: tuple[str, bool]) -> AgentConfig:
    return AgentConfig(
        name="Dar Nour Support",
        instructions=AgentInstructions(role="Help customers with orders and invoices."),
        tools=[AgentToolConfig(tool_id=t, requires_approval=a) for t, a in tools],
    )


def _selected_call(
    tool_id: str = "send_invoice",
    arguments: dict[str, Any] | None = None,
    *,
    call_id: str = "call_inv_1",
    idem_key: str = "sha256:idem-1",
) -> ToolCall:
    args = copy.deepcopy(arguments if arguments is not None else _SEND_INVOICE_ARGS)
    return ToolCall(
        call_id=call_id,
        tool_id=tool_id,
        connector_id="quickbooks" if tool_id == "send_invoice" else "shopify",
        tool_name=tool_id,
        arguments=args,
        params_hash=compute_params_hash(args),
        idem_key=idem_key,
    )


def _base_state(**overrides: Any) -> AgentState:
    data: dict[str, Any] = {
        "workspace_id": "ws-1",
        "agent_id": "agent-1",
        "conversation_id": "conv-1",
        "agent_config": _agent_config(("lookup_order", False), ("send_invoice", True)),
        "messages": [HumanMessage(content="Send invoice INV-2210")],
        "selected_tool_call": _selected_call(),
        "policy_decision": Decision(
            decision=PolicyDecision.REQUIRE_APPROVAL,
            reason="requires_approval",
        ),
    }
    data.update(overrides)
    return AgentState(**data)


def _assert_plain_json(value: Any) -> None:
    assert not isinstance(value, (FrozenDict, FrozenList))
    if isinstance(value, dict):
        for k, v in value.items():
            assert isinstance(k, str)
            _assert_plain_json(v)
    elif isinstance(value, list):
        for item in value:
            _assert_plain_json(item)
    else:
        assert value is None or isinstance(value, (str, int, float, bool))


async def _run_graph_stream(
    graph: Any, input_value: Any, config: dict[str, Any]
) -> tuple[dict[str, Any], list[TraceEvent]]:
    final_state: dict[str, Any] = {}
    traces: list[TraceEvent] = []
    interrupts: Any = None
    async for mode, payload in graph.astream(
        input_value, config=config, stream_mode=["values", "updates", "custom"]
    ):
        if mode == "values":
            final_state = payload
        elif mode == "custom" and isinstance(payload, TraceEvent):
            traces.append(payload)
        elif mode == "updates" and isinstance(payload, dict):
            if "__interrupt__" in payload:
                interrupts = payload["__interrupt__"]
            for node_name, node_output in payload.items():
                if node_name == "__interrupt__" or not isinstance(node_output, dict):
                    continue
                traces.extend(
                    ev
                    for ev in (node_output.get("execution_trace") or ())
                    if isinstance(ev, TraceEvent)
                )
    if interrupts is not None:
        final_state["__interrupt__"] = interrupts
    return final_state, traces


def _build_approval_graph(
    *,
    llm: ScriptedLLM,
    registry: ToolRegistry | None = None,
    connector: _RecordingConnector | None = None,
    clock: _MutableClock | None = None,
    approval_ttl_seconds: float = 86_400.0,
    checkpointer: Any = None,
    max_tool_steps: int = 1,
) -> tuple[Any, ToolRegistry, _RecordingConnector, _CapturingExecutor]:
    reg = registry if registry is not None else _registry()
    conn = connector if connector is not None else _RecordingConnector()
    inner_exec = Executor(reg, conn, ExecutorOptions())  # type: ignore[arg-type]
    cap_exec = _CapturingExecutor(inner_exec)
    graph = build_graph(
        checkpointer=checkpointer,
        llm=llm,
        prompt_store=FilePromptStore(_PROMPTS),
        tool_registry=reg,
        policy_evaluator=PolicyEngine(reg),
        tool_executor=cap_exec,  # type: ignore[arg-type]
        max_tool_steps=max_tool_steps,
        approval_ttl_seconds=approval_ttl_seconds,
        clock=clock,
    )
    return graph, reg, conn, cap_exec


# -- factory validation & node-level fail-closed tests ---------------------


@pytest.mark.parametrize("bad_ttl", [0, 0.0, -5.0, float("nan"), float("inf"), float("-inf"), True])
def test_make_approval_request_node_rejects_invalid_ttl(bad_ttl: Any) -> None:
    with pytest.raises(ValueError):
        make_approval_request_node(_registry(), approval_ttl_seconds=bad_ttl)


@pytest.mark.parametrize(
    ("overrides", "reg_arg", "expected_reason"),
    [
        (
            {"selected_tool_call": None, "tool_selection_error": None},
            "default",
            "missing_tool_call",
        ),
        (
            {"selected_tool_call": None, "tool_selection_error": "invalid_arguments"},
            "default",
            "invalid_arguments",
        ),
        (
            {"policy_decision": Decision(decision=PolicyDecision.ALLOW, reason="ok")},
            "default",
            "approval_not_required",
        ),
        (
            {"policy_decision": Decision(decision=PolicyDecision.DENY, reason="no")},
            "default",
            "approval_not_required",
        ),
        ({"policy_decision": None}, "default", "approval_not_required"),
        ({}, None, "tool_registry_unconfigured"),
        ({"agent_config": None}, "default", "missing_agent_config"),
        (
            {"selected_tool_call": _selected_call("unknown_tool", {"x": 1})},
            "default",
            "out_of_effective_set",
        ),
        ({}, "deprecated_send_invoice", "out_of_effective_set"),
        (
            {"agent_config": _agent_config(("lookup_order", False))},
            "default",
            "out_of_effective_set",
        ),
        (
            {
                "selected_tool_call": ToolCall(
                    call_id="c1",
                    tool_id="send_invoice",
                    connector_id="quickbooks",
                    arguments=_SEND_INVOICE_ARGS,
                    params_hash="sha256:tampered",
                    idem_key="idem-1",
                )
            },
            "default",
            "approval_params_mismatch",
        ),
        (
            {
                "selected_tool_call": ToolCall(
                    call_id="c1",
                    tool_id="send_invoice",
                    connector_id="quickbooks",
                    arguments={"invoice_number": "INV-2210", "amount": float("nan")},
                    params_hash="sha256:ignored",
                    idem_key="idem-1",
                )
            },
            "default",
            "approval_params_mismatch",
        ),
    ],
)
def test_approval_request_fails_closed_without_emitting_events_or_pending_approvals(
    overrides: dict[str, Any], reg_arg: str | None, expected_reason: str
) -> None:
    reg: ToolRegistry | None
    if reg_arg is None:
        reg = None
    elif reg_arg == "deprecated_send_invoice":
        reg = _registry(overrides={"send_invoice": {"deprecated": True}})
    else:
        reg = _registry()

    node = approval_request if reg is None and reg_arg is None else make_approval_request_node(reg)
    update = node(_base_state(**overrides))

    assert update["selected_tool_call"] is None
    assert update["policy_decision"] == Decision(
        decision=PolicyDecision.DENY,
        reason=expected_reason,
    )
    assert update["active_approval_id"] is None
    assert update["approved_by"] is None
    assert "execution_trace" not in update
    assert "pending_approvals" not in update


def test_approval_request_normalizes_naive_clock_datetime_to_utc() -> None:
    naive_clock = lambda: datetime(2026, 12, 13, 10, 0, 0)  # noqa: E731
    node = make_approval_request_node(
        _registry(),
        approval_ttl_seconds=60.0,
        clock=naive_clock,
    )
    update = node(_base_state())
    approval = update["pending_approvals"][0]
    assert approval.expires_at == datetime(2026, 12, 13, 10, 1, 0, tzinfo=timezone.utc)
    event = next(
        ev
        for ev in update["execution_trace"]
        if ev.event_type == EventType.APPROVAL_REQUIRED.value
    )
    assert event.data["expires_at"] == "2026-12-13T10:01:00Z"


def test_approval_gate_fails_closed_without_calling_interrupt_on_missing_or_mismatched_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate_mod = importlib.import_module("felops.orchestrator.nodes.approval_gate")

    interrupt_calls: list[Any] = []

    def _forbidden_interrupt(payload: Any) -> Any:
        interrupt_calls.append(payload)
        raise AssertionError("interrupt() must not be called on pre-guard failure")

    monkeypatch.setattr(gate_mod, "interrupt", _forbidden_interrupt)

    matching_approval = Approval(
        approval_id="apr_1",
        call_id="call_inv_1",
        tool_id="send_invoice",
        action="send_invoice",
        integration="quickbooks",
        params=_SEND_INVOICE_ARGS,
        params_hash=compute_params_hash(_SEND_INVOICE_ARGS),
        effect_summary="Send invoice INV-2210",
        status=ApprovalStatus.PENDING,
        expires_at=_BASE_TIME + timedelta(hours=1),
    )

    missing_approval_cases = [
        {"active_approval_id": None, "pending_approvals": [matching_approval]},
        {"active_approval_id": "apr_other", "pending_approvals": [matching_approval]},
        {
            "active_approval_id": "apr_1",
            "pending_approvals": [
                matching_approval.model_copy(update={"status": ApprovalStatus.APPROVED})
            ],
        },
    ]
    mismatched_call_cases = [
        (
            {
                "active_approval_id": "apr_1",
                "pending_approvals": [matching_approval],
                "selected_tool_call": None,
            },
            "approval_missing",
        ),
        (
            {
                "active_approval_id": "apr_1",
                "pending_approvals": [matching_approval],
                "selected_tool_call": _selected_call(call_id="call_different"),
            },
            "approval_params_mismatch",
        ),
        (
            {
                "active_approval_id": "apr_1",
                "pending_approvals": [matching_approval],
                "selected_tool_call": _selected_call(
                    tool_id="lookup_order", arguments={"order_number": "#1042"}
                ),
            },
            "approval_params_mismatch",
        ),
    ]

    for node in (approval_gate, make_approval_gate_node(_registry())):
        for overrides in missing_approval_cases:
            update = node(_base_state(**overrides))
            assert update == {
                "selected_tool_call": None,
                "policy_decision": Decision(
                    decision=PolicyDecision.DENY, reason="approval_missing"
                ),
                "active_approval_id": None,
                "approved_by": None,
            }
        for overrides, expected_reason in mismatched_call_cases:
            update = node(_base_state(**overrides))
            assert update["selected_tool_call"] is None
            assert update["policy_decision"] == Decision(
                decision=PolicyDecision.DENY, reason=expected_reason
            )
            assert update["active_approval_id"] is None
            assert update["approved_by"] is None
            assert update["pending_approvals"][0].status is ApprovalStatus.REJECTED
            assert update["pending_approvals"][0].approver_id is None
            assert len(update["execution_trace"]) == 1
            resolved = update["execution_trace"][0]
            assert resolved.event_type == EventType.APPROVAL_RESOLVED.value
            assert resolved.data == {
                "approval_id": "apr_1",
                "decision": "rejected",
                "approver_id": "unknown",
            }
    assert interrupt_calls == []


# -- graph pause, immutability, templates, localization, replay ------------


@pytest.mark.asyncio
async def test_pause_snapshots_immutable_params_contract_event_and_holding_reply() -> None:
    nested_tool: dict[str, Any] = {
        "tool_id": "nested_action",
        "connector_id": "quickbooks",
        "version": 1,
        "deprecated": False,
        "description": "Action with nested object and array parameters.",
        "parameters": {
            "type": "object",
            "properties": {
                "meta": {"type": "object", "properties": {"source": {"type": "string"}}},
                "items": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["meta", "items"],
            "additionalProperties": False,
        },
        "result_summary": "Done",
        "effect_summary": "Run nested action",
    }
    reg = _registry(extra_tools=[nested_tool], extra_customer_support_tools=["nested_action"])
    clock = _MutableClock(_BASE_TIME)
    llm = ScriptedLLM(
        [
            tool_step(
                "nested_action",
                {"meta": {"source": "chat"}, "items": ["sku-1", "sku-2"]},
                call_id="call_nested",
            )
        ]
    )
    graph, _, conn, cap_exec = _build_approval_graph(
        llm=llm,
        registry=reg,
        clock=clock,
        approval_ttl_seconds=3600.0,
    )
    cfg = _agent_config(("nested_action", True))
    state = AgentState(
        workspace_id="ws-1",
        agent_id="agent-1",
        conversation_id="conv-nested",
        agent_config=cfg,
        messages=[HumanMessage(content="Please run the nested action")],
    )
    thread_cfg = make_thread_config("ws-1", "conv-nested")

    paused, traces = await _run_graph_stream(graph, state, thread_cfg)

    assert conn.calls == []
    assert cap_exec.calls == []
    assert len(paused["pending_approvals"]) == 1
    approval = paused["pending_approvals"][0]
    assert approval.approval_id.startswith("apr_")
    assert approval.status is ApprovalStatus.PENDING
    assert approval.expires_at == _BASE_TIME + timedelta(seconds=3600)
    assert isinstance(approval.params["meta"], FrozenDict)
    assert isinstance(approval.params["items"], FrozenList)
    with pytest.raises(TypeError):
        approval.params["meta"]["source"] = "hacked"  # type: ignore[index]
    with pytest.raises(TypeError):
        approval.params["items"].append("sku-3")  # type: ignore[attr-defined]

    req_ev = next(ev for ev in traces if ev.event_type == EventType.APPROVAL_REQUIRED.value)
    assert set(req_ev.data.keys()) == {
        "approval_id",
        "action",
        "integration",
        "params",
        "params_hash",
        "effect_summary",
        "expires_at",
    }
    assert req_ev.data["approval_id"] == approval.approval_id
    assert req_ev.data["expires_at"] == "2026-12-13T13:00:00Z"
    assert type(req_ev.data["params"]) is dict
    assert type(req_ev.data["params"]["meta"]) is dict
    assert type(req_ev.data["params"]["items"]) is list
    _assert_plain_json(req_ev.data)

    assert "__interrupt__" in paused
    interrupt_val = paused["__interrupt__"][0].value
    _assert_plain_json(interrupt_val)
    assert interrupt_val["approval_id"] == approval.approval_id

    final_ev = next(ev for ev in traces if ev.event_type == EventType.MESSAGE_FINAL.value)
    assert isinstance(paused["messages"][-1], AIMessage)
    assert paused["messages"][-1].content == final_ev.data["text"]
    assert "requires approval from an authorized team member" in paused["messages"][-1].content


@pytest.mark.asyncio
async def test_pause_renders_deterministic_effect_summary_for_write_and_readonly_tools() -> None:
    clock = _MutableClock(_BASE_TIME)
    llm_write = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_w")])
    graph_w, _, _, _ = _build_approval_graph(llm=llm_write, clock=clock)
    paused_w, traces_w = await _run_graph_stream(
        graph_w,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id="conv-eff-w",
            agent_config=_agent_config(("send_invoice", True)),
            messages=[HumanMessage(content="Send invoice INV-2210")],
        ),
        make_thread_config("ws-1", "conv-eff-w"),
    )
    req_w = next(ev for ev in traces_w if ev.event_type == EventType.APPROVAL_REQUIRED.value)
    assert req_w.data["effect_summary"] == (
        "Send invoice INV-2210 for AED 349.0 to sara.ali@example.com"
    )
    assert paused_w["pending_approvals"][0].effect_summary == req_w.data["effect_summary"]

    llm_read = ScriptedLLM(
        [tool_step("lookup_order", {"order_number": "#1042"}, call_id="call_r")]
    )
    graph_r, _, _, _ = _build_approval_graph(llm=llm_read, clock=clock)
    paused_r, traces_r = await _run_graph_stream(
        graph_r,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id="conv-eff-r",
            agent_config=_agent_config(("lookup_order", True)),
            messages=[HumanMessage(content="Look up order #1042")],
        ),
        make_thread_config("ws-1", "conv-eff-r"),
    )
    req_r = next(ev for ev in traces_r if ev.event_type == EventType.APPROVAL_REQUIRED.value)
    assert req_r.data["effect_summary"] == "Run lookup_order (order_number=#1042)"
    assert (
        paused_r["pending_approvals"][0].effect_summary
        == "Run lookup_order (order_number=#1042)"
    )


@pytest.mark.asyncio
async def test_pause_emits_arabic_holding_message_and_replays_without_duplicate_event() -> None:
    clock = _MutableClock(_BASE_TIME)
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_ar"),
            answer_step("تم إرسال الفاتورة INV-2210 بنجاح."),
        ]
    )
    graph, _, conn, cap_exec = _build_approval_graph(llm=llm, clock=clock)
    thread_cfg = make_thread_config("ws-1", "conv-ar-replay")
    state = AgentState(
        workspace_id="ws-1",
        agent_id="agent-1",
        conversation_id="conv-ar-replay",
        locale="ar",
        agent_config=_agent_config(("send_invoice", True)),
        messages=[HumanMessage(content="أرسل لي الفاتورة INV-2210")],
    )

    paused, pause_traces = await _run_graph_stream(graph, state, thread_cfg)
    assert "يتطلب هذا الإجراء موافقة أحد أعضاء الفريق المخوّلين." in paused["messages"][-1].content
    original_approval = paused["pending_approvals"][0]
    original_idem = paused["selected_tool_call"].idem_key

    # Advance clock slightly before TTL expires, then approve.
    clock.now = _BASE_TIME + timedelta(hours=1)
    resumed, resume_traces = await _run_graph_stream(
        graph,
        Command(resume={"decision": "approved", "approver_id": "usr_sara_mgr"}),
        thread_cfg,
    )

    all_required = [
        ev
        for ev in resumed["execution_trace"]
        if ev.event_type == EventType.APPROVAL_REQUIRED.value
    ]
    assert len(all_required) == 1
    assert not any(ev.event_type == EventType.APPROVAL_REQUIRED.value for ev in resume_traces)
    assert len(pause_traces) == 2

    final_approval = resumed["pending_approvals"][0]
    assert final_approval.approval_id == original_approval.approval_id
    assert final_approval.expires_at == original_approval.expires_at
    assert final_approval.status is ApprovalStatus.APPROVED
    assert final_approval.approver_id == "usr_sara_mgr"

    assert len(conn.calls) == 1
    assert conn.calls[0][0].idem_key == original_idem
    assert cap_exec.scopes[0].initiated_by == "usr_sara_mgr"
    assert resumed["approved_by"] is None
    assert resumed["active_approval_id"] is None
    assert "INV-2210" in resumed["messages"][-1].content


# -- approved resume: reasoner cue & post-approval backend failure ---------


@pytest.mark.asyncio
async def test_approved_resume_reasoner_receives_transient_cue_without_mutating_state() -> None:
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_cue"),
            answer_step("Invoice INV-2210 has been sent to sara.ali@example.com."),
        ]
    )
    graph, _, _, _ = _build_approval_graph(llm=llm, clock=_MutableClock(_BASE_TIME))
    thread_cfg = make_thread_config("ws-1", "conv-cue")
    await _run_graph_stream(
        graph,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id="conv-cue",
            agent_config=_agent_config(("send_invoice", True)),
            messages=[HumanMessage(content="Send invoice INV-2210")],
        ),
        thread_cfg,
    )
    resumed, _ = await _run_graph_stream(
        graph,
        Command(resume={"decision": "approved", "approver_id": "usr_1"}),
        thread_cfg,
    )

    # Outbound request to LLM must end with transient user cue after holding AIMessage.
    assert len(llm.requests) == 2
    second_msgs = llm.requests[1].messages
    assert second_msgs[-2].role == "assistant"
    assert "requires approval" in second_msgs[-2].content
    assert second_msgs[-1].role == "user"
    assert "The approved action has now been executed" in second_msgs[-1].content

    # state.messages must only contain customer HumanMessage + holding AIMessage + final AIMessage.
    human_msgs = [m for m in resumed["messages"] if isinstance(m, HumanMessage)]
    assert len(human_msgs) == 1
    assert human_msgs[0].content == "Send invoice INV-2210"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_error", "expected_handoff"),
    [
        (
            ToolResult(
                status="failed",
                error=ToolError(code="provider_error", message="QuickBooks down", retryable=False),
            ),
            HandoffReason.TOOL_FAILED,
        ),
        (
            ToolResult(
                status="failed",
                error=ToolError(
                    code="connector_not_connected",
                    message="QuickBooks disconnected",
                    retryable=False,
                ),
            ),
            HandoffReason.CONNECTOR_NOT_CONNECTED,
        ),
    ],
)
async def test_approved_resume_backend_failure_sets_handoff_and_clears_approved_by(
    tool_error: ToolResult, expected_handoff: HandoffReason
) -> None:
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_fail")])
    conn = _RecordingConnector(result=tool_error)
    graph, _, _, _ = _build_approval_graph(llm=llm, connector=conn, clock=_MutableClock(_BASE_TIME))
    thread_cfg = make_thread_config("ws-1", f"conv-fail-{expected_handoff.value}")
    await _run_graph_stream(
        graph,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id=f"conv-fail-{expected_handoff.value}",
            agent_config=_agent_config(("send_invoice", True)),
            messages=[HumanMessage(content="Send invoice INV-2210")],
        ),
        thread_cfg,
    )
    resumed, _ = await _run_graph_stream(
        graph,
        Command(resume={"decision": "approved", "approver_id": "usr_1"}),
        thread_cfg,
    )

    assert len(conn.calls) == 1
    assert resumed["handoff"] is expected_handoff
    assert resumed["approved_by"] is None
    assert resumed["active_approval_id"] is None


# -- rejected, expired, revoked, tampered, malformed resumes ---------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("locale", "query", "expected_fragment"),
    [
        ("en", "Send invoice INV-2210", "rejected"),
        ("ar", "أرسل لي الفاتورة INV-2210", "رفض"),
    ],
)
async def test_rejected_resume_blocks_execution_in_en_and_ar(
    locale: str, query: str, expected_fragment: str
) -> None:
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_rej")])
    graph, _, conn, _ = _build_approval_graph(llm=llm, clock=_MutableClock(_BASE_TIME))
    thread_cfg = make_thread_config("ws-1", f"conv-rej-{locale}")

    await _run_graph_stream(
        graph,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id=f"conv-rej-{locale}",
            locale=locale,
            agent_config=_agent_config(("send_invoice", True)),
            messages=[HumanMessage(content=query)],
        ),
        thread_cfg,
    )
    resumed, traces = await _run_graph_stream(
        graph,
        Command(resume={"decision": "rejected", "approver_id": "usr_mgr"}),
        thread_cfg,
    )

    assert conn.calls == []
    assert resumed["pending_approvals"][0].status is ApprovalStatus.REJECTED
    assert resumed["pending_approvals"][0].approver_id == "usr_mgr"
    assert resumed["policy_decision"] == Decision(
        decision=PolicyDecision.DENY, reason="approval_rejected"
    )
    assert resumed["approved_by"] is None
    assert resumed["active_approval_id"] is None
    assert expected_fragment in resumed["messages"][-1].content.lower()
    resolved = next(ev for ev in traces if ev.event_type == EventType.APPROVAL_RESOLVED.value)
    assert resolved.data["decision"] == "rejected"


@pytest.mark.asyncio
@pytest.mark.parametrize("delta", [timedelta(seconds=3600), timedelta(seconds=3601)])
@pytest.mark.parametrize(
    ("locale", "query", "expected_fragment"),
    [
        ("en", "Send invoice INV-2210", "expired"),
        ("ar", "أرسل لي الفاتورة INV-2210", "صلاحية"),
    ],
)
async def test_expired_resume_fails_closed_at_boundary_and_after_ttl(
    delta: timedelta, locale: str, query: str, expected_fragment: str
) -> None:
    clock = _MutableClock(_BASE_TIME)
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_exp")])
    graph, _, conn, _ = _build_approval_graph(
        llm=llm,
        clock=clock,
        approval_ttl_seconds=3600.0,
    )
    conv_id = f"conv-exp-{locale}-{int(delta.total_seconds())}"
    thread_cfg = make_thread_config("ws-1", conv_id)

    await _run_graph_stream(
        graph,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id=conv_id,
            locale=locale,
            agent_config=_agent_config(("send_invoice", True)),
            messages=[HumanMessage(content=query)],
        ),
        thread_cfg,
    )
    clock.now = _BASE_TIME + delta
    resumed, traces = await _run_graph_stream(
        graph,
        Command(resume={"decision": "approved", "approver_id": "usr_mgr"}),
        thread_cfg,
    )

    assert conn.calls == []
    assert resumed["pending_approvals"][0].status is ApprovalStatus.EXPIRED
    assert resumed["policy_decision"] == Decision(
        decision=PolicyDecision.DENY, reason="approval_expired"
    )
    assert expected_fragment in resumed["messages"][-1].content.lower()
    resolved = next(ev for ev in traces if ev.event_type == EventType.APPROVAL_RESOLVED.value)
    assert resolved.data["decision"] == "expired"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config_override", "expected_reason", "expected_fragment"),
    [
        (_agent_config(("lookup_order", False)), "approval_tool_revoked", "no longer authorized"),
        (
            {
                "name": "Dar Nour Support",
                "instructions": {"role": "Help", "language_constraints": "", "response_format": ""},
                "tools": [{"tool_id": "lookup_order", "requires_approval": False}],
                "sub_agents": ["customer_support"],
            },
            "approval_tool_revoked",
            "no longer authorized",
        ),
        (
            {"name": 123, "tools": "invalid"},
            "approval_invalid_resume_config",
            "configuration could not be verified",
        ),
        (None, "approval_invalid_resume_config", "configuration could not be verified"),
    ],
)
async def test_resume_command_agent_config_revocation_or_invalid_fails_closed(
    config_override: Any,
    expected_reason: str,
    expected_fragment: str,
) -> None:
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_rev_cmd")])
    graph, _, conn, _ = _build_approval_graph(llm=llm, clock=_MutableClock(_BASE_TIME))
    conv_id = f"conv-rev-cmd-{id(config_override)}"
    thread_cfg = make_thread_config("ws-1", conv_id)

    await _run_graph_stream(
        graph,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id=conv_id,
            agent_config=_agent_config(("send_invoice", True)),
            messages=[HumanMessage(content="Send invoice INV-2210")],
        ),
        thread_cfg,
    )
    resumed, traces = await _run_graph_stream(
        graph,
        Command(
            resume={
                "decision": "approved",
                "approver_id": "usr_mgr",
                "agent_config": config_override,
            }
        ),
        thread_cfg,
    )

    assert conn.calls == []
    assert resumed["pending_approvals"][0].status is ApprovalStatus.REJECTED
    assert resumed["policy_decision"] == Decision(
        decision=PolicyDecision.DENY, reason=expected_reason
    )
    assert expected_fragment in resumed["messages"][-1].content.lower()
    resolved = next(ev for ev in traces if ev.event_type == EventType.APPROVAL_RESOLVED.value)
    assert resolved.data["decision"] == "rejected"


@pytest.mark.asyncio
async def test_checkpoint_aupdate_state_revocation_deprecated_and_tampered_params_fail_closed() -> (
    None
):
    # 1. Tool deselected via checkpoint aupdate_state before resume (Arabic).
    llm_rev = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_upd")])
    graph_rev, _, conn_rev, _ = _build_approval_graph(llm=llm_rev, clock=_MutableClock(_BASE_TIME))
    cfg_rev = make_thread_config("ws-1", "conv-upd-rev")
    await _run_graph_stream(
        graph_rev,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id="conv-upd-rev",
            locale="ar",
            agent_config=_agent_config(("send_invoice", True)),
            messages=[HumanMessage(content="أرسل لي الفاتورة INV-2210")],
        ),
        cfg_rev,
    )
    await graph_rev.aupdate_state(cfg_rev, {"agent_config": _agent_config(("lookup_order", False))})
    res_rev, _ = await _run_graph_stream(
        graph_rev,
        Command(resume={"decision": "approved", "approver_id": "usr_mgr"}),
        cfg_rev,
    )
    assert conn_rev.calls == []
    assert res_rev["policy_decision"].reason == "approval_tool_revoked"
    assert "لم يعد" in res_rev["messages"][-1].content

    # 2. Tool deprecated in catalog between pause and resume.
    reg_dep = _registry()
    llm_dep = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_dep")])
    graph_dep, _, conn_dep, _ = _build_approval_graph(
        llm=llm_dep, registry=reg_dep, clock=_MutableClock(_BASE_TIME)
    )
    cfg_dep = make_thread_config("ws-1", "conv-dep")
    await _run_graph_stream(
        graph_dep,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id="conv-dep",
            agent_config=_agent_config(("send_invoice", True)),
            messages=[HumanMessage(content="Send invoice INV-2210")],
        ),
        cfg_dep,
    )
    new_specs = tuple(
        ToolSpec(**{**s.model_dump(), "deprecated": True}) if s.tool_id == "send_invoice" else s
        for s in reg_dep.catalog.tools
    )
    reg_dep.apply_catalog(CatalogSnapshot(tools=new_specs))
    res_dep, _ = await _run_graph_stream(
        graph_dep,
        Command(resume={"decision": "approved", "approver_id": "usr_mgr"}),
        cfg_dep,
    )
    assert conn_dep.calls == []
    assert res_dep["policy_decision"].reason == "approval_tool_revoked"

    # 3. Tampered params in state before resume (English & Arabic).
    for locale, query, expected in [
        ("en", "Send invoice INV-2210", "could not be verified"),
        ("ar", "أرسل لي الفاتورة INV-2210", "معاملات"),
    ]:
        llm_tamper = ScriptedLLM(
            [tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id=f"call_t_{locale}")]
        )
        graph_t, _, conn_t, _ = _build_approval_graph(
            llm=llm_tamper, clock=_MutableClock(_BASE_TIME)
        )
        cfg_t = make_thread_config("ws-1", f"conv-tamper-{locale}")
        paused_t, _ = await _run_graph_stream(
            graph_t,
            AgentState(
                workspace_id="ws-1",
                agent_id="agent-1",
                conversation_id=f"conv-tamper-{locale}",
                locale=locale,
                agent_config=_agent_config(("send_invoice", True)),
                messages=[HumanMessage(content=query)],
            ),
            cfg_t,
        )
        tampered_call = paused_t["selected_tool_call"].model_copy(
            update={"arguments": {**_SEND_INVOICE_ARGS, "amount": 9999.0}}
        )
        await graph_t.aupdate_state(cfg_t, {"selected_tool_call": tampered_call})
        res_t, _ = await _run_graph_stream(
            graph_t,
            Command(resume={"decision": "approved", "approver_id": "usr_mgr"}),
            cfg_t,
        )
        assert conn_t.calls == []
        assert res_t["policy_decision"].reason == "approval_params_mismatch"
        assert expected in res_t["messages"][-1].content.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_resume",
    [
        "approved",
        123,
        ["approved"],
        {"decision": "maybe", "approver_id": "usr_1"},
        {"decision": "approved", "approver_id": "   "},
        {"decision": "approved"},
        {"decision": "approved", "approver_id": "usr_1", "approval_id": "apr_wrong_id"},
    ],
)
async def test_malformed_resume_payloads_fail_closed_in_en_and_ar(bad_resume: Any) -> None:
    for locale, query, expected in [
        ("en", "Send invoice INV-2210", "rejected"),
        ("ar", "أرسل لي الفاتورة INV-2210", "رفض"),
    ]:
        llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_bad_res")])
        graph, _, conn, _ = _build_approval_graph(llm=llm, clock=_MutableClock(_BASE_TIME))
        conv_id = f"conv-mal-{locale}-{abs(hash(repr(bad_resume)))}"
        cfg = make_thread_config("ws-1", conv_id)

        await _run_graph_stream(
            graph,
            AgentState(
                workspace_id="ws-1",
                agent_id="agent-1",
                conversation_id=conv_id,
                locale=locale,
                agent_config=_agent_config(("send_invoice", True)),
                messages=[HumanMessage(content=query)],
            ),
            cfg,
        )
        resumed, traces = await _run_graph_stream(graph, Command(resume=bad_resume), cfg)

        assert conn.calls == []
        assert resumed["pending_approvals"][0].status is ApprovalStatus.REJECTED
        assert resumed["policy_decision"] == Decision(
            decision=PolicyDecision.DENY, reason="approval_invalid_resume"
        )
        assert expected in resumed["messages"][-1].content.lower()
        resolved = next(ev for ev in traces if ev.event_type == EventType.APPROVAL_RESOLVED.value)
        assert resolved.data["decision"] == "rejected"
        has_valid_approver = (
            isinstance(bad_resume, dict)
            and isinstance(bad_resume.get("approver_id"), str)
            and bool(bad_resume["approver_id"].strip())
        )
        if not has_valid_approver:
            assert resolved.data["approver_id"] == "unknown"


def test_approval_gate_none_resume_from_interrupt_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate_mod = importlib.import_module("felops.orchestrator.nodes.approval_gate")
    monkeypatch.setattr(gate_mod, "interrupt", lambda _payload: None)

    matching_approval = Approval(
        approval_id="apr_none",
        call_id="call_inv_1",
        tool_id="send_invoice",
        action="send_invoice",
        integration="quickbooks",
        params=_SEND_INVOICE_ARGS,
        params_hash=compute_params_hash(_SEND_INVOICE_ARGS),
        effect_summary="Send invoice INV-2210",
        status=ApprovalStatus.PENDING,
        expires_at=_BASE_TIME + timedelta(hours=1),
    )
    node = make_approval_gate_node(_registry(), clock=_MutableClock(_BASE_TIME))
    update = node(
        _base_state(
            active_approval_id="apr_none",
            pending_approvals=[matching_approval],
        )
    )
    assert update["pending_approvals"][0].status is ApprovalStatus.REJECTED
    assert update["policy_decision"] == Decision(
        decision=PolicyDecision.DENY, reason="approval_invalid_resume"
    )
    assert update["selected_tool_call"] is None
    assert update["approved_by"] is None


# -- multi-turn approval history & strict msgpack round-trip ---------------


@pytest.mark.asyncio
async def test_multi_turn_approvals_preserve_full_pending_approvals_history() -> None:
    clock = _MutableClock(_BASE_TIME)
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_t1"),
            answer_step("Invoice INV-2210 sent."),
            tool_step("lookup_order", {"order_number": "#1042"}, call_id="call_t2"),
        ]
    )
    graph, _, conn, _ = _build_approval_graph(llm=llm, clock=clock)
    cfg = make_thread_config("ws-1", "conv-multiturn-apr")
    agent_cfg = _agent_config(("send_invoice", True), ("lookup_order", True))

    # Turn 1: send_invoice -> pause -> approve.
    await _run_graph_stream(
        graph,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id="conv-multiturn-apr",
            agent_config=agent_cfg,
            messages=[HumanMessage(content="Send invoice INV-2210")],
        ),
        cfg,
    )
    turn1_done, _ = await _run_graph_stream(
        graph,
        Command(resume={"decision": "approved", "approver_id": "usr_1"}),
        cfg,
    )
    assert len(turn1_done["pending_approvals"]) == 1
    assert turn1_done["pending_approvals"][0].status is ApprovalStatus.APPROVED

    # Turn 2: lookup_order (requires approval) -> pause -> reject.
    turn2_pause, _ = await _run_graph_stream(
        graph,
        {"messages": [HumanMessage(content="Now check order #1042")]},
        cfg,
    )
    assert len(turn2_pause["pending_approvals"]) == 2
    assert turn2_pause["pending_approvals"][0].status is ApprovalStatus.APPROVED
    assert turn2_pause["pending_approvals"][1].status is ApprovalStatus.PENDING
    assert (
        turn2_pause["pending_approvals"][0].approval_id
        != turn2_pause["pending_approvals"][1].approval_id
    )

    turn2_done, _ = await _run_graph_stream(
        graph,
        Command(resume={"decision": "rejected", "approver_id": "usr_2"}),
        cfg,
    )
    assert len(turn2_done["pending_approvals"]) == 2
    assert turn2_done["pending_approvals"][0].status is ApprovalStatus.APPROVED
    assert turn2_done["pending_approvals"][0].approver_id == "usr_1"
    assert turn2_done["pending_approvals"][1].status is ApprovalStatus.REJECTED
    assert turn2_done["pending_approvals"][1].approver_id == "usr_2"
    assert len(conn.calls) == 1


@pytest.mark.asyncio
async def test_strict_msgpack_full_pause_and_resume_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import langgraph.checkpoint.serde._msgpack as _msgpack

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    monkeypatch.setattr(_msgpack, "STRICT_MSGPACK_ENABLED", True)

    saver = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES))
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_strict"),
            answer_step("Invoice INV-2210 sent under strict msgpack."),
        ]
    )
    graph, _, conn, _ = _build_approval_graph(
        llm=llm,
        checkpointer=saver,
        clock=_MutableClock(_BASE_TIME),
    )
    cfg = make_thread_config("ws-1", "conv-strict-msgpack")

    paused, _ = await _run_graph_stream(
        graph,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id="conv-strict-msgpack",
            agent_config=_agent_config(("send_invoice", True)),
            messages=[HumanMessage(content="Send invoice INV-2210")],
        ),
        cfg,
    )
    snapshot = await graph.aget_state(cfg)
    assert snapshot.values["active_approval_id"] == paused["active_approval_id"]
    assert snapshot.values["pending_approvals"][0].status is ApprovalStatus.PENDING

    resumed, _ = await _run_graph_stream(
        graph,
        Command(resume={"decision": "approved", "approver_id": "usr_strict"}),
        cfg,
    )
    assert len(conn.calls) == 1
    assert resumed["pending_approvals"][0].status is ApprovalStatus.APPROVED
    assert "strict msgpack" in resumed["messages"][-1].content


@pytest.mark.asyncio
async def test_resume_with_strict_agent_config_allows_and_revokes() -> None:
    def _strict_cfg(*tools: tuple[str, bool]) -> StrictAgentConfig:
        return StrictAgentConfig(
            name="Support",
            instructions=StrictAgentInstructions(
                role="Help customers.",
                language_constraints="Reply in customer language.",
                response_format="Short direct sentences.",
            ),
            tools=[StrictAgentToolConfig(tool_id=tid, requires_approval=req) for tid, req in tools],
        )

    llm_ok = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_strict_ok"),
            answer_step("Invoice INV-2210 sent after StrictAgentConfig verification."),
        ]
    )
    graph_ok, _, conn_ok, cap_ok = _build_approval_graph(
        llm=llm_ok, clock=_MutableClock(_BASE_TIME)
    )
    cfg_ok = make_thread_config("ws-1", "conv-strict-cfg-ok")
    await _run_graph_stream(
        graph_ok,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id="conv-strict-cfg-ok",
            agent_config=_agent_config(("send_invoice", True)),
            messages=[HumanMessage(content="Send invoice INV-2210")],
        ),
        cfg_ok,
    )
    res_ok, _ = await _run_graph_stream(
        graph_ok,
        Command(
            resume={
                "decision": "approved",
                "approver_id": "usr_strict_cfg",
                "agent_config": _strict_cfg(("send_invoice", True), ("lookup_order", False)),
            }
        ),
        cfg_ok,
    )
    assert len(conn_ok.calls) == 1
    assert cap_ok.scopes[0].initiated_by == "usr_strict_cfg"
    assert res_ok["pending_approvals"][0].status is ApprovalStatus.APPROVED

    llm_rev = ScriptedLLM(
        [tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_strict_rev")]
    )
    graph_rev, _, conn_rev, _ = _build_approval_graph(
        llm=llm_rev, clock=_MutableClock(_BASE_TIME)
    )
    cfg_rev = make_thread_config("ws-1", "conv-strict-cfg-rev")
    await _run_graph_stream(
        graph_rev,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id="conv-strict-cfg-rev",
            agent_config=_agent_config(("send_invoice", True)),
            messages=[HumanMessage(content="Send invoice INV-2210")],
        ),
        cfg_rev,
    )
    res_rev, _ = await _run_graph_stream(
        graph_rev,
        Command(
            resume={
                "decision": "approved",
                "approver_id": "usr_strict_cfg",
                "agent_config": _strict_cfg(("lookup_order", False)),
            }
        ),
        cfg_rev,
    )
    assert conn_rev.calls == []
    assert res_rev["policy_decision"].reason == "approval_tool_revoked"


@pytest.mark.asyncio
async def test_resume_fails_closed_when_catalog_schema_tightens_and_on_tampered_approval() -> None:
    # 1. Catalog schema tightened between pause and resume -> validate_args fails closed.
    reg_schema = _registry()
    llm_schema = ScriptedLLM(
        [tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_schema_tighten")]
    )
    graph_s, _, conn_s, _ = _build_approval_graph(
        llm=llm_schema, registry=reg_schema, clock=_MutableClock(_BASE_TIME)
    )
    cfg_s = make_thread_config("ws-1", "conv-schema-tighten")
    await _run_graph_stream(
        graph_s,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id="conv-schema-tighten",
            agent_config=_agent_config(("send_invoice", True)),
            messages=[HumanMessage(content="Send invoice INV-2210")],
        ),
        cfg_s,
    )
    tightened_specs = []
    for spec in reg_schema.catalog.tools:
        if spec.tool_id == "send_invoice":
            params_schema = copy.deepcopy(spec.parameters)
            params_schema["properties"]["currency"] = {"type": "string"}
            params_schema["required"] = [*params_schema["required"], "currency"]
            tightened_specs.append(spec.model_copy(update={"parameters": params_schema}))
        else:
            tightened_specs.append(spec)
    reg_schema.apply_catalog(CatalogSnapshot(tools=tuple(tightened_specs)))

    res_s, traces_s = await _run_graph_stream(
        graph_s,
        Command(resume={"decision": "approved", "approver_id": "usr_mgr"}),
        cfg_s,
    )
    assert conn_s.calls == []
    assert res_s["policy_decision"] == Decision(
        decision=PolicyDecision.DENY, reason="approval_tool_revoked"
    )
    resolved_s = next(ev for ev in traces_s if ev.event_type == EventType.APPROVAL_RESOLVED.value)
    assert resolved_s.data["decision"] == "rejected"

    # 2. Direct approval.params & approval.params_hash tampering on checkpointed approval.
    llm_tamper = ScriptedLLM(
        [tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_tamper_apr")]
    )
    graph_t, _, conn_t, _ = _build_approval_graph(llm=llm_tamper, clock=_MutableClock(_BASE_TIME))
    cfg_t = make_thread_config("ws-1", "conv-tamper-apr")
    paused_t, _ = await _run_graph_stream(
        graph_t,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id="conv-tamper-apr",
            agent_config=_agent_config(("send_invoice", True)),
            messages=[HumanMessage(content="Send invoice INV-2210")],
        ),
        cfg_t,
    )
    tampered_args = {**_SEND_INVOICE_ARGS, "amount": 9999.0}
    tampered_approval = paused_t["pending_approvals"][0].model_copy(
        update={
            "params": tampered_args,
            "params_hash": compute_params_hash(tampered_args),
        }
    )
    await graph_t.aupdate_state(cfg_t, {"pending_approvals": [tampered_approval]})
    res_t, _ = await _run_graph_stream(
        graph_t,
        Command(resume={"decision": "approved", "approver_id": "usr_mgr"}),
        cfg_t,
    )
    assert conn_t.calls == []
    assert res_t["policy_decision"].reason == "approval_params_mismatch"


@pytest.mark.asyncio
async def test_strict_msgpack_nested_frozen_containers_pause_and_resume_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import langgraph.checkpoint.serde._msgpack as _msgpack

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    monkeypatch.setattr(_msgpack, "STRICT_MSGPACK_ENABLED", True)

    nested_tool: dict[str, Any] = {
        "tool_id": "nested_action",
        "connector_id": "quickbooks",
        "version": 1,
        "deprecated": False,
        "description": "Action with nested object and array parameters.",
        "parameters": {
            "type": "object",
            "properties": {
                "meta": {"type": "object", "properties": {"source": {"type": "string"}}},
                "items": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["meta", "items"],
            "additionalProperties": False,
        },
        "result_summary": "Done",
        "effect_summary": "Run nested action",
    }
    reg = _registry(extra_tools=[nested_tool], extra_customer_support_tools=["nested_action"])
    saver = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES))
    llm = ScriptedLLM(
        [
            tool_step(
                "nested_action",
                {"meta": {"source": "chat"}, "items": ["sku-1", "sku-2"]},
                call_id="call_strict_nested",
            ),
            answer_step("Nested action finished under strict msgpack."),
        ]
    )
    graph, _, conn, _ = _build_approval_graph(
        llm=llm,
        registry=reg,
        checkpointer=saver,
        clock=_MutableClock(_BASE_TIME),
    )
    cfg = make_thread_config("ws-1", "conv-strict-nested")

    paused, _ = await _run_graph_stream(
        graph,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id="conv-strict-nested",
            agent_config=_agent_config(("nested_action", True)),
            messages=[HumanMessage(content="Run nested action")],
        ),
        cfg,
    )
    assert isinstance(paused["pending_approvals"][0].params["meta"], FrozenDict)
    assert isinstance(paused["pending_approvals"][0].params["items"], FrozenList)

    resumed, _ = await _run_graph_stream(
        graph,
        Command(resume={"decision": "approved", "approver_id": "usr_strict_nested"}),
        cfg,
    )
    assert len(conn.calls) == 1
    assert conn.calls[0][0].arguments == {
        "meta": {"source": "chat"},
        "items": ["sku-1", "sku-2"],
    }
    assert resumed["pending_approvals"][0].status is ApprovalStatus.APPROVED


@pytest.mark.asyncio
async def test_whatsapp_channel_approved_resume_executes_cleanly() -> None:
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_wa"),
            answer_step("Invoice INV-2210 has been sent."),
        ]
    )
    graph, _, conn, cap_exec = _build_approval_graph(llm=llm, clock=_MutableClock(_BASE_TIME))
    cfg = make_thread_config("ws-1", "conv-wa-apr")

    paused, _ = await _run_graph_stream(
        graph,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id="conv-wa-apr",
            channel="whatsapp",
            agent_config=_agent_config(("send_invoice", True)),
            messages=[HumanMessage(content="Send invoice INV-2210")],
        ),
        cfg,
    )
    assert "__interrupt__" in paused

    resumed, traces = await _run_graph_stream(
        graph,
        Command(resume={"decision": "approved", "approver_id": "usr_wa_mgr"}),
        cfg,
    )
    assert len(conn.calls) == 1
    assert cap_exec.scopes[0].initiated_by == "usr_wa_mgr"
    assert resumed["approved_by"] is None
    assert resumed["pending_approvals"][0].status is ApprovalStatus.APPROVED
    assert not any(ev.event_type == EventType.MESSAGE_DELTA.value for ev in traces)


@pytest.mark.asyncio
async def test_multi_step_tool_chains_handle_auto_and_approval_and_reset_approved_by() -> None:
    # 1. Auto-allowed tool followed by approval-gated tool.
    llm_auto_first = ScriptedLLM(
        [
            tool_step("lookup_order", {"order_number": "#1042"}, call_id="call_auto_1"),
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_apr_2"),
            answer_step("Order #1042 checked and invoice INV-2210 sent."),
        ]
    )
    graph_af, _, conn_af, cap_af = _build_approval_graph(
        llm=llm_auto_first,
        clock=_MutableClock(_BASE_TIME),
        max_tool_steps=2,
    )
    cfg_af = make_thread_config("ws-1", "conv-auto-then-apr")
    paused_af, _ = await _run_graph_stream(
        graph_af,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id="conv-auto-then-apr",
            agent_config=_agent_config(("lookup_order", False), ("send_invoice", True)),
            messages=[HumanMessage(content="Check order #1042 and send invoice INV-2210")],
        ),
        cfg_af,
    )
    assert len(conn_af.calls) == 1
    assert conn_af.calls[0][0].tool_id == "lookup_order"
    assert "__interrupt__" in paused_af

    resumed_af, _ = await _run_graph_stream(
        graph_af,
        Command(resume={"decision": "approved", "approver_id": "usr_chain_1"}),
        cfg_af,
    )
    assert len(conn_af.calls) == 2
    assert cap_af.scopes[0].initiated_by == "auto"
    assert cap_af.scopes[1].initiated_by == "usr_chain_1"
    assert resumed_af["approved_by"] is None

    # 2. Approval-gated tool followed by auto-allowed tool must reset approved_by to None -> "auto".
    llm_apr_first = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_apr_1"),
            tool_step("lookup_order", {"order_number": "#1042"}, call_id="call_auto_2"),
            answer_step("Invoice INV-2210 sent and order #1042 confirmed."),
        ]
    )
    graph_pa, _, conn_pa, cap_pa = _build_approval_graph(
        llm=llm_apr_first,
        clock=_MutableClock(_BASE_TIME),
        max_tool_steps=2,
    )
    cfg_pa = make_thread_config("ws-1", "conv-apr-then-auto")
    await _run_graph_stream(
        graph_pa,
        AgentState(
            workspace_id="ws-1",
            agent_id="agent-1",
            conversation_id="conv-apr-then-auto",
            agent_config=_agent_config(("send_invoice", True), ("lookup_order", False)),
            messages=[HumanMessage(content="Send invoice INV-2210 then check order #1042")],
        ),
        cfg_pa,
    )
    resumed_pa, _ = await _run_graph_stream(
        graph_pa,
        Command(resume={"decision": "approved", "approver_id": "usr_chain_2"}),
        cfg_pa,
    )
    assert len(conn_pa.calls) == 2
    assert conn_pa.calls[0][0].tool_id == "send_invoice"
    assert conn_pa.calls[1][0].tool_id == "lookup_order"
    assert cap_pa.scopes[0].initiated_by == "usr_chain_2"
    assert cap_pa.scopes[1].initiated_by == "auto"
    assert resumed_pa["approved_by"] is None
