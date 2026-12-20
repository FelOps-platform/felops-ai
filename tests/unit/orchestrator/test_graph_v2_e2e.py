"""End-to-end Graph v2 tests across real ToolRegistry, PolicyEngine, Executor, and Mock Backend."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from mocks.mock_backend.app import MockBackendConfig, create_app

from felops.adapters.connector import BackendConnector, BackendConnectorConfig
from felops.adapters.prompts.file_store import FilePromptStore
from felops.domain.agent import AgentConfig, AgentInstructions, AgentToolConfig, HandoffReason
from felops.domain.events import EventEnvelope, EventType
from felops.domain.policy import Decision, PolicyDecision
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.state import STATE_TYPES, AgentState, ApprovalStatus, TraceEvent
from felops.domain.tools import CatalogSnapshot, ProposedToolCall
from felops.orchestrator.graph import build_graph, make_thread_config
from felops.services.executor import Executor, ExecutorOptions
from felops.services.message_service import MessageService, SubmitMessageCommand
from felops.services.policy import PolicyEngine
from felops.services.tool_registry import ToolRegistry, load_subagent_specs
from tests.fakes.retriever import FakeRetriever
from tests.fakes.scripted_llm import ScriptedLLM, answer_step, raw_step, tool_step

_ROOT = Path(__file__).resolve().parents[3]
_CATALOG = _ROOT / "fixtures" / "catalog" / "catalog.json"
_MANIFESTS = _ROOT / "config" / "subagents"
_PROMPTS = _ROOT / "prompts"
_AI_TOKEN = "test-ai-token"


async def _noop_sleep(_delay: float) -> None:
    return None


def _registry(**overrides: Any) -> ToolRegistry:
    payload = json.loads(_CATALOG.read_text(encoding="utf-8"))
    for tool in payload["tools"]:
        if tool["tool_id"] in overrides:
            tool.update(overrides[tool["tool_id"]])
    return ToolRegistry(CatalogSnapshot.model_validate(payload), load_subagent_specs(_MANIFESTS))


def _agent_config(*tools: tuple[str, bool]) -> AgentConfig:
    return AgentConfig(
        name="Dar Nour Support",
        instructions=AgentInstructions(
            role="Help Dar Nour customers check orders, shipping, and invoices.",
            language_constraints="Reply in English or Arabic matching the customer.",
            response_format="Concise and accurate.",
        ),
        tools=[AgentToolConfig(tool_id=t, requires_approval=a) for t, a in tools],
    )


def _sara_config() -> AgentConfig:
    return _agent_config(
        ("lookup_order", False),
        ("send_invoice", True),
        ("get_invoice", False),
        ("create_case", False),
        ("get_case", False),
    )


@asynccontextmanager
async def _open_backend(
    **backend_kwargs: Any,
) -> AsyncIterator[tuple[Any, ToolRegistry, PolicyEngine, Executor]]:
    mock_app = create_app(MockBackendConfig(ai_identity_token=_AI_TOKEN, **backend_kwargs))
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_app),
        base_url="http://mock-backend",
    )
    connector = BackendConnector(
        BackendConnectorConfig(
            url="http://mock-backend",
            ai_identity_token=_AI_TOKEN,
            max_running_polls=2,
            running_poll_interval=0.01,
        ),
        client=client,
        sleep=_noop_sleep,
    )
    registry = _registry()
    policy = PolicyEngine(registry)
    executor = Executor(registry, connector, ExecutorOptions(sleep=_noop_sleep))
    try:
        yield mock_app, registry, policy, executor
    finally:
        await client.aclose()


def _build_v2_graph(
    llm: ScriptedLLM,
    registry: ToolRegistry,
    policy: PolicyEngine,
    executor: Executor,
    *,
    retriever: FakeRetriever | None = None,
    max_tool_steps: int = 2,
):
    return build_graph(
        llm=llm,
        prompt_store=FilePromptStore(_PROMPTS),
        retriever=retriever,
        tool_registry=registry,
        policy_evaluator=policy,
        tool_executor=executor,
        max_tool_steps=max_tool_steps,
    )


def _state(
    text: str,
    *,
    agent_config: AgentConfig | None = None,
    conversation_id: str = "456",
    channel: str = "widget",
    preview: bool = False,
) -> tuple[AgentState, dict[str, Any]]:
    state = AgentState(
        workspace_id="ws-sara",
        agent_id="12",
        conversation_id=conversation_id,
        channel=channel,
        preview=preview,
        agent_config=agent_config if agent_config is not None else _sara_config(),
        messages=[HumanMessage(content=text)],
    )
    return state, make_thread_config("ws-sara", conversation_id)


async def _stream_v2(
    graph: Any, state: Any, config: dict[str, Any]
) -> tuple[dict[str, Any], list[TraceEvent]]:
    """Run Graph v2 via ``astream`` collecting both live ``custom`` and ``updates`` events."""
    final_state: dict[str, Any] = {}
    traces: list[TraceEvent] = []
    interrupts: Any = None
    async for mode, payload in graph.astream(
        state, config=config, stream_mode=["values", "updates", "custom"]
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


# -- happy path ------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "route", "order_arg", "answer_text"),
    [
        (
            "Where is my order #1042?",
            "task",
            "#1042",
            "Order #1042 has shipped with tracking #TRK8812.",
        ),
        (
            "Look up order #1042",
            "task",
            "1042",
            "Order #1042 is shipped (tracking TRK8812).",
        ),
        (
            "أين طلبي رقم #1042؟",
            "task",
            "#1042",
            "تم شحن طلبك رقم #1042 برقم تتبع TRK8812.",
        ),
    ],
)
async def test_order_lookup_runs_end_to_end_through_mock_backend(
    query: str, route: str, order_arg: str, answer_text: str
) -> None:
    async with _open_backend() as (mock_app, registry, policy, executor):
        llm = ScriptedLLM(
            [
                tool_step("lookup_order", {"order_number": order_arg}, call_id="call_lookup"),
                answer_step(answer_text, confidence=0.96),
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor)
        state, cfg = _state(query, conversation_id=f"conv-{route}")

        result, trace_events = await _stream_v2(graph, state, cfg)

    assert result["route"] == route
    assert result["handoff"] is None
    assert "TRK8812" in result["messages"][-1].content
    assert isinstance(result["messages"][-1], AIMessage)

    # First LLM pass sees effective tools; second pass sees verified tool result.
    assert len(llm.requests) == 2
    offered_tools = {t.name for t in llm.requests[0].tools}
    assert offered_tools == {
        "lookup_order",
        "send_invoice",
        "get_invoice",
        "create_case",
        "get_case",
    }
    assert "refund_order" not in offered_tools
    assert "TRK8812" in llm.requests[1].messages[0].content

    # Mock backend received the real call with contract fields.
    recorded = mock_app.state.mock_backend.tool_calls
    assert len(recorded) == 1
    assert recorded[0]["toolId"] == "lookup_order"
    assert recorded[0]["connectorId"] == "shopify"
    assert recorded[0]["arguments"] == {"order_number": order_arg}

    # Trace has live tool.started, tool.completed, and message.final in order (zero duplicates).
    trace_types = [e.event_type for e in trace_events]
    assert trace_types.count("tool.started") == 1
    assert trace_types.count("tool.completed") == 1
    assert trace_types[-1] == "message.final"
    assert trace_types.index("tool.started") < trace_types.index("tool.completed")
    assert not any(
        e.event_type in {"tool.started", "tool.completed"} for e in result["execution_trace"]
    )
    completed = next(e for e in trace_events if e.event_type == "tool.completed")
    assert completed.data["status"] == "succeeded"
    assert completed.data["initiated_by"] == "auto"
    assert "shipped" in completed.data["result_summary"]
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0].outcome["data"]["tracking_number"] == "TRK8812"


# -- deselected / disallowed tools -----------------------------------------


@pytest.mark.asyncio
async def test_deselected_tool_is_never_offered_and_rogue_proposal_is_blocked() -> None:
    async with _open_backend() as (mock_app, registry, policy, executor):
        # Even if the model ignores its offered tools and tries refund_order,
        # tool_selector + policy_check fail closed before executor runs.
        llm = ScriptedLLM(
            [
                tool_step(
                    "refund_order",
                    {"order_number": "#1042", "amount": 50.0, "reason": "other"},
                )
            ]
        )
        cfg_without_refund = _agent_config(("lookup_order", False))
        graph = _build_v2_graph(llm, registry, policy, executor)
        state, thread_cfg = _state(
            "Refund order #1042 for 50 AED",
            agent_config=cfg_without_refund,
            conversation_id="conv-deselected",
        )

        result, trace_events = await _stream_v2(graph, state, thread_cfg)

    assert [t.name for t in llm.requests[0].tools] == ["lookup_order"]
    assert len(llm.requests) == 1
    assert mock_app.state.mock_backend.tool_calls == []
    assert result["policy_decision"].decision is PolicyDecision.DENY
    assert result["policy_decision"].reason == "out_of_effective_set"
    assert "not authorized" in result["messages"][-1].content.lower()
    assert not any(
        e.event_type in {"tool.started", "tool.completed", "handoff.requested"}
        for e in trace_events
    )


@pytest.mark.asyncio
async def test_unselected_lookup_falls_back_safely_when_no_tools_are_effective() -> None:
    async with _open_backend() as (mock_app, registry, policy, executor):
        llm = ScriptedLLM([])
        empty_tools_cfg = _agent_config()
        graph = _build_v2_graph(llm, registry, policy, executor)
        state, thread_cfg = _state(
            "Look up order #1042",
            agent_config=empty_tools_cfg,
            conversation_id="conv-no-tools",
        )

        result = await graph.ainvoke(state, config=thread_cfg)

    assert llm.requests == []
    assert mock_app.state.mock_backend.tool_calls == []
    assert "can't perform" in result["messages"][-1].content.lower()


# -- requires_approval pause & resume (task 3.2) ---------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected_fragment"),
    [
        (
            "Send invoice INV-2210 for 349 AED to sara.ali@example.com",
            "requires approval from an authorized team member",
        ),
        (
            "أرسل لي الفاتورة INV-2210 بمبلغ 349 درهم إلى sara.ali@example.com",
            "موافقة أحد أعضاء الفريق المخوّلين",
        ),
    ],
)
async def test_requires_approval_fails_closed_without_calling_backend(
    query: str, expected_fragment: str
) -> None:
    async with _open_backend() as (mock_app, registry, policy, executor):
        llm = ScriptedLLM(
            [
                tool_step(
                    "send_invoice",
                    {
                        "invoice_number": "INV-2210",
                        "amount": 349.0,
                        "recipient_email": "sara.ali@example.com",
                        "order_number": "#1042",
                    },
                    call_id="call_inv",
                )
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor)
        state, thread_cfg = _state(query, conversation_id=f"conv-apr-{hash(query)}")

        result, trace_events = await _stream_v2(graph, state, thread_cfg)

    assert mock_app.state.mock_backend.tool_calls == []
    assert result["policy_decision"].decision is PolicyDecision.REQUIRE_APPROVAL
    assert result["policy_decision"].reason == "requires_approval"
    assert "__interrupt__" in result
    interrupt_val = result["__interrupt__"][0].value
    assert interrupt_val["approval_id"].startswith("apr_")
    assert interrupt_val["action"] == "send_invoice"
    assert interrupt_val["integration"] == "quickbooks"
    assert len(result["pending_approvals"]) == 1
    assert result["pending_approvals"][0].status is ApprovalStatus.PENDING
    assert result["active_approval_id"] == result["pending_approvals"][0].approval_id
    assert expected_fragment in result["messages"][-1].content
    assert result["tool_calls"] == []
    trace_types = [e.event_type for e in trace_events]
    assert "approval.required" in trace_types
    assert "message.final" in trace_types
    assert not any(t in {"tool.started", "tool.completed"} for t in trace_types)


@pytest.mark.asyncio
async def test_requires_approval_approved_resume_executes_backend_with_approver_attribution() -> (
    None
):
    async with _open_backend() as (mock_app, registry, policy, executor):
        llm = ScriptedLLM(
            [
                tool_step(
                    "send_invoice",
                    {
                        "invoice_number": "INV-2210",
                        "amount": 349.0,
                        "recipient_email": "sara.ali@example.com",
                        "order_number": "#1042",
                    },
                    call_id="call_inv",
                ),
                answer_step("Invoice INV-2210 has been emailed to sara.ali@example.com."),
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor)
        state, thread_cfg = _state(
            "Send invoice INV-2210 for 349 AED to sara.ali@example.com",
            conversation_id="conv-apr-approve-e2e",
        )

        paused, pause_events = await _stream_v2(graph, state, thread_cfg)
        assert mock_app.state.mock_backend.tool_calls == []
        approval_id = paused["active_approval_id"]

        resumed, resume_events = await _stream_v2(
            graph,
            Command(resume={"decision": "approved", "approver_id": "usr_admin_1"}),
            thread_cfg,
        )

    assert len(mock_app.state.mock_backend.tool_calls) == 1
    assert mock_app.state.mock_backend.tool_calls[0]["toolId"] == "send_invoice"
    assert resumed["pending_approvals"][0].status is ApprovalStatus.APPROVED
    assert resumed["pending_approvals"][0].approver_id == "usr_admin_1"
    assert resumed["approved_by"] is None
    assert resumed["active_approval_id"] is None
    assert "INV-2210" in resumed["messages"][-1].content

    pause_types = [e.event_type for e in pause_events]
    resume_types = [e.event_type for e in resume_events]
    assert pause_types.count("approval.required") == 1
    assert "approval.required" not in resume_types
    assert resume_types.count("approval.resolved") == 1
    resolved = next(e for e in resume_events if e.event_type == "approval.resolved")
    assert resolved.data == {
        "approval_id": approval_id,
        "decision": "approved",
        "approver_id": "usr_admin_1",
    }
    completed = next(e for e in resume_events if e.event_type == "tool.completed")
    assert completed.data["initiated_by"] == "usr_admin_1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected_fragment"),
    [
        (
            "Send invoice INV-2210 for 349 AED to sara.ali@example.com",
            "rejected",
        ),
        (
            "أرسل لي الفاتورة INV-2210 بمبلغ 349 درهم إلى sara.ali@example.com",
            "رفض",
        ),
    ],
)
async def test_requires_approval_rejected_resume_blocks_backend_with_localized_reply(
    query: str, expected_fragment: str
) -> None:
    async with _open_backend() as (mock_app, registry, policy, executor):
        llm = ScriptedLLM(
            [
                tool_step(
                    "send_invoice",
                    {
                        "invoice_number": "INV-2210",
                        "amount": 349.0,
                        "recipient_email": "sara.ali@example.com",
                        "order_number": "#1042",
                    },
                    call_id="call_inv_rej",
                )
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor)
        state, thread_cfg = _state(query, conversation_id=f"conv-apr-rej-{hash(query)}")

        await _stream_v2(graph, state, thread_cfg)
        resumed, resume_events = await _stream_v2(
            graph,
            Command(resume={"decision": "rejected", "approver_id": "usr_admin_2"}),
            thread_cfg,
        )

    assert mock_app.state.mock_backend.tool_calls == []
    assert resumed["pending_approvals"][0].status is ApprovalStatus.REJECTED
    assert resumed["pending_approvals"][0].approver_id == "usr_admin_2"
    assert expected_fragment in resumed["messages"][-1].content.lower()
    resume_types = [e.event_type for e in resume_events]
    assert "approval.resolved" in resume_types
    assert not any(t in {"tool.started", "tool.completed"} for t in resume_types)


# -- invalid arguments -----------------------------------------------------


@pytest.mark.asyncio
async def test_invalid_arguments_are_blocked_before_policy_and_backend() -> None:
    async with _open_backend() as (mock_app, registry, policy, executor):
        llm = ScriptedLLM([tool_step("lookup_order", {"order_number": "not-a-number"})])
        graph = _build_v2_graph(llm, registry, policy, executor)
        state, thread_cfg = _state("Look up order ABC", conversation_id="conv-bad-args")

        result = await graph.ainvoke(state, config=thread_cfg)

    assert mock_app.state.mock_backend.tool_calls == []
    assert result["policy_decision"].decision is PolicyDecision.DENY
    assert result["policy_decision"].reason == "invalid_arguments"
    assert "missing or invalid" in result["messages"][-1].content.lower()


# -- tool failures & handoff (§6.5 case 2) ---------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend_kwargs", "expected_handoff"),
    [
        (
            {
                "failures": {
                    "lookup_order": {
                        "code": "provider_error",
                        "message": "Shopify 500",
                        "retryable": False,
                    }
                }
            },
            HandoffReason.TOOL_FAILED,
        ),
        (
            {"disconnected_connectors": {"ws-sara": ["shopify"]}},
            HandoffReason.CONNECTOR_NOT_CONNECTED,
        ),
    ],
)
async def test_backend_failure_routes_to_handoff_and_never_claims_success(
    backend_kwargs: dict[str, Any], expected_handoff: HandoffReason
) -> None:
    async with _open_backend(**backend_kwargs) as (_mock_app, registry, policy, executor):
        llm = ScriptedLLM([tool_step("lookup_order", {"order_number": "#1042"})])
        graph = _build_v2_graph(llm, registry, policy, executor)
        state, thread_cfg = _state(
            "Where is my order #1042?",
            conversation_id=f"conv-fail-{expected_handoff.value}",
        )

        result = await graph.ainvoke(state, config=thread_cfg)

    # Never returns to reasoner after failure; responder hands off immediately.
    assert len(llm.requests) == 1
    assert result["handoff"] is expected_handoff
    reply = result["messages"][-1].content
    assert "human specialist" in reply.lower()
    assert "shipped" not in reply.lower()
    assert "TRK8812" not in reply

    types = [e.event_type for e in result["execution_trace"]]
    assert types.index("handoff.requested") < types.index("message.final")
    handoff_ev = next(e for e in result["execution_trace"] if e.event_type == "handoff.requested")
    assert handoff_ev.data == {"reason": expected_handoff.value}


# -- SSE streaming & WhatsApp via MessageService ---------------------------


@pytest.mark.asyncio
async def test_message_service_streams_tool_events_and_deltas_with_full_envelope() -> None:
    async with _open_backend() as (_mock_app, registry, policy, executor):
        llm = ScriptedLLM(
            [
                tool_step("lookup_order", {"order_number": "#1042"}, call_id="call_sse"),
                answer_step("Your order #1042 has shipped (TRK8812).", confidence=0.97),
            ]
        )
        retriever = FakeRetriever(
            [
                RetrievedChunk(
                    chunk_id="ship-1",
                    source_id="shipping-delivery",
                    content="Standard delivery takes 2 days.",
                    score=0.88,
                    metadata={"source_name": "Shipping.txt"},
                )
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor, retriever=retriever)
        service = MessageService(graph)

        async def collect_until_job_done(conv_id: str) -> list[EventEnvelope]:
            events: list[EventEnvelope] = []
            sub = service.event_bus.subscribe("ws-sara", conv_id)
            try:
                async for ev in sub:
                    if ev is None:
                        continue
                    events.append(ev)
                    if ev.type is EventType.JOB_COMPLETED:
                        return events
            finally:
                await sub.aclose()
            return events

        collector = asyncio.create_task(collect_until_job_done("conv-sse"))
        await asyncio.sleep(0)

        job = await service.submit_message(
            SubmitMessageCommand(
                workspace=result_ws("ws-sara"),
                conversation_id="conv-sse",
                idempotency_key="idem-sse-1",
                agent_id="12",
                channel="widget",
                content="Where is my order #1042?",
                locale="en",
                sender=None,
                agent_config=_sara_config(),
            )
        )
        events = await asyncio.wait_for(collector, timeout=3)

        types = [e.type for e in events]
        assert types[0] is EventType.TOOL_STARTED
        assert EventType.RETRIEVAL_COMPLETED not in types
        assert types.count(EventType.TOOL_STARTED) == 1
        assert types.count(EventType.TOOL_COMPLETED) == 1
        assert EventType.MESSAGE_DELTA in types
        assert types[-2] is EventType.MESSAGE_FINAL
        assert types[-1] is EventType.JOB_COMPLETED
        assert types.index(EventType.TOOL_STARTED) < types.index(EventType.TOOL_COMPLETED)
        assert types.index(EventType.TOOL_COMPLETED) < types.index(EventType.MESSAGE_DELTA)
        assert [e.seq for e in events] == list(range(1, len(events) + 1))
        assert all(
            (e.workspace_id, e.agent_id, e.sub_agent_id, e.conversation_id, e.job_id)
            == ("ws-sara", "12", "customer_support", "conv-sse", job.job_id)
            for e in events
        )

        # WhatsApp suppresses message.delta and executes complete() cleanly.
        llm_wa = ScriptedLLM(
            [
                tool_step("lookup_order", {"order_number": "#1042"}, call_id="call_wa"),
                answer_step("Order #1042 is shipped.", confidence=0.95),
            ]
        )
        wa_service = MessageService(_build_v2_graph(llm_wa, registry, policy, executor))
        wa_sub_task = asyncio.create_task(_collect_service_done(wa_service, "ws-sara", "conv-wa"))
        await asyncio.sleep(0)
        await wa_service.submit_message(
            SubmitMessageCommand(
                workspace=result_ws("ws-sara"),
                conversation_id="conv-wa",
                idempotency_key="idem-wa-1",
                agent_id="12",
                channel="whatsapp",
                content="Look up order #1042",
                locale="en",
                sender=None,
                agent_config=_sara_config(),
            )
        )
        wa_events = await asyncio.wait_for(wa_sub_task, timeout=3)
        assert [e.type for e in wa_events] == [
            EventType.TOOL_STARTED,
            EventType.TOOL_COMPLETED,
            EventType.MESSAGE_FINAL,
            EventType.JOB_COMPLETED,
        ]


def result_ws(workspace_id: str):
    from felops.domain.workspace import WorkspaceContext

    return WorkspaceContext(workspace_id=workspace_id)


async def _collect_service_done(
    service: MessageService, workspace_id: str, conversation_id: str
) -> list[EventEnvelope]:
    events: list[EventEnvelope] = []
    sub = service.event_bus.subscribe(workspace_id, conversation_id)
    try:
        async for ev in sub:
            if ev is None:
                continue
            events.append(ev)
            if ev.type is EventType.JOB_COMPLETED:
                return events
    finally:
        await sub.aclose()
    return events


# -- edge cases: multi-turn reset, loop cap, prose-before-tool, strict serde


@pytest.mark.asyncio
async def test_multi_turn_resets_per_turn_tool_state_while_preserving_history() -> None:
    async with _open_backend() as (_mock_app, registry, policy, executor):
        llm = ScriptedLLM(
            [
                tool_step("lookup_order", {"order_number": "#1042"}),
                answer_step("Order #1042 has shipped."),
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor)
        state, cfg = _state("Look up order #1042", conversation_id="conv-multi")

        turn1 = await graph.ainvoke(state, config=cfg)
        assert len(turn1["turn_tool_calls"]) == 1
        assert len(turn1["tool_calls"]) == 1

        turn2 = await graph.ainvoke({"messages": [HumanMessage(content="Thanks!")]}, config=cfg)
        assert turn2["route"] == "greeting"
        assert turn2["turn_tool_calls"] == []
        assert turn2["proposed_tool_call"] is None
        assert turn2["selected_tool_call"] is None
        assert turn2["policy_decision"] is None
        assert len(turn2["tool_calls"]) == 1
        assert "Hello" in turn2["messages"][-1].content


@pytest.mark.asyncio
async def test_max_tool_steps_stops_repeated_tool_requests() -> None:
    async with _open_backend() as (mock_app, registry, policy, executor):
        llm = ScriptedLLM(
            [
                tool_step("lookup_order", {"order_number": "#1042"}, call_id="c1"),
                answer_step("Order #1042 is shipped."),
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor, max_tool_steps=1)
        state, cfg = _state("Look up order #1042", conversation_id="conv-cap")

        result = await graph.ainvoke(state, config=cfg)

    assert len(mock_app.state.mock_backend.tool_calls) == 1
    assert llm.requests[1].tools == ()
    assert "shipped" in result["messages"][-1].content


@pytest.mark.asyncio
async def test_streaming_prose_before_tool_call_still_executes_without_leaking_deltas() -> None:
    async with _open_backend() as (_mock_app, registry, policy, executor):
        llm = ScriptedLLM(
            [
                raw_step(
                    "Let me check your order right away...",
                    tool=tool_step("lookup_order", {"order_number": "#1042"}),
                ),
                answer_step("Order #1042 shipped with TRK8812."),
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor)
        state, cfg = _state("Look up order #1042", conversation_id="conv-prose")

        deltas: list[str] = []
        final_state = None
        async for mode, payload in graph.astream(
            state, config=cfg, stream_mode=["custom", "values"]
        ):
            if mode == "custom" and isinstance(payload, dict) and "text" in payload:
                deltas.append(payload["text"])
            elif mode == "values":
                final_state = payload

    assert "".join(deltas) == "Order #1042 shipped with TRK8812."
    assert "Let me check" not in "".join(deltas)
    assert final_state is not None
    assert len(final_state["tool_calls"]) == 1


@pytest.mark.asyncio
async def test_preview_mode_runs_read_tool_without_conversation_id() -> None:
    async with _open_backend() as (mock_app, registry, policy, executor):
        llm = ScriptedLLM(
            [
                tool_step("lookup_order", {"order_number": "#1042"}),
                answer_step("Order #1042 is shipped."),
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor)
        state, cfg = _state(
            "Where is my order #1042?",
            conversation_id="conv-preview",
            preview=True,
        )

        await graph.ainvoke(state, config=cfg)

    recorded = mock_app.state.mock_backend.tool_calls
    assert len(recorded) == 1
    assert recorded[0]["conversationId"] is None


def test_new_domain_types_pass_strict_msgpack_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    import langgraph.checkpoint.serde._msgpack as _msgpack
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    monkeypatch.setattr(_msgpack, "STRICT_MSGPACK_ENABLED", True)

    serde = JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)
    for item in (
        ProposedToolCall(call_id="c1", tool_id="lookup_order", arguments={"order_number": "#1042"}),
        Decision(decision=PolicyDecision.REQUIRE_APPROVAL, reason="requires_approval"),
    ):
        kind, payload = serde.dumps_typed(item)
        assert serde.loads_typed((kind, payload)) == item


@pytest.mark.asyncio
async def test_duplicate_key_json_under_tools_falls_back_without_crashing() -> None:
    async with _open_backend() as (mock_app, registry, policy, executor):
        dup_json = '{"confidence": 0.95, "citations": [], "answer": "Shipped.", "confidence": 0.95}'
        llm = ScriptedLLM([raw_step(dup_json)])
        graph = _build_v2_graph(llm, registry, policy, executor)
        state, cfg = _state("Look up order #1042", conversation_id="conv-dup-json")

        result = await graph.ainvoke(state, config=cfg)

    assert mock_app.state.mock_backend.tool_calls == []
    assert result["handoff"] is HandoffReason.LOW_CONFIDENCE
    assert "human specialist" in result["messages"][-1].content.lower()


@pytest.mark.asyncio
async def test_malformed_tool_proposals_fail_closed_without_crashing() -> None:
    from felops.orchestrator.nodes.reasoner import _proposed_tool_call_update
    from felops.ports.llm import LLMToolCall

    blank_name = _proposed_tool_call_update(LLMToolCall(id="c1", name="   ", arguments={}))
    assert blank_name["handoff"] is HandoffReason.LOW_CONFIDENCE
    assert blank_name["proposed_tool_call"] is None

    non_dict = _proposed_tool_call_update(
        LLMToolCall(id="c1", name="lookup_order", arguments=["bad"])  # type: ignore[arg-type]
    )
    assert non_dict["handoff"] is HandoffReason.LOW_CONFIDENCE
    assert non_dict["proposed_tool_call"] is None

    blank_id = _proposed_tool_call_update(
        LLMToolCall(id="   ", name="lookup_order", arguments={"order_number": "#1042"})
    )
    assert blank_id["proposed_tool_call"].call_id.startswith("call_")


@pytest.mark.asyncio
async def test_task_clarification_then_parameter_followup_runs_tool() -> None:
    async with _open_backend() as (mock_app, registry, policy, executor):
        clarification_json = json.dumps(
            {
                "confidence": 0.92,
                "citations": [],
                "needs_clarification": True,
                "answer": "What is your order number so I can check it for you?",
            }
        )
        llm = ScriptedLLM(
            [
                raw_step(clarification_json),
                tool_step("lookup_order", {"order_number": "#1042"}),
                answer_step("Order #1042 has shipped (TRK8812)."),
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor)
        state, cfg = _state("Look up my order", conversation_id="conv-clarify")

        turn1 = await graph.ainvoke(state, config=cfg)
        assert turn1["needs_clarification"] is True
        assert "order number" in turn1["messages"][-1].content.lower()
        assert mock_app.state.mock_backend.tool_calls == []

        turn2 = await graph.ainvoke({"messages": [HumanMessage(content="#1042")]}, config=cfg)
        assert turn2["needs_clarification"] is False
        assert "TRK8812" in turn2["messages"][-1].content
        assert len(mock_app.state.mock_backend.tool_calls) == 1


@pytest.mark.asyncio
async def test_preview_mode_mocks_side_effecting_write_without_backend_call() -> None:
    async with _open_backend() as (mock_app, registry, policy, executor):
        llm = ScriptedLLM(
            [
                tool_step(
                    "create_case",
                    {
                        "subject": "Damaged lamp",
                        "description": "Arrived cracked.",
                        "contact_email": "sara@example.com",
                        "priority": "high",
                    },
                    call_id="call_prev_write",
                ),
                answer_step("Preview: opened support case CASE-PREVIEW."),
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor)
        state, cfg = _state(
            "Create a support case for my damaged lamp",
            conversation_id="conv-prev-write",
            preview=True,
        )

        result, trace_events = await _stream_v2(graph, state, cfg)

    assert mock_app.state.mock_backend.tool_calls == []
    assert result["tool_calls"][0].outcome["data"]["mocked"] is True
    completed = next(e for e in trace_events if e.event_type == "tool.completed")
    assert completed.data["result_summary"].startswith("[Preview]")


@pytest.mark.asyncio
async def test_two_step_tool_loop_caps_tools_on_third_pass() -> None:
    async with _open_backend() as (mock_app, registry, policy, executor):
        llm = ScriptedLLM(
            [
                tool_step("lookup_order", {"order_number": "#1042"}, call_id="c1"),
                tool_step("get_invoice", {"invoice_number": "INV-2210"}, call_id="c2"),
                answer_step("Order #1042 shipped; invoice INV-2210 is AED 349."),
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor, max_tool_steps=2)
        state, cfg = _state(
            "Look up order #1042 and invoice INV-2210", conversation_id="conv-2step"
        )

        result = await graph.ainvoke(state, config=cfg)

    assert len(mock_app.state.mock_backend.tool_calls) == 2
    assert len(llm.requests) == 3
    assert llm.requests[2].tools == ()
    assert "INV-2210" in result["messages"][-1].content


@pytest.mark.asyncio
async def test_streaming_answer_before_metadata_and_fenced_json_after_tool_call() -> None:
    async with _open_backend() as (_mock_app, registry, policy, executor):
        answer_first = json.dumps(
            {"answer": "Order #1042 is shipped.", "citations": [], "confidence": 0.95}
        )
        fenced = '```json\n{"confidence": 0.96, "citations": [], "answer": "Invoice sent."}\n```'
        llm = ScriptedLLM(
            [
                tool_step("lookup_order", {"order_number": "#1042"}, call_id="c-af"),
                raw_step(answer_first),
                tool_step("get_invoice", {"invoice_number": "INV-2210"}, call_id="c-fence"),
                raw_step(fenced),
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor)

        res1 = await graph.ainvoke(
            _state("Look up order #1042", conversation_id="conv-af")[0],
            config=make_thread_config("ws-sara", "conv-af"),
        )
        assert res1["messages"][-1].content == "Order #1042 is shipped."

        res2 = await graph.ainvoke(
            _state("Look up invoice INV-2210", conversation_id="conv-fence")[0],
            config=make_thread_config("ws-sara", "conv-fence"),
        )
        assert res2["messages"][-1].content == "Invoice sent."


@pytest.mark.asyncio
async def test_tool_use_failed_retries_without_tools_for_streaming_rag_and_whatsapp() -> None:
    from felops.ports.llm import LLMChunk, LLMError, LLMRequest, LLMResponse, ProviderCaps

    class ToolUseFailedThenOkLLM:
        def __init__(self, *, answer: str, citations: list[int]) -> None:
            self.capabilities = ProviderCaps(tools=True, json_mode=True, max_ctx=8192)
            self.requests: list[LLMRequest] = []
            self._answer = answer
            self._citations = citations

        async def complete(self, req: LLMRequest) -> LLMResponse:
            self.requests.append(req)
            if req.tools:
                raise LLMError(
                    "BadRequestError (status=400)",
                    retryable=False,
                    code="tool_use_failed",
                )
            return LLMResponse(
                text=json.dumps(
                    {
                        "confidence": 0.96,
                        "citations": self._citations,
                        "answer": self._answer,
                    }
                ),
                model="fake-groq",
            )

        async def stream(self, req: LLMRequest):
            self.requests.append(req)
            if req.tools:
                raise LLMError("ValueError", retryable=False, code="tool_use_failed")
            yield LLMChunk(
                delta=json.dumps(
                    {
                        "confidence": 0.96,
                        "citations": self._citations,
                        "answer": self._answer,
                    }
                )
            )
            yield LLMChunk(finish_reason="stop")

    async with _open_backend() as (_mock_app, registry, policy, executor):
        rag_llm = ToolUseFailedThenOkLLM(
            answer="Standard delivery costs AED 25.", citations=[1]
        )
        retriever = FakeRetriever(
            [
                RetrievedChunk(
                    chunk_id="ship-1",
                    source_id="101",
                    content="Standard delivery costs AED 25.",
                    score=0.95,
                    metadata={"source_name": "shipping.txt"},
                )
            ]
        )
        rag_graph = build_graph(
            llm=rag_llm,  # type: ignore[arg-type]
            prompt_store=FilePromptStore(_PROMPTS),
            retriever=retriever,
            tool_registry=registry,
            policy_evaluator=policy,
            tool_executor=executor,
        )
        rag_res = await rag_graph.ainvoke(
            *_state("How much does standard delivery cost?", conversation_id="conv-rag-retry")
        )
        assert len(rag_llm.requests) == 2
        assert len(rag_llm.requests[0].tools) > 0
        assert rag_llm.requests[1].tools == ()
        assert rag_res["handoff"] is None
        assert "AED 25" in rag_res["messages"][-1].content
        assert rag_res["citations"]

        wa_llm = ToolUseFailedThenOkLLM(answer="Order #1042 is shipped.", citations=[1])
        wa_graph = build_graph(
            llm=wa_llm,  # type: ignore[arg-type]
            prompt_store=FilePromptStore(_PROMPTS),
            retriever=retriever,
            tool_registry=registry,
            policy_evaluator=policy,
            tool_executor=executor,
        )
        wa_res = await wa_graph.ainvoke(
            *_state(
                "How much does standard delivery cost?",
                conversation_id="conv-wa-retry",
                channel="whatsapp",
            )
        )
        assert len(wa_llm.requests) == 2
        assert wa_llm.requests[0].json_mode is False
        assert wa_llm.requests[1].tools == ()
        assert wa_llm.requests[1].json_mode is True
        assert wa_res["handoff"] is None
        assert "shipped" in wa_res["messages"][-1].content


@pytest.mark.asyncio
async def test_prompt_lists_available_tools_or_no_live_tools_guidance() -> None:
    async with _open_backend() as (_mock_app, registry, policy, executor):
        retriever = FakeRetriever(
            [
                RetrievedChunk(
                    chunk_id="ship-1",
                    source_id="101",
                    content="Standard delivery costs AED 25.",
                    score=0.95,
                    metadata={"source_name": "shipping.txt"},
                )
            ]
        )

        # Case 1: tools enabled -> lists exact tool IDs in system prompt
        llm_with_tools = ScriptedLLM(
            [answer_step("Standard delivery is AED 25.", confidence=0.95, citations=[1])]
        )
        graph_with_tools = _build_v2_graph(
            llm_with_tools, registry, policy, executor, retriever=retriever
        )
        await graph_with_tools.ainvoke(
            *_state(
                "How much does standard delivery cost?",
                agent_config=_agent_config(("lookup_order", False), ("get_invoice", False)),
                conversation_id="conv-prompt-tools",
            )
        )
        sys_prompt = llm_with_tools.requests[0].messages[0].content
        assert "Available tools in this conversation: lookup_order, get_invoice." in sys_prompt
        assert "LIVE TOOLS UNAVAILABLE" not in sys_prompt

        # Case 2: question route + KB chunks + empty tools -> injects LIVE TOOLS UNAVAILABLE
        llm_no_tools = ScriptedLLM(
            [answer_step("I cannot check live order status.", confidence=0.95, citations=[1])]
        )
        graph_no_tools = _build_v2_graph(
            llm_no_tools, registry, policy, executor, retriever=retriever
        )
        await graph_no_tools.ainvoke(
            *_state(
                "How can I track my order?",
                agent_config=_agent_config(),
                conversation_id="conv-prompt-no-tools",
            )
        )
        no_tools_prompt = llm_no_tools.requests[0].messages[0].content
        assert "LIVE TOOLS UNAVAILABLE:" in no_tools_prompt
        assert "Available tools in this conversation:" not in no_tools_prompt

        # Case 3: tool_use_failed fallback drops tools and injects LIVE TOOLS UNAVAILABLE on retry
        from felops.ports.llm import LLMChunk, LLMError, LLMRequest, LLMResponse, ProviderCaps

        class ToolFailThenRetryLLM:
            def __init__(self) -> None:
                self.capabilities = ProviderCaps(tools=True, json_mode=True, max_ctx=8192)
                self.requests: list[LLMRequest] = []

            async def complete(self, req: LLMRequest) -> LLMResponse:
                raise AssertionError("not used on widget channel")

            async def stream(self, req: LLMRequest):
                self.requests.append(req)
                if req.tools:
                    raise LLMError("BadRequestError", retryable=False, code="tool_use_failed")
                yield LLMChunk(
                    delta=json.dumps(
                        {
                            "confidence": 0.9,
                            "citations": [1],
                            "answer": "I cannot check live order status right now.",
                        }
                    )
                )
                yield LLMChunk(finish_reason="stop")

        fallback_llm = ToolFailThenRetryLLM()
        fallback_graph = build_graph(
            llm=fallback_llm,  # type: ignore[arg-type]
            prompt_store=FilePromptStore(_PROMPTS),
            retriever=retriever,
            tool_registry=registry,
            policy_evaluator=policy,
            tool_executor=executor,
        )
        await fallback_graph.ainvoke(
            *_state(
                "How can I track my order?",
                agent_config=_agent_config(("lookup_order", False)),
                conversation_id="conv-prompt-fallback",
            )
        )
        assert len(fallback_llm.requests) == 2
        first_prompt = fallback_llm.requests[0].messages[0].content
        second_prompt = fallback_llm.requests[1].messages[0].content
        assert "Available tools in this conversation: lookup_order." in first_prompt
        assert "LIVE TOOLS UNAVAILABLE:" in second_prompt


@pytest.mark.asyncio
async def test_whatsapp_retries_without_json_mode_after_json_validate_failed() -> None:
    from felops.ports.llm import LLMError, LLMRequest, LLMResponse, ProviderCaps

    class JsonValidateThenOkLLM:
        def __init__(self) -> None:
            self.capabilities = ProviderCaps(tools=False, json_mode=True, max_ctx=8192)
            self.requests: list[LLMRequest] = []

        async def complete(self, req: LLMRequest) -> LLMResponse:
            self.requests.append(req)
            if req.json_mode:
                raise LLMError(
                    "BadRequestError (status=400)",
                    retryable=False,
                    code="json_validate_failed",
                )
            return LLMResponse(
                text=json.dumps(
                    {
                        "confidence": 0.95,
                        "citations": [1],
                        "answer": "Standard delivery costs AED 25.",
                    }
                ),
                model="fake-groq",
            )

        async def stream(self, req: LLMRequest):  # pragma: no cover - whatsapp uses complete
            raise AssertionError("stream should not be called on whatsapp")
            yield  # type: ignore[misc]

    async with _open_backend() as (_mock_app, registry, policy, executor):
        llm = JsonValidateThenOkLLM()
        retriever = FakeRetriever(
            [
                RetrievedChunk(
                    chunk_id="ship-1",
                    source_id="101",
                    content="Standard delivery costs AED 25.",
                    score=0.95,
                    metadata={"source_name": "shipping.txt"},
                )
            ]
        )
        graph = build_graph(
            llm=llm,  # type: ignore[arg-type]
            prompt_store=FilePromptStore(_PROMPTS),
            retriever=retriever,
            tool_registry=registry,
            policy_evaluator=policy,
            tool_executor=executor,
        )
        res = await graph.ainvoke(
            *_state(
                "How much does standard delivery cost?",
                conversation_id="conv-wa-json-validate",
                channel="whatsapp",
            )
        )

    assert len(llm.requests) == 2
    assert llm.requests[0].json_mode is True
    assert llm.requests[1].json_mode is False
    assert res["handoff"] is None
    assert "AED 25" in res["messages"][-1].content


@pytest.mark.asyncio
async def test_inline_fenced_json_is_unwrapped_and_accepted() -> None:
    async with _open_backend() as (_mock_app, registry, policy, executor):
        inline_fenced = '```json {"confidence": 0.94, "citations": [1], "answer": "AED 25."} ```'
        llm = ScriptedLLM([raw_step(inline_fenced)])
        retriever = FakeRetriever(
            [
                RetrievedChunk(
                    chunk_id="ship-1",
                    source_id="101",
                    content="Standard delivery costs AED 25.",
                    score=0.95,
                    metadata={"source_name": "shipping.txt"},
                )
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor, retriever=retriever)
        res = await graph.ainvoke(
            *_state(
                "How much does standard delivery cost?",
                agent_config=_agent_config(),
                conversation_id="conv-inline-fence",
            )
        )

    assert res["handoff"] is None
    assert res["messages"][-1].content == "AED 25."


@pytest.mark.asyncio
async def test_clarification_decline_matches_whatsapp_without_handoff() -> None:
    decline_json = json.dumps(
        {
            "confidence": 0.0,
            "citations": [],
            "needs_clarification": False,
            "answer": "",
        }
    )
    async with _open_backend() as (mock_app, registry, policy, executor):
        for idx, channel in enumerate(("widget", "whatsapp")):
            llm = ScriptedLLM([raw_step(decline_json)])
            graph = _build_v2_graph(llm, registry, policy, executor)
            state, cfg = _state(
                "Create a shipping label",
                agent_config=_agent_config(("lookup_order", False)),
                conversation_id=f"conv-decline-{idx}",
                channel=channel,
            )
            res = await graph.ainvoke(state, config=cfg)

            assert res["handoff"] is None
            assert not any(e.event_type == "handoff.requested" for e in res["execution_trace"])
            assert "can't perform" in res["messages"][-1].content.lower()
        assert mock_app.state.mock_backend.tool_calls == []


@pytest.mark.asyncio
async def test_valid_gated_json_over_24_chars_before_tool_call_does_not_leak_or_crash() -> None:
    async with _open_backend() as (mock_app, registry, policy, executor):
        gated_json = (
            '{"confidence": 0.95, "citations": [], '
            '"answer": "Checking your live order status right now in Shopify."}'
        )
        llm = ScriptedLLM(
            [
                raw_step(gated_json, tool=tool_step("lookup_order", {"order_number": "#1042"})),
                answer_step("Order #1042 has shipped with TRK8812."),
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor)
        state, cfg = _state("Look up order #1042", conversation_id="conv-gated-pretool")

        deltas: list[str] = []
        final_state = None
        async for mode, payload in graph.astream(
            state, config=cfg, stream_mode=["custom", "values"]
        ):
            if mode == "custom" and isinstance(payload, dict) and "text" in payload:
                deltas.append(payload["text"])
            elif mode == "values":
                final_state = payload

    assert len(mock_app.state.mock_backend.tool_calls) == 1
    assert final_state is not None
    assert final_state["handoff"] is None
    assert "".join(deltas) == "Order #1042 has shipped with TRK8812."
    assert "Checking your live order status" not in "".join(deltas)


@pytest.mark.asyncio
async def test_default_max_tool_steps_is_one_and_duplicate_same_turn_call_is_blocked() -> None:
    async with _open_backend() as (mock_app, registry, policy, executor):
        llm_default = ScriptedLLM(
            [
                tool_step("lookup_order", {"order_number": "#1042"}, call_id="c1"),
                answer_step("Order #1042 has shipped."),
            ]
        )
        default_graph = build_graph(
            llm=llm_default,
            prompt_store=FilePromptStore(_PROMPTS),
            tool_registry=registry,
            policy_evaluator=policy,
            tool_executor=executor,
        )
        await default_graph.ainvoke(
            *_state("Look up order #1042", conversation_id="conv-default-cap")
        )
        assert llm_default.requests[1].tools == ()

        llm_dup = ScriptedLLM(
            [
                tool_step("lookup_order", {"order_number": "#1042"}, call_id="d1"),
                tool_step("lookup_order", {"order_number": "#1042"}, call_id="d2"),
            ]
        )
        dup_graph = _build_v2_graph(llm_dup, registry, policy, executor, max_tool_steps=2)
        dup_res = await dup_graph.ainvoke(
            *_state("Look up order #1042", conversation_id="conv-dup-tool")
        )

    assert [call["callId"] for call in mock_app.state.mock_backend.tool_calls] == ["c1", "d1"]
    assert dup_res["policy_decision"].decision is PolicyDecision.DENY
    assert dup_res["policy_decision"].reason == "duplicate_tool_call"
    final = next(
        event.data
        for event in dup_res["execution_trace"]
        if event.event_type == EventType.MESSAGE_FINAL.value
    )
    assert "authorized" not in final["text"].lower()
    assert "shipped" in final["text"]
    assert "TRK8812" in final["text"]


@pytest.mark.asyncio
async def test_duplicate_key_json_rejected_on_whatsapp_and_streaming_clarification() -> None:
    dup_wa = '{"confidence": 0.95, "confidence": 0.99, "citations": [1], "answer": "AED 25."}'
    dup_clarify = (
        '{"confidence": 0.95, "citations": [], "needs_clarification": true, '
        '"needs_clarification": false, "answer": "Order number?"}'
    )
    retriever = FakeRetriever(
        [
            RetrievedChunk(
                chunk_id="ship-1",
                source_id="101",
                content="Standard delivery costs AED 25.",
                score=0.95,
                metadata={"source_name": "shipping.txt"},
            )
        ]
    )
    async with _open_backend() as (_mock_app, registry, policy, executor):
        wa_graph = _build_v2_graph(
            ScriptedLLM([raw_step(dup_wa)]),
            registry,
            policy,
            executor,
            retriever=retriever,
        )
        wa_res = await wa_graph.ainvoke(
            *_state(
                "How much does standard delivery cost?",
                agent_config=_agent_config(),
                conversation_id="conv-wa-dup-json",
                channel="whatsapp",
            )
        )
        assert wa_res["handoff"] is HandoffReason.LOW_CONFIDENCE

        stream_graph = _build_v2_graph(
            ScriptedLLM([raw_step(dup_clarify)]),
            registry,
            policy,
            executor,
        )
        stream_res = await stream_graph.ainvoke(
            *_state("Look up my order", conversation_id="conv-stream-dup-clarify")
        )
        assert stream_res["handoff"] is HandoffReason.LOW_CONFIDENCE


@pytest.mark.asyncio
async def test_hybrid_question_tool_low_chunk_score_preserves_tool_confidence_fallback() -> None:
    low_score_retriever = FakeRetriever(
        [
            RetrievedChunk(
                chunk_id="ship-1",
                source_id="101",
                content="Orders ship via Aramex.",
                score=0.35,
                metadata={"source_name": "shipping.txt"},
            )
        ]
    )
    async with _open_backend() as (_mock_app, registry, policy, executor):
        llm = ScriptedLLM(
            [
                tool_step("lookup_order", {"order_number": "#1042"}, call_id="c-low"),
                raw_step('{"citations": [], "answer": "Order #1042 shipped via TRK8812."}'),
            ]
        )
        graph = _build_v2_graph(llm, registry, policy, executor, retriever=low_score_retriever)
        res = await graph.ainvoke(
            *_state("How can I track my order?", conversation_id="conv-hybrid-score")
        )

    assert res["handoff"] is None
    assert res["confidence"] == pytest.approx(0.9)
    assert "TRK8812" in res["messages"][-1].content


@pytest.mark.asyncio
async def test_clarification_only_tool_use_failed_retry_uses_no_tools_prompt() -> None:
    from felops.ports.llm import LLMChunk, LLMError, LLMRequest, LLMResponse, ProviderCaps

    class ClarifyRetryLLM:
        def __init__(self) -> None:
            self.capabilities = ProviderCaps(tools=True, json_mode=True, max_ctx=8192)
            self.requests: list[LLMRequest] = []

        async def complete(self, req: LLMRequest) -> LLMResponse:
            raise AssertionError("not called on widget")

        async def stream(self, req: LLMRequest):
            self.requests.append(req)
            if req.tools:
                raise LLMError("BadRequestError", retryable=False, code="tool_use_failed")
            yield LLMChunk(
                delta=json.dumps(
                    {
                        "confidence": 0.9,
                        "citations": [],
                        "needs_clarification": True,
                        "answer": "Could you share your order number?",
                    }
                )
            )
            yield LLMChunk(finish_reason="stop")

    async with _open_backend() as (_mock_app, registry, policy, executor):
        llm = ClarifyRetryLLM()
        graph = build_graph(
            llm=llm,  # type: ignore[arg-type]
            prompt_store=FilePromptStore(_PROMPTS),
            tool_registry=registry,
            policy_evaluator=policy,
            tool_executor=executor,
        )
        res = await graph.ainvoke(
            *_state("Look up my order", conversation_id="conv-clarify-retry")
        )

    assert len(llm.requests) == 2
    assert llm.requests[1].tools == ()
    assert "No live tools can be invoked on this retry." in llm.requests[1].messages[0].content
    assert "provided tools" not in llm.requests[1].messages[0].content
    assert res["needs_clarification"] is True


@pytest.mark.asyncio
async def test_parallel_tool_calls_log_dropped_names_without_arguments(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from felops.ports.llm import (
        LLMChunk,
        LLMRequest,
        LLMResponse,
        LLMToolCall,
        ProviderCaps,
    )

    class ParallelToolLLM:
        def __init__(self) -> None:
            self.capabilities = ProviderCaps(tools=True, json_mode=True, max_ctx=8192)
            self.calls = 0

        async def complete(self, req: LLMRequest) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    text="",
                    model="fake",
                    finish_reason="tool_calls",
                    tool_calls=(
                        LLMToolCall("c1", "lookup_order", {"order_number": "#1042"}),
                        LLMToolCall("c2", "get_invoice", {"invoice_number": "SECRET-99"}),
                    ),
                )
            return LLMResponse(
                text=json.dumps({"confidence": 0.95, "citations": [], "answer": "Shipped."}),
                model="fake",
            )

        async def stream(self, req: LLMRequest):
            self.calls += 1
            if self.calls == 1:
                yield LLMChunk(
                    finish_reason="tool_calls",
                    tool_calls=(
                        LLMToolCall("c1", "lookup_order", {"order_number": "#1042"}),
                        LLMToolCall("c2", "get_case", {"case_id": "SECRET-88"}),
                    ),
                )
            else:
                yield LLMChunk(
                    delta=json.dumps({"confidence": 0.95, "citations": [], "answer": "Shipped."})
                )
                yield LLMChunk(finish_reason="stop")

    async with _open_backend() as (_mock_app, registry, policy, executor):
        with caplog.at_level("WARNING", logger="felops.orchestrator.nodes.reasoner"):
            stream_llm = ParallelToolLLM()
            stream_graph = build_graph(
                llm=stream_llm,  # type: ignore[arg-type]
                prompt_store=FilePromptStore(_PROMPTS),
                tool_registry=registry,
                policy_evaluator=policy,
                tool_executor=executor,
            )
            await stream_graph.ainvoke(
                *_state("Look up order #1042", conversation_id="conv-par-stream")
            )

            wa_llm = ParallelToolLLM()
            wa_graph = build_graph(
                llm=wa_llm,  # type: ignore[arg-type]
                prompt_store=FilePromptStore(_PROMPTS),
                tool_registry=registry,
                policy_evaluator=policy,
                tool_executor=executor,
            )
            await wa_graph.ainvoke(
                *_state(
                    "Look up order #1042",
                    conversation_id="conv-par-wa",
                    channel="whatsapp",
                )
            )

    assert "reasoner ignored 1 parallel tool call(s): get_case" in caplog.text
    assert "reasoner ignored 1 parallel tool call(s): get_invoice" in caplog.text
    assert "SECRET-88" not in caplog.text
    assert "SECRET-99" not in caplog.text
