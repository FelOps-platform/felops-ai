"""Unit tests for Postgres checkpointer factory and strict msgpack serializer."""

from __future__ import annotations

import langgraph.checkpoint.serde._msgpack as _msgpack
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from felops.adapters.postgres import (
    PostgresConfig,
    PostgresPool,
    build_postgres_checkpointer,
    make_checkpoint_serializer,
    setup_postgres_checkpointer,
)
from felops.domain.agent import AgentConfig, AgentInstructions, AgentToolConfig, HandoffReason
from felops.domain.policy import Decision, PolicyDecision
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.state import (
    STATE_TYPES,
    AgentState,
    Approval,
    ApprovalStatus,
    Plan,
    PlanStep,
    TraceEvent,
)
from felops.domain.tools import ProposedToolCall, ToolCall


def test_make_checkpoint_serializer_round_trips_agent_state_under_strict_msgpack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    monkeypatch.setattr(_msgpack, "STRICT_MSGPACK_ENABLED", True)
    serde = make_checkpoint_serializer()
    assert isinstance(serde, JsonPlusSerializer)

    state = AgentState(
        workspace_id="ws-1",
        agent_id="agent-1",
        conversation_id="conv-1",
        agent_config=AgentConfig(
            name="Support",
            instructions=AgentInstructions(role="Help customers"),
            tools=[AgentToolConfig(tool_id="lookup_order", requires_approval=False)],
        ),
        effective_tools={"customer_support": ["lookup_order"]},
        messages=[HumanMessage(content="Where is my order?")],
        plan=Plan(steps=[PlanStep(description="Check order", tool_id="lookup_order")], cursor=0),
        retrieved_context=[
            RetrievedChunk(
                chunk_id="c1",
                source_id="s1",
                content="Orders ship in 24h.",
                score=0.91,
            )
        ],
        proposed_tool_call=ProposedToolCall(
            tool_id="lookup_order",
            arguments={"order_id": "1042"},
        ),
        selected_tool_call=ToolCall(
            call_id="call-1",
            tool_id="lookup_order",
            arguments={"order_id": "1042"},
            params_hash="abc123",
            idem_key="idem-1",
        ),
        policy_decision=Decision(
            decision=PolicyDecision.REQUIRE_APPROVAL,
            reason="needs approval",
        ),
        pending_approvals=[
            Approval(
                call_id="call-1",
                tool_id="lookup_order",
                params={"order_id": "1042"},
                params_hash="abc123",
                status=ApprovalStatus.PENDING,
            )
        ],
        execution_trace=[TraceEvent(event_type="router", data={"route": "task"})],
        handoff=HandoffReason.TOOL_FAILED,
    )

    channels = {
        "agent_config": state.agent_config,
        "effective_tools": state.effective_tools,
        "messages": state.messages,
        "plan": state.plan,
        "retrieved_context": state.retrieved_context,
        "proposed_tool_call": state.proposed_tool_call,
        "selected_tool_call": state.selected_tool_call,
        "policy_decision": state.policy_decision,
        "pending_approvals": state.pending_approvals,
        "execution_trace": state.execution_trace,
        "handoff": state.handoff,
    }

    encoded = serde.dumps_typed(channels)
    decoded = serde.loads_typed(encoded)
    assert isinstance(decoded["agent_config"], AgentConfig)
    assert decoded["agent_config"].name == "Support"
    assert isinstance(decoded["plan"], Plan)
    assert isinstance(decoded["retrieved_context"][0], RetrievedChunk)
    assert decoded["retrieved_context"][0].content == "Orders ship in 24h."
    assert isinstance(decoded["proposed_tool_call"], ProposedToolCall)
    assert isinstance(decoded["selected_tool_call"], ToolCall)
    assert decoded["policy_decision"].decision is PolicyDecision.REQUIRE_APPROVAL
    assert decoded["pending_approvals"][0].status is ApprovalStatus.PENDING
    assert isinstance(decoded["execution_trace"][0], TraceEvent)
    assert decoded["handoff"] is HandoffReason.TOOL_FAILED
    assert STATE_TYPES


def test_build_postgres_checkpointer_requires_running_event_loop() -> None:
    pool = PostgresPool(PostgresConfig(dsn="postgresql://felops:pw@127.0.0.1:1/felops"))
    with pytest.raises(RuntimeError, match="running asyncio event loop"):
        build_postgres_checkpointer(pool)


@pytest.mark.asyncio
async def test_build_and_setup_postgres_checkpointer_in_running_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = PostgresPool(PostgresConfig(dsn="postgresql://felops:pw@127.0.0.1:1/felops"))
    checkpointer = build_postgres_checkpointer(pool)

    assert isinstance(checkpointer, AsyncPostgresSaver)
    assert checkpointer.conn is pool.raw_pool
    assert isinstance(checkpointer.serde, JsonPlusSerializer)
    assert pool.is_open is False  # building checkpointer opens zero sockets

    setup_called = False

    async def _fake_setup() -> None:
        nonlocal setup_called
        setup_called = True

    monkeypatch.setattr(checkpointer, "setup", _fake_setup)
    await setup_postgres_checkpointer(checkpointer)
    assert setup_called is True
