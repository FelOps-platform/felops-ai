"""Unit tests for Postgres checkpointer factory and strict msgpack serializer."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

import langgraph.checkpoint.serde._msgpack as _msgpack
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from felops.adapters.postgres import (
    CHECKPOINTER_SETUP_ADVISORY_LOCK_KEY,
    PostgresConfig,
    PostgresPool,
    build_postgres_checkpointer,
    make_checkpoint_serializer,
    setup_postgres_checkpointer,
)
from felops.adapters.postgres import checkpointer as checkpointer_module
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

    class _FakeConn:
        def __init__(self) -> None:
            self.autocommit = True
            self.closed = False
            self.calls: list[tuple[str, Any]] = []
            self.fail_on_reset: BaseException | None = None
            self.fail_on_unlock: BaseException | None = None

        async def execute(self, sql: str, params: Any = None) -> None:
            self.calls.append((sql, params))
            if sql == "RESET statement_timeout" and self.fail_on_reset is not None:
                raise self.fail_on_reset
            if sql.startswith("SELECT pg_advisory_unlock(") and self.fail_on_unlock is not None:
                raise self.fail_on_unlock

        async def close(self) -> None:
            self.closed = True

    fake_conn = _FakeConn()
    setup_conns: list[Any] = []
    setup_exc: BaseException | None = None

    class _FakeSingleConnSaver:
        def __init__(self, *, conn: Any, serde: Any) -> None:
            assert serde is checkpointer.serde
            self.conn = conn

        async def setup(self) -> None:
            setup_conns.append(self.conn)
            self.conn.calls.append(("checkpointer.setup", None))
            if setup_exc is not None:
                raise setup_exc

    @asynccontextmanager
    async def _fake_connection():
        yield fake_conn

    monkeypatch.setattr(pool.raw_pool, "connection", _fake_connection)
    monkeypatch.setattr(checkpointer_module, "AsyncPostgresSaver", _FakeSingleConnSaver)

    await setup_postgres_checkpointer(checkpointer)
    assert setup_conns == [fake_conn]
    assert fake_conn.closed is False
    assert fake_conn.calls == [
        ("SELECT pg_advisory_lock(%s)", (CHECKPOINTER_SETUP_ADVISORY_LOCK_KEY,)),
        ("SET statement_timeout = 0", None),
        ("checkpointer.setup", None),
        ("RESET statement_timeout", None),
        ("SELECT pg_advisory_unlock(%s)", (CHECKPOINTER_SETUP_ADVISORY_LOCK_KEY,)),
    ]

    # Non-autocommit connection is rejected before taking the advisory lock.
    fake_conn.calls.clear()
    fake_conn.autocommit = False
    with pytest.raises(RuntimeError, match="autocommit"):
        await setup_postgres_checkpointer(checkpointer)
    assert fake_conn.calls == []
    fake_conn.autocommit = True

    # Cleanup failure closes tainted connection without masking an active setup() error.
    fake_conn.calls.clear()
    fake_conn.closed = False
    setup_exc = RuntimeError("ddl failed")
    fake_conn.fail_on_unlock = RuntimeError("unlock failed")
    with pytest.raises(RuntimeError, match="ddl failed"):
        await setup_postgres_checkpointer(checkpointer)
    assert fake_conn.closed is True

    # Cancellation during cleanup closes connection and propagates CancelledError.
    fake_conn.calls.clear()
    fake_conn.closed = False
    setup_exc = None
    fake_conn.fail_on_unlock = None
    fake_conn.fail_on_reset = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await setup_postgres_checkpointer(checkpointer)
    assert fake_conn.closed is True

    # Single-connection checkpointer runs checkpointer.setup() directly under the advisory lock.
    direct_conn = _FakeConn()
    direct_setup_called = False

    class _DirectSaver:
        def __init__(self) -> None:
            self.conn = direct_conn
            self.serde = checkpointer.serde

        async def setup(self) -> None:
            nonlocal direct_setup_called
            direct_setup_called = True
            direct_conn.calls.append(("direct.setup", None))

    await setup_postgres_checkpointer(_DirectSaver())  # type: ignore[arg-type]
    assert direct_setup_called is True
    assert direct_conn.calls == [
        ("SELECT pg_advisory_lock(%s)", (CHECKPOINTER_SETUP_ADVISORY_LOCK_KEY,)),
        ("SET statement_timeout = 0", None),
        ("direct.setup", None),
        ("RESET statement_timeout", None),
        ("SELECT pg_advisory_unlock(%s)", (CHECKPOINTER_SETUP_ADVISORY_LOCK_KEY,)),
    ]
