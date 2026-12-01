"""Unit tests for the P1 retriever node (task 1.5)."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from felops.domain.agent import HandoffReason
from felops.domain.retrieval_types import Filter, Query, RetrievedChunk
from felops.domain.state import AgentState
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.nodes.retriever import make_retriever_node
from felops.orchestrator.nodes.retriever import retriever as default_retriever
from tests.fakes.retriever import FakeRetriever


def _state(
    *texts: str,
    workspace_id: str = "ws-test",
    agent_id: str = "agent-test",
) -> AgentState:
    return AgentState(
        workspace_id=workspace_id,
        agent_id=agent_id,
        messages=[HumanMessage(content=text) for text in texts],
    )


def _chunk(
    chunk_id: str,
    source_id: str,
    *,
    content: str = "chunk body",
    score: float = 0.0,
    source_name: str | None = None,
) -> RetrievedChunk:
    metadata = {} if source_name is None else {"source_name": source_name}
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_id=source_id,
        content=content,
        score=score,
        metadata=metadata,
    )


class TestRetrievalCall:
    @pytest.mark.asyncio
    async def test_scopes_query_with_workspace_and_agent(self):
        fake = FakeRetriever([_chunk("c1", "src-1", score=0.9)])
        node = make_retriever_node(fake)
        state = _state("how much is delivery", workspace_id="ws-a", agent_id="agent-b")

        await node(state)

        assert len(fake.calls) == 1
        query, ctx = fake.calls[0]
        assert isinstance(query, Query)
        assert query.text == "how much is delivery"
        assert query.agent_id == state.agent_id
        assert query.k == 5
        assert query.source_id is None
        assert query.filter == Filter()
        assert isinstance(ctx, WorkspaceContext)
        assert ctx.workspace_id == state.workspace_id

    @pytest.mark.asyncio
    async def test_configured_k_is_forwarded_and_applied(self):
        fake = FakeRetriever(
            [
                _chunk("c1", "src-1", score=0.9),
                _chunk("c2", "src-1", score=0.8),
                _chunk("c3", "src-2", score=0.7),
                _chunk("c4", "src-2", score=0.6),
            ]
        )
        node = make_retriever_node(fake, k=2)

        update = await node(_state("delivery time"))

        assert fake.calls[0][0].k == 2
        assert [chunk.chunk_id for chunk in update["retrieved_context"]] == ["c1", "c2"]

    @pytest.mark.asyncio
    async def test_uses_latest_human_message_not_assistant_message(self):
        fake = FakeRetriever([_chunk("c1", "src-1")])
        node = make_retriever_node(fake)
        state = AgentState(
            workspace_id="ws-test",
            agent_id="agent-test",
            messages=[
                HumanMessage(content="first question"),
                AIMessage(content="assistant reply"),
                HumanMessage(content="latest question"),
            ],
        )

        await node(state)

        assert fake.calls[0][0].text == "latest question"

    @pytest.mark.asyncio
    async def test_content_blocks_are_flattened_into_query(self):
        fake = FakeRetriever([_chunk("c1", "src-1")])
        node = make_retriever_node(fake)
        state = AgentState(
            workspace_id="ws-test",
            agent_id="agent-test",
            messages=[
                HumanMessage(
                    content=[
                        {"type": "text", "text": "how much "},
                        {"type": "text", "text": "is delivery"},
                    ]
                )
            ],
        )

        await node(state)

        assert fake.calls[0][0].text == "how much  is delivery"


class TestRetrievedContext:
    @pytest.mark.asyncio
    async def test_returns_chunks_in_retrieval_order(self):
        chunks = [
            _chunk("c1", "src-1", score=0.9),
            _chunk("c2", "src-2", score=0.8),
        ]
        node = make_retriever_node(FakeRetriever(chunks))

        update = await node(_state("delivery"))

        assert [chunk.chunk_id for chunk in update["retrieved_context"]] == ["c1", "c2"]


class TestTraceEvent:
    @pytest.mark.asyncio
    async def test_event_type_and_exact_data_keys(self):
        node = make_retriever_node(FakeRetriever([_chunk("c1", "src-1")]))

        update = await node(_state("delivery"))

        assert len(update["execution_trace"]) == 1
        event = update["execution_trace"][0]
        assert event.event_type == "retrieval.completed"
        assert set(event.data) == {"sources", "chunk_count"}
        assert event.data["chunk_count"] == 1

    @pytest.mark.asyncio
    async def test_sources_are_deduplicated_in_retrieval_order(self):
        chunks = [
            _chunk("c1", "src-1", score=0.9, source_name="Shipping Policy"),
            _chunk("c2", "src-2", score=0.8, source_name="Returns Policy"),
            _chunk("c3", "src-1", score=0.7, source_name="Shipping Policy"),
            _chunk("c4", "src-3", score=0.6),
        ]
        node = make_retriever_node(FakeRetriever(chunks))

        update = await node(_state("delivery and returns"))

        sources = update["execution_trace"][0].data["sources"]
        assert sources == [
            {"source_id": "src-1", "source_name": "Shipping Policy"},
            {"source_id": "src-2", "source_name": "Returns Policy"},
            {"source_id": "src-3", "source_name": "src-3"},
        ]
        assert update["execution_trace"][0].data["chunk_count"] == 4

    @pytest.mark.asyncio
    async def test_event_never_contains_raw_chunk_text(self):
        secret = "CONFIDENTIAL customer-specific chunk body"
        node = make_retriever_node(FakeRetriever([_chunk("c1", "src-1", content=secret)]))

        update = await node(_state("delivery"))

        event = update["execution_trace"][0]
        assert secret not in json.dumps(event.data)


class TestNoOpPaths:
    @pytest.mark.asyncio
    async def test_missing_retriever_returns_empty_context_and_zero_count(self):
        node = make_retriever_node(None)

        update = await node(_state("delivery"))

        assert update["retrieved_context"] == []
        assert set(update["execution_trace"][0].data) == {"sources", "chunk_count"}
        assert update["execution_trace"][0].data == {"sources": [], "chunk_count": 0}

    @pytest.mark.asyncio
    async def test_default_module_retriever_is_a_no_op(self):
        update = await default_retriever(_state("delivery"))

        assert update["retrieved_context"] == []
        assert update["execution_trace"][0].data["chunk_count"] == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("text", ["", "   "])
    async def test_empty_text_does_not_call_retriever(self, text):
        fake = FakeRetriever([_chunk("c1", "src-1")])
        node = make_retriever_node(fake)

        update = await node(_state(text))

        assert fake.calls == []
        assert update["retrieved_context"] == []
        assert update["execution_trace"][0].data == {"sources": [], "chunk_count": 0}

    @pytest.mark.asyncio
    async def test_no_human_message_does_not_call_retriever(self):
        fake = FakeRetriever([_chunk("c1", "src-1")])
        node = make_retriever_node(fake)
        state = AgentState(workspace_id="ws-test", agent_id="agent-test")

        update = await node(state)

        assert fake.calls == []
        assert update["retrieved_context"] == []


class TestFailureHandling:
    @pytest.mark.asyncio
    async def test_exception_sets_low_confidence_handoff(self):
        fake = FakeRetriever(forced_exception=RuntimeError("transport down"))
        node = make_retriever_node(fake)

        update = await node(_state("delivery"))

        assert update["retrieved_context"] == []
        assert update["handoff"] == HandoffReason.LOW_CONFIDENCE
        assert update["confidence"] == 0.0
        assert update["execution_trace"][0].data == {"sources": [], "chunk_count": 0}

    @pytest.mark.asyncio
    async def test_exception_details_never_enter_state(self):
        marker = "secret-dsn-value"
        fake = FakeRetriever(forced_exception=RuntimeError(marker))
        node = make_retriever_node(fake)

        update = await node(_state("delivery"))

        assert marker not in json.dumps(update, default=str)
