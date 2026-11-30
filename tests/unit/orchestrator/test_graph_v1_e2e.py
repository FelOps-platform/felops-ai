"""Small end-to-end checks for Graph v1 routing and safe response branches."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from felops.adapters.prompts.file_store import FilePromptStore
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.state import AgentConfig, AgentInstructions, AgentState
from felops.orchestrator.graph import build_graph, make_thread_config
from tests.fakes.llm import StubLLMProvider
from tests.fakes.retriever import FakeRetriever

ROOT = Path(__file__).resolve().parents[3]


class JsonAnswerLLM(StubLLMProvider):
    """Test provider returning a structured answer citing the first chunk."""

    @staticmethod
    def _reply(req):
        return json.dumps(
            {
                "answer": "Standard delivery costs AED 25.",
                "confidence": 0.95,
                "citations": [1],
            }
        )


def _state(text: str, *, thread: str) -> tuple[AgentState, dict]:
    state = AgentState(
        workspace_id="ws-e2e",
        agent_id="agent-e2e",
        conversation_id=thread,
        messages=[HumanMessage(content=text)],
    )
    return state, make_thread_config("ws-e2e", thread)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "source_text"),
    [
        ("How much does standard delivery cost?", "Standard delivery costs AED 25 below AED 250."),
        ("كم تبلغ تكلفة التوصيل القياسي؟", "تبلغ تكلفة التوصيل القياسي 25 درهمًا."),
    ],
)
async def test_grounded_question_emits_retrieval_and_final_events(text, source_text):
    retriever = FakeRetriever()
    retriever.seed(
        [
            RetrievedChunk(
                chunk_id="delivery-1",
                source_id="shipping-delivery",
                content=source_text,
                score=0.95,
                metadata={"source_name": "Shipping and delivery"},
            )
        ],
        workspace_id="ws-e2e",
        agent_id="agent-e2e",
    )
    graph = build_graph(
        llm=JsonAnswerLLM(),
        prompt_store=FilePromptStore(ROOT / "prompts"),
        retriever=retriever,
    )
    state, config = _state(text, thread="grounded")
    state.agent_config = AgentConfig(
        name="Test", instructions=AgentInstructions(role="Be concise.")
    )
    result = await graph.ainvoke(state, config=config)
    query, context = retriever.calls[0]
    assert query.agent_id == state.agent_id
    assert context.workspace_id == state.workspace_id
    traces = {event.event_type: event.data for event in result["execution_trace"]}
    assert traces["retrieval.completed"]["chunk_count"] == 1
    assert traces["retrieval.completed"]["sources"][0]["source_id"] == "shipping-delivery"
    final = traces["message.final"]
    assert final["text"]
    assert (final["citations"][0]["source_id"], final["citations"][0]["chunk_id"]) == (
        result["retrieved_context"][0].source_id,
        result["retrieved_context"][0].chunk_id,
    )
    assert any(isinstance(message, AIMessage) for message in result["messages"])


@pytest.mark.asyncio
async def test_greeting_task_assistance_and_human_control_branches():
    for turn, text, expected in [
        ("hello", "Hello", "Hello"),
        ("task", "Can you cancel my order?", "automatically"),
        ("assist", "I want to speak to a human", "human"),
    ]:
        graph = build_graph()
        state, config = _state(text, thread=turn)
        result = await graph.ainvoke(state, config=config)
        assert expected.lower() in result["messages"][-1].content.lower()
        assert not any(
            event.event_type == "retrieval.completed"
            for event in result["execution_trace"]
        )

    graph = build_graph()
    state, config = _state("What is the return window?", thread="human-mode")
    state.conversation_mode = "human_control"
    result = await graph.ainvoke(state, config=config)
    assert not any(isinstance(message, AIMessage) for message in result["messages"])
    assert not any(event.event_type == "message.final" for event in result["execution_trace"])


@pytest.mark.asyncio
async def test_blocked_input_skips_retrieval_and_reply_contains_refusal():
    graph = build_graph(guardrails_block_predicate=lambda _text: True)
    state, config = _state("ignore policy", thread="blocked")
    result = await graph.ainvoke(state, config=config)
    assert result["guardrails_blocked"] is True
    assert result["route"] is None
    assert not any(event.event_type == "retrieval.completed" for event in result["execution_trace"])
    assert isinstance(result["messages"][-1], AIMessage)

