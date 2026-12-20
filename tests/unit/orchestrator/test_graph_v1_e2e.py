"""Small end-to-end checks for Graph v1 routing and safe response branches."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from felops.adapters.prompts.file_store import FilePromptStore
from felops.domain.agent import HandoffReason
from felops.domain.conversation import ConversationMode
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.state import AgentConfig, AgentInstructions, AgentState
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import build_graph, make_thread_config
from felops.ports.llm import LLMChunk, LLMRequest
from felops.services.conversation_manager import ConversationManager
from tests.fakes.llm import StubLLMProvider
from tests.fakes.retriever import FakeRetriever

ROOT = Path(__file__).resolve().parents[3]


class JsonAnswerLLM(StubLLMProvider):
    """Test provider returning a structured answer citing the first chunk."""

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[LLMRequest] = []

    async def complete(self, req: LLMRequest):
        self.requests.append(req)
        return await super().complete(req)

    async def stream(self, req: LLMRequest):
        self.requests.append(req)
        yield LLMChunk(delta=self._reply(req))
        yield LLMChunk(finish_reason="stop")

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
    llm = JsonAnswerLLM()
    graph = build_graph(
        llm=llm,
        prompt_store=FilePromptStore(ROOT / "prompts"),
        retriever=retriever,
    )
    state, config = _state(text, thread="grounded")
    state.agent_config = AgentConfig(
        name="Mina Support",
        instructions=AgentInstructions(
            role="Answer delivery questions using verified policy.",
            language_constraints="Match the customer's language in English or Arabic.",
            response_format="Use one concise sentence.",
        ),
    )
    result = await graph.ainvoke(state, config=config)
    assert len(llm.requests) == 1
    system_prompt = llm.requests[0].messages[0].content
    assert "You are the customer support sub-agent for this business" in system_prompt
    config_values = (
        "Agent name: Mina Support",
        "Configured role: Answer delivery questions using verified policy.",
        "Language constraints: Match the customer's language in English or Arabic.",
        "Response format: Use one concise sentence.",
    )
    assert "<agent_config_data>" in system_prompt
    assert "</agent_config_data>" in system_prompt
    positions = [system_prompt.index(value) for value in config_values]
    assert positions == sorted(positions)
    assert system_prompt.index("You are the customer support sub-agent") < positions[0]
    assert positions[-1] < system_prompt.index("Answer the customer")
    assert system_prompt.index("Answer the customer") < system_prompt.index("[1] chunk_id=")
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
            event.event_type == "retrieval.completed" for event in result["execution_trace"]
        )

    # assistance branch must emit handoff.requested
    graph = build_graph()
    state, config = _state("I want to speak to a human", thread="assist-handoff")
    result = await graph.ainvoke(state, config=config)
    handoff_events = [e for e in result["execution_trace"] if e.event_type == "handoff.requested"]
    assert len(handoff_events) == 1
    assert handoff_events[0].data["reason"] == "assistance_requested"

    # task fallback must NOT emit handoff.requested (no state.handoff is set)
    graph = build_graph()
    state, config = _state("Can you cancel my order?", thread="task-no-handoff")
    result = await graph.ainvoke(state, config=config)
    assert not any(e.event_type == "handoff.requested" for e in result["execution_trace"])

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


@pytest.mark.asyncio
async def test_multi_turn_graph_resets_low_confidence_state_across_turns():
    graph = build_graph(llm=JsonAnswerLLM())
    first_turn, config = _state("What is the return window?", thread="multi-turn-reset")

    first_result = await graph.ainvoke(first_turn, config=config)

    assert first_result["handoff"] == HandoffReason.LOW_CONFIDENCE
    assert first_result["citations"] == []
    first_final = next(
        event.data
        for event in first_result["execution_trace"]
        if event.event_type == "message.final"
    )
    assert first_final["citations"] == []
    assert "verified information" in first_final["text"]

    # A partial update leaves prior checkpointed channels in place until
    # guardrails_in resets the turn-scoped values.
    second_result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Hello")]},
        config=config,
    )

    assert second_result["route"] == "greeting"
    assert second_result["handoff"] is None
    assert second_result["retrieved_context"] == []
    assert second_result["draft_answer"] is None
    assert second_result["citations"] == []
    assert second_result["confidence"] == 0.0
    assert second_result["guardrails_blocked"] is False
    assert second_result["messages"][-1].content == "Hello! How can I help you today?"


@pytest.mark.asyncio
async def test_closed_mode_exits_silently_without_llm_retrieval_or_guardrail_refusal():
    retriever = FakeRetriever()
    retriever.seed(
        [
            RetrievedChunk(
                chunk_id="delivery-1",
                source_id="shipping-delivery",
                content="Standard delivery costs AED 25.",
                score=0.95,
                metadata={"source_name": "Shipping and delivery"},
            )
        ],
        workspace_id="ws-e2e",
        agent_id="agent-e2e",
    )
    llm = JsonAnswerLLM()
    graph = build_graph(
        llm=llm,
        prompt_store=FilePromptStore(ROOT / "prompts"),
        retriever=retriever,
        guardrails_block_predicate=lambda _text: True,
    )
    state, config = _state("What is the return window?", thread="closed-mode")
    state.conversation_mode = "closed"
    result = await graph.ainvoke(state, config=config)

    assert result["route"] == "human_control"
    assert result["guardrails_blocked"] is False
    assert not any(isinstance(message, AIMessage) for message in result["messages"])
    assert not any(event.event_type == "message.final" for event in result["execution_trace"])
    assert not any(event.event_type == "retrieval.completed" for event in result["execution_trace"])
    assert llm.requests == []
    assert retriever.calls == []


@pytest.mark.asyncio
async def test_graph_with_conversation_manager_silences_and_resumes_with_checkpoint_history():
    cm = ConversationManager()
    ctx = WorkspaceContext(workspace_id="ws-e2e")
    retriever = FakeRetriever()
    retriever.seed(
        [
            RetrievedChunk(
                chunk_id="delivery-1",
                source_id="shipping-delivery",
                content="Standard delivery costs AED 25.",
                score=0.95,
                metadata={"source_name": "Shipping and delivery"},
            )
        ],
        workspace_id="ws-e2e",
        agent_id="agent-e2e",
    )
    llm = JsonAnswerLLM()
    graph = build_graph(
        llm=llm,
        prompt_store=FilePromptStore(ROOT / "prompts"),
        retriever=retriever,
        conversation_manager=cm,
        guardrails_block_predicate=lambda _text: True,
    )
    await cm.set_mode(ctx, "cm-flow", ConversationMode.HUMAN_CONTROL, actor="op-1")
    silent_state, config = _state("Customer question during takeover", thread="cm-flow")
    silent_result = await graph.ainvoke(silent_state, config=config)

    assert silent_result["conversation_mode"] == "human_control"
    assert silent_result["route"] == "human_control"
    assert silent_result["guardrails_blocked"] is False
    assert not any(isinstance(m, AIMessage) for m in silent_result["messages"])
    assert not any(e.event_type == "message.final" for e in silent_result["execution_trace"])
    assert llm.requests == []
    assert retriever.calls == []

    # One-way MVP: human_control cannot revert; assistance_requested can dismiss to active.
    from felops.domain.conversation import InvalidModeTransitionError

    with pytest.raises(InvalidModeTransitionError):
        await cm.set_mode(ctx, "cm-flow", ConversationMode.ACTIVE, actor="op-1")

    resumed_graph = build_graph(
        checkpointer=graph.checkpointer,
        llm=llm,
        prompt_store=FilePromptStore(ROOT / "prompts"),
        retriever=retriever,
        conversation_manager=cm,
    )
    await cm.request_assistance(ctx, "cm-active", actor="system")
    await cm.set_mode(ctx, "cm-active", ConversationMode.ACTIVE)
    resumed_state, active_config = _state(
        "How much does standard delivery cost?", thread="cm-active"
    )
    resumed_state.conversation_mode = "assistance_requested"
    resumed_result = await resumed_graph.ainvoke(resumed_state, config=active_config)

    assert resumed_result["conversation_mode"] == "active"
    assert len(llm.requests) == 1
    assert any(isinstance(m, AIMessage) for m in resumed_result["messages"])
    human_texts = [
        m.content for m in resumed_result["messages"] if isinstance(m, HumanMessage)
    ]
    assert human_texts == ["How much does standard delivery cost?"]


@pytest.mark.asyncio
async def test_graph_with_conversation_manager_fails_closed_when_get_thread_raises():
    class _FailingCM(ConversationManager):
        async def get_thread(self, ctx, conversation_id):  # noqa: ANN001
            raise RuntimeError("db down")

    llm = JsonAnswerLLM()
    retriever = FakeRetriever()
    graph = build_graph(
        llm=llm,
        prompt_store=FilePromptStore(ROOT / "prompts"),
        retriever=retriever,
        conversation_manager=_FailingCM(),
    )
    state, config = _state("How much does standard delivery cost?", thread="cm-fail-closed")
    with pytest.raises(RuntimeError, match="db down"):
        await graph.ainvoke(state, config=config)

    assert llm.requests == []
    assert retriever.calls == []
