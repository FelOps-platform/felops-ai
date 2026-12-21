"""Unit tests for the P1 input guardrails node (task 1.5)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from felops.domain.agent import DEFAULT_SUB_AGENT_ID, HandoffReason
from felops.domain.conversation import ConversationMode
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.state import AgentState, Plan, PlanStep
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.nodes.guardrails import (
    guardrails_in,
    make_guardrails_in_node,
)
from felops.services.conversation_manager import ConversationManager

_EXPECTED_RESET = {
    "guardrails_blocked": False,
    "route": None,
    "retrieved_context": [],
    "draft_answer": None,
    "citations": [],
    "confidence": 0.0,
    "handoff": None,
    "plan": None,
    "plan_step_args": {},
    "plan_started_at": None,
    "plan_elapsed_seconds": 0.0,
    "proposed_tool_call": None,
    "selected_tool_call": None,
    "policy_decision": None,
    "tool_selection_error": None,
    "turn_tool_calls": [],
    "needs_clarification": False,
    "active_approval_id": None,
    "approved_by": None,
    "prompt_versions": {},
}


def _state(*, text: str = "Hello", conversation_mode: str = "active") -> AgentState:
    return AgentState(
        workspace_id="ws-test",
        agent_id="agent-test",
        conversation_mode=conversation_mode,
        messages=[HumanMessage(content=text)],
    )


class TestDefaultPassThrough:
    def test_default_node_passes_and_returns_reset_channels(self):
        update = guardrails_in(_state())
        assert update == _EXPECTED_RESET

    def test_default_node_does_not_emit_trace_event(self):
        update = guardrails_in(_state())
        assert "execution_trace" not in update

    def test_default_node_does_not_touch_messages(self):
        update = guardrails_in(_state(text="hi"))
        assert "messages" not in update


class TestStaleStateReset:
    def test_stale_checkpointed_values_are_cleared(self):
        stale = AgentState(
            workspace_id="ws-test",
            agent_id="agent-test",
            locale="ar",
            messages=[HumanMessage(content="next turn")],
            route="question",
            retrieved_context=[
                RetrievedChunk(chunk_id="c1", source_id="s1", content="old chunk")
            ],
            draft_answer="stale draft",
            citations=[{"source_id": "s1", "chunk_id": "c1"}],
            confidence=0.9,
            handoff=HandoffReason.LOW_CONFIDENCE,
            guardrails_blocked=False,
            plan=Plan(steps=[PlanStep(step_id="step_1", description="stale step")], cursor=1),
            plan_step_args={"step_1": {"order_id": "1042"}},
            plan_started_at=datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc),
            plan_elapsed_seconds=12.5,
            needs_clarification=True,
            active_approval_id="apr_stale",
            approved_by="usr_stale",
        )
        update = guardrails_in(stale)
        assert stale.locale == "ar"
        assert "locale" not in update
        assert update["route"] is None
        assert update["retrieved_context"] == []
        assert update["draft_answer"] is None
        assert update["citations"] == []
        assert update["confidence"] == 0.0
        assert update["handoff"] is None
        assert update["plan"] is None
        assert update["plan_step_args"] == {}
        assert update["plan_started_at"] is None
        assert update["plan_elapsed_seconds"] == 0.0
        assert update["guardrails_blocked"] is False
        assert update["needs_clarification"] is False
        assert update["active_approval_id"] is None
        assert update["approved_by"] is None

    def test_reset_lists_are_fresh_per_call(self):
        first = guardrails_in(_state())
        second = guardrails_in(_state())
        assert first["retrieved_context"] is not second["retrieved_context"]
        assert first["citations"] is not second["citations"]
        assert first["turn_tool_calls"] is not second["turn_tool_calls"]
        assert first["plan_step_args"] is not second["plan_step_args"]


class TestBlockPredicate:
    def test_block_predicate_true_sets_blocked_flag(self):
        node = make_guardrails_in_node(block_predicate=lambda text: "forbidden" in text)
        update = node(_state(text="this is forbidden content"))
        assert update["guardrails_blocked"] is True
        assert update["route"] is None
        assert update["retrieved_context"] == []
        assert update["draft_answer"] is None
        assert update["citations"] == []
        assert update["confidence"] == 0.0
        assert update["handoff"] is None

    def test_block_predicate_false_passes(self):
        node = make_guardrails_in_node(block_predicate=lambda text: "forbidden" in text)
        update = node(_state(text="a normal question"))
        assert update["guardrails_blocked"] is False

    def test_blocked_turn_emits_no_trace_event(self):
        node = make_guardrails_in_node(block_predicate=lambda text: True)
        update = node(_state(text="block me"))
        assert "execution_trace" not in update

    def test_block_predicate_reads_latest_human_message_only(self):
        captured: list[str] = []

        def predicate(text: str) -> bool:
            captured.append(text)
            return False

        state = AgentState(
            workspace_id="ws-test",
            agent_id="agent-test",
            messages=[
                HumanMessage(content="first human turn"),
                AIMessage(content="assistant reply"),
                HumanMessage(content="latest human turn"),
            ],
        )
        make_guardrails_in_node(block_predicate=predicate)(state)
        assert captured == ["latest human turn"]

    def test_block_predicate_handles_content_blocks(self):
        captured: list[str] = []

        def predicate(text: str) -> bool:
            captured.append(text)
            return False

        state = AgentState(
            workspace_id="ws-test",
            agent_id="agent-test",
            messages=[
                HumanMessage(
                    content=[{"type": "text", "text": "blocked words here"}]
                )
            ],
        )
        make_guardrails_in_node(block_predicate=predicate)(state)
        assert captured == ["blocked words here"]

    def test_no_human_message_does_not_raise(self):
        state = AgentState(workspace_id="ws-test", agent_id="agent-test")
        node = make_guardrails_in_node(block_predicate=lambda text: bool(text))
        assert node(state)["guardrails_blocked"] is False


class TestSilentConversationModes:
    @pytest.mark.parametrize("mode", ["human_control", "closed"])
    def test_sync_silent_mode_bypasses_block_predicate(self, mode: str):
        called = False

        def predicate(_text: str) -> bool:
            nonlocal called
            called = True
            return True

        update = make_guardrails_in_node(block_predicate=predicate)(
            _state(text="forbidden text", conversation_mode=mode)
        )
        assert (called, update["guardrails_blocked"], update["route"]) == (False, False, None)
        assert "execution_trace" not in update

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED])
    async def test_async_refreshes_silent_mode_and_bypasses_block_predicate(
        self, mode: ConversationMode
    ):
        cm, ctx, called = ConversationManager(), WorkspaceContext(workspace_id="ws-test"), False
        await cm.set_mode(ctx, "conv-silent", mode, actor="operator-1")

        def predicate(_text: str) -> bool:
            nonlocal called
            called = True
            return True

        node = make_guardrails_in_node(block_predicate=predicate, conversation_manager=cm)
        state = _state(text="forbidden text", conversation_mode="active").model_copy(
            update={"conversation_id": "conv-silent"}
        )
        update = await node(state)
        assert (called, update["guardrails_blocked"], update["conversation_mode"]) == (
            False,
            False,
            mode.value,
        )
        assert update["sub_agent_id"] == DEFAULT_SUB_AGENT_ID

    @pytest.mark.asyncio
    async def test_async_refreshes_active_and_falls_back_when_missing_or_blank(self):
        cm, ctx = ConversationManager(), WorkspaceContext(workspace_id="ws-test")
        await cm.request_assistance(ctx, "conv-resume", actor="system")
        await cm.set_mode(ctx, "conv-resume", ConversationMode.ACTIVE)
        node = make_guardrails_in_node(
            block_predicate=lambda text: "forbidden" in text, conversation_manager=cm
        )
        upd = await node(
            _state(text="forbidden text", conversation_mode="assistance_requested").model_copy(
                update={"conversation_id": "conv-resume"}
            )
        )
        assert (upd["guardrails_blocked"], upd["conversation_mode"], upd["sub_agent_id"]) == (
            True,
            ConversationMode.ACTIVE.value,
            DEFAULT_SUB_AGENT_ID,
        )

        upd_missing = await node(
            _state(text="hello", conversation_mode="closed").model_copy(
                update={"conversation_id": "conv-missing"}
            )
        )
        assert upd_missing["guardrails_blocked"] is False and "conversation_mode" not in upd_missing
        upd_blank = await node(
            _state(text="forbidden", conversation_mode="active").model_copy(
                update={"conversation_id": "   "}
            )
        )
        assert upd_blank["guardrails_blocked"] is True and "conversation_mode" not in upd_blank
