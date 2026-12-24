"""Unit tests for the router node: LLM-backed with EN+AR deterministic fallback (1.5, 4.7)."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from felops.domain.agent import DEFAULT_SUB_AGENT_ID, HandoffReason
from felops.domain.conversation import ConversationMode
from felops.domain.router import RouterMessage, RouterRequest, RouterResult
from felops.domain.state import AgentState
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.nodes import make_router_node
from felops.orchestrator.nodes.router import _contains_any, router
from felops.ports.prompts import PromptScope, PromptVersion
from felops.services.conversation_manager import ConversationManager

_QA_SEED = Path(__file__).resolve().parents[3] / "fixtures" / "qa" / "qa_seed.jsonl"


def _state(
    *texts: str,
    conversation_mode: str = "active",
) -> AgentState:
    return AgentState(
        workspace_id="ws-test",
        agent_id="agent-test",
        conversation_mode=conversation_mode,
        messages=[HumanMessage(content=text) for text in texts],
    )


def _load_qa_questions() -> list[tuple[str, str]]:
    cases: list[tuple[str, str]] = []
    with _QA_SEED.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            cases.append((f"{record['id']}-en", record["question"]["en"]))
            cases.append((f"{record['id']}-ar", record["question"]["ar"]))
    return cases


class TestHumanControl:
    def test_human_control_mode_wins_over_content(self):
        result = router(_state("How much is delivery?", conversation_mode="human_control"))
        assert result == {"route": "human_control"}

    def test_human_control_mode_has_no_handoff(self):
        result = router(_state("hello", conversation_mode="human_control"))
        assert "handoff" not in result

    @pytest.mark.parametrize("text", ["How much is delivery?", "I want to talk to a human"])
    def test_closed_mode_routes_to_human_control_without_handoff(self, text: str):
        result = router(_state(text, conversation_mode="closed"))
        assert result == {"route": "human_control"}
        assert "handoff" not in result


class TestMakeRouterNode:
    def test_returns_sync_router_when_no_conversation_manager(self):
        assert make_router_node() is router and make_router_node(None) is router

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED])
    async def test_async_refreshes_silent_mode_and_sub_agent_id(self, mode: ConversationMode):
        cm, ctx = ConversationManager(), WorkspaceContext(workspace_id="ws-test")
        await cm.set_mode(ctx, "conv-silent", mode, actor="op-1")
        state = _state("I want to speak to a human", conversation_mode="active").model_copy(
            update={"conversation_id": "conv-silent"}
        )
        assert await make_router_node(cm)(state) == {
            "route": "human_control",
            "conversation_mode": mode.value,
            "sub_agent_id": DEFAULT_SUB_AGENT_ID,
        }

    @pytest.mark.asyncio
    async def test_async_refreshes_active_and_falls_back_when_missing_or_blank(self):
        cm, ctx = ConversationManager(), WorkspaceContext(workspace_id="ws-test")
        await cm.request_assistance(ctx, "conv-active", actor="system")
        await cm.set_mode(ctx, "conv-active", ConversationMode.ACTIVE)
        node = make_router_node(cm)
        active = _state(
            "What is your refund policy?", conversation_mode="assistance_requested"
        ).model_copy(update={"conversation_id": "conv-active"})
        assert await node(active) == {
            "route": "question",
            "conversation_mode": ConversationMode.ACTIVE.value,
            "sub_agent_id": DEFAULT_SUB_AGENT_ID,
        }
        missing = _state("What is your refund policy?", conversation_mode="closed").model_copy(
            update={"conversation_id": "conv-missing"}
        )
        assert await node(missing) == {"route": "human_control"}
        blank = _state("hello", conversation_mode="active").model_copy(
            update={"conversation_id": "  "}
        )
        assert await node(blank) == {"route": "greeting"}


class TestEmptyInput:
    @pytest.mark.parametrize("text", ["", "   ", "\n\t "])
    def test_empty_or_whitespace_routes_greeting(self, text):
        assert router(_state(text)) == {"route": "greeting"}

    def test_no_messages_routes_greeting(self):
        state = AgentState(workspace_id="ws-test", agent_id="agent-test")
        assert router(state) == {"route": "greeting"}


class TestGreeting:
    @pytest.mark.parametrize(
        "text",
        [
            "hi",
            "Hello",
            "hey there",
            "good morning",
            "good afternoon!",
            "good evening",
            "thanks",
            "thank you",
            "bye",
            "goodbye",
            "مرحبا",
            "مرحباً",
            "أهلا",
            "اهلا",
            "أهلاً",
            "السلام عليكم",
            "وعليكم السلام",
            "صباح الخير",
            "مساء الخير",
            "شكرا",
            "شكراً",
            "شكرًا",
            "مع السلامة",
        ],
    )
    def test_greetings(self, text):
        assert router(_state(text)) == {"route": "greeting"}


class TestQuestion:
    @pytest.mark.parametrize(
        "text",
        [
            "What is your refund policy?",
            "What is the refund order policy?",
            "How does refund order processing work?",
            "How many days do I have to return an item?",
            "Can I return a wardrobe that has already been assembled?",
            "Do you ship to the United Kingdom?",
            "When will I receive my refund after returning an item?",
            "How can I track my order?",
            "I placed an order 3 hours ago and it has not shipped. "
            "Can I still cancel it free of charge?",
            "Can I still cancel it free of charge?",
            "what is your refund policy",
            "tell me about your warranty",
            "ما هي سياسة الاسترجاع؟",
            "كم يومًا لدي لإرجاع منتج؟",
            "هل تشحنون إلى المملكة المتحدة؟",
            "كيف أتتبع طلبي؟",
            "متى أستلم المبلغ المسترد بعد إرجاع المنتج؟",
            "أخبرني عن الضمان",
            "I need some information about delivery",
        ],
    )
    def test_questions(self, text):
        assert router(_state(text)) == {"route": "question"}

    def test_greeting_plus_question_routes_question(self):
        assert router(_state("hello, how much is delivery?")) == {
            "route": "question"
        }
        assert router(_state("مرحبا، كم تكلفة التوصيل؟")) == {"route": "question"}


class TestQaSeedQuestions:
    @pytest.mark.parametrize("case_id,text", _load_qa_questions(), ids=lambda value: value)
    def test_qa_seed_questions_route_question(self, case_id, text):
        assert router(_state(text)) == {"route": "question"}


class TestTask:
    @pytest.mark.parametrize(
        "text",
        [
            "Cancel my order",
            "cancel my order?",
            "I want to cancel my order",
            "refund my order please",
            "refund order #1042 for 120 AED",
            "issue a refund for order 123",
            "Please change my delivery address",
            "I need to update my phone number",
            "modify my booking",
            "book a delivery slot",
            "send me the invoice",
            "create a return request",
            "delete my account",
            "look up order 123",
            "lookup order 123",
            "check my order status",
            "track my order",
            "ألغ طلبي",
            "أريد إلغاء طلبي",
            "الغاء الطلب",
            "غيّر عنوان التوصيل",
            "أريد تعديل الطلب",
            "احجز موعد التوصيل",
            "أرسل لي الفاتورة",
            "أنشئ طلب إرجاع",
            "تحقق من حالة طلبي",
            "تتبع طلبي",
        ],
    )
    def test_task_imperatives(self, text):
        assert router(_state(text)) == {"route": "task"}

    def test_task_beats_greeting(self):
        assert router(_state("hello, cancel my order")) == {"route": "task"}


class TestStatusLookup:
    """Customer-specific live lookups are tasks even when phrased as questions."""

    @pytest.mark.parametrize(
        "text",
        [
            "Where is my order #1042?",
            "Where is my order?",
            "Where is order #1042?",
            "Where's my order?",
            "What is the status of my order #1042?",
            "What is my order status?",
            "What is the status of invoice INV-2210?",
            "What is the status of my case CASE-5512?",
            "What's the status of order 1042?",
            "Where is my invoice INV-2210?",
            "What is the status of my ticket TKT-9?",
            "أين طلبي رقم #1042؟",
            "اين طلبي رقم 1042؟",
            "أين طلبي؟",
            "وين طلبي؟",
            "ما حالة طلبي؟",
            "ما هي حالة طلبي رقم 1042؟",
            "حالة الطلب #1042",
            "ما حالة فاتورتي؟",
            "ما حالة الفاتورة INV-2210؟",
            "ما حالة قضيتي؟",
            "ما حالة تذكرتي؟",
            "مرحبا، ما حالة طلبي #1042؟",
            "السلام عليكم حالة الطلب #1042",
        ],
    )
    def test_explicit_status_lookups_route_task(self, text):
        assert router(_state(text)) == {"route": "task"}

    @pytest.mark.parametrize(
        "text",
        [
            "How can I track my order?",
            "كيف أتتبع طلبي؟",
            "Where do you ship?",
            "What is your refund policy?",
            "What is the refund order policy?",
            "Can I cancel my order?",
            "When will I receive my refund after returning an item?",
            "What is the warranty status policy?",
            "What is the status policy for orders?",
            "Where is your refund policy?",
            "Where is the order policy?",
            "Where is the order number located?",
            "Where is the order confirmation email?",
            "Where is the order shipped from?",
            "What is the order status lifecycle?",
            "What is the status of the order cancellation policy?",
            "How do I check the status of my order?",
            "ما هي سياسة حالة الطلب؟",
            "كيف أتحقق من حالة طلبي؟",
        ],
    )
    def test_status_words_in_policy_or_how_to_questions_stay_question(self, text):
        assert router(_state(text)) == {"route": "question"}


class TestPoliteActionRequests:
    """Second-person requests are actions, not capability questions."""

    @pytest.mark.parametrize(
        "text",
        [
            "Can you cancel my order?",
            "Could you change my address?",
            "Would you send me the invoice?",
            "Will you cancel my order?",
            "Can you please update my phone number?",
            "Could you kindly modify my booking?",
            "Can you help me cancel my order?",
            "Please cancel my order?",
            "هل يمكنك إلغاء طلبي؟",
            "ممكن تعديل عنواني؟",
            "هل تستطيع إلغاء طلبي؟",
            "لو سمحت أرسل لي الفاتورة؟",
        ],
    )
    def test_polite_requests_route_task(self, text):
        assert router(_state(text)) == {"route": "task"}

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Can you cancel my order?", "task"),
            ("Could you change my address?", "task"),
            ("Would you send me the invoice?", "task"),
            ("هل يمكنك إلغاء طلبي؟", "task"),
            ("ممكن تعديل عنواني؟", "task"),
            ("Can I cancel my order?", "question"),
            ("هل يمكنني إلغاء طلبي؟", "question"),
        ],
    )
    def test_review_regression_cases(self, text, expected):
        assert router(_state(text)) == {"route": expected}

    @pytest.mark.parametrize(
        "text",
        [
            "Can I cancel my order?",
            "Could I change my address?",
            "How do I return an item?",
            "What is your refund policy?",
            "Can you tell me your refund policy?",
            "Can you tell me if I can cancel my order?",
            "هل يمكنني إلغاء طلبي؟",
            "هل يمكنني تعديل عنواني؟",
            "كيف يمكنني إلغاء طلبي؟",
            "هل يمكنك أن تخبرني بسياسة الاسترجاع؟",
        ],
    )
    def test_capability_and_policy_questions_stay_question(self, text):
        assert router(_state(text)) == {"route": "question"}


class TestAssistanceRequest:
    @pytest.mark.parametrize(
        "text",
        [
            "I want to talk to a human",
            "let me speak to a representative",
            "can I speak to someone",
            "I need a support agent",
            "أريد التحدث مع موظف",
            "أريد إنسان",
            "أحتاج ممثل خدمة العملاء",
        ],
    )
    def test_assistance_requests_route_greeting_with_handoff(self, text):
        result = router(_state(text))
        assert result == {
            "route": "greeting",
            "handoff": HandoffReason.ASSISTANCE_REQUESTED,
        }

    def test_assistance_request_beats_task_intent(self):
        result = router(_state("cancel my order and give me a human"))
        assert result["route"] == "greeting"
        assert result["handoff"] == HandoffReason.ASSISTANCE_REQUESTED


class TestTermBoundaryCollisions:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Does a human review refund requests?", "question"),
            ("Does an agent review refund requests?", "question"),
            ("هل يراجع شخص ما الطلب؟", "question"),
            ("What is your policy on personal data?", "question"),
            ("ما سياسة البيانات الشخصية؟", "question"),
            ("هل الأطعمة الغذائية قابلة للإرجاع؟", "question"),
            ("المنتج غير متاح", "question"),
            ("معدل الطلبات", "question"),
            ("البيانات الشخصية", "question"),
            ("I want to change my address", "task"),
            ("أريد تغيير عنواني", "task"),
            ("cancel my order", "task"),
            ("ألغي طلبي", "task"),
            ("I want to talk to a human", "handoff"),
            ("أريد التحدث مع موظف", "handoff"),
            ("connect me to an agent", "handoff"),
            ("Can I talk to a human?", "handoff"),
            ("أبغى أكلم موظف", "handoff"),
            ("غيّر عنواني من فضلك", "task"),
            ("هل غير متاح الدفع عند الاستلام؟", "question"),
        ],
        ids=[
            "human-policy-question",
            "agent-policy-question",
            "person-question",
            "personal-data-question-en",
            "personal-data-question-ar",
            "food-question",
            "غير-collision",
            "عدل-collision",
            "شخص-collision",
            "change-address-en",
            "change-address-ar",
            "cancel-order-en",
            "cancel-order-ar",
            "human-request-en",
            "human-request-ar",
            "connect-agent-en",
            "talk-to-human-question-form",
            "human-request-ar-dialect",
            "change-address-ar-imperative",
            "ghayr-mutah-question",
        ],
    )
    def test_boundary_collisions_and_explicit_intents(self, text, expected):
        result = router(_state(text))

        if expected == "handoff":
            assert result == {
                "route": "greeting",
                "handoff": HandoffReason.ASSISTANCE_REQUESTED,
            }
        else:
            assert result == {"route": expected}

    @pytest.mark.parametrize(
        ("text", "term"),
        [
            ("this is a history book", "hi"),
            ("the agentic system is ready", "agent"),
            ("البيانات الشخصية", "شخص"),
            ("الأطعمة الغذائية", "الغ"),
            ("معدل الطلبات", "عدل"),
        ],
    )
    def test_terms_do_not_match_inside_unrelated_words(self, text, term):
        assert not _contains_any(text, (term,))

    @pytest.mark.parametrize(
        "text",
        [
            "وموظف",
            "فموظف",
            "بموظف",
            "كموظف",
            "لموظف",
            "الموظف",
            "والموظف",
            "بالموظف",
            "وللموظف",
        ],
    )
    def test_arabic_terms_allow_attached_proclitics(self, text):
        assert _contains_any(text, ("موظف",))


class TestMessageScanning:
    def test_latest_human_message_wins_over_assistant_message(self):
        state = AgentState(
            workspace_id="ws-test",
            agent_id="agent-test",
            messages=[
                HumanMessage(content="hello"),
                AIMessage(content="How can I help?"),
                HumanMessage(content="cancel my order"),
            ],
        )
        assert router(state) == {"route": "task"}

    def test_content_blocks_are_flattened(self):
        state = AgentState(
            workspace_id="ws-test",
            agent_id="agent-test",
            messages=[
                HumanMessage(
                    content=[
                        {"type": "text", "text": "What is your "},
                        {"type": "text", "text": "refund policy?"},
                    ]
                )
            ],
        )
        assert router(state) == {"route": "question"}

    def test_whitespace_is_collapsed_before_matching(self):
        assert router(_state("  cancel   my   order  ")) == {"route": "task"}


class TestNoTraceEvent:
    @pytest.mark.parametrize(
        "text",
        ["", "hello", "cancel my order", "What is your refund policy?"],
    )
    def test_router_never_emits_trace(self, text):
        result = router(_state(text))
        assert "execution_trace" not in result
        assert set(result) <= {"route", "handoff"}


class _SpyIntentRouter:
    def __init__(
        self,
        result: RouterResult | None = None,
        *,
        exc: Exception | None = None,
    ) -> None:
        self._result = result or RouterResult(intent="question")
        self._exc = exc
        self.requests: list[RouterRequest] = []

    async def classify(self, request: RouterRequest) -> RouterResult:
        self.requests.append(request)
        if self._exc is not None:
            raise self._exc
        return self._result


class _SpyPromptStore:
    def __init__(self, version: str = "sha256:router-spy", template: str = "classify") -> None:
        self._version = version
        self._template = template
        self.calls: list[tuple[str, str | None]] = []

    def resolve(self, name: str, sub_agent_id: str | None = None) -> PromptVersion:
        self.calls.append((name, sub_agent_id))
        return PromptVersion(
            name=name,
            version=self._version,
            template=self._template,
            scope=PromptScope.PLATFORM,
        )


class _StubConversationManager:
    def __init__(self, thread: object | None) -> None:
        self._thread = thread
        self.calls: list[tuple[WorkspaceContext, str]] = []

    async def get_thread(self, ctx: WorkspaceContext, conversation_id: str):
        self.calls.append((ctx, conversation_id))
        return self._thread


class TestIntentRouterIntegration:
    @pytest.mark.parametrize("bad_limit", [True, False, -1, 1.5, "6"])
    def test_max_history_messages_validation_rejects_invalid_values(self, bad_limit):
        with pytest.raises(ValueError, match="max_history_messages"):
            make_router_node(max_history_messages=bad_limit)

    @pytest.mark.asyncio
    async def test_max_history_messages_zero_is_allowed_and_sends_empty_history(self):
        spy = _SpyIntentRouter(RouterResult(intent="task"))
        node = make_router_node(intent_router=spy, max_history_messages=0)
        state = AgentState(
            workspace_id="ws-test",
            agent_id="agent-test",
            messages=[
                HumanMessage(content="Can you check my order?"),
                AIMessage(content="What is your order number?"),
                HumanMessage(content="#1042"),
            ],
        )
        result = await node(state)
        assert result == {"route": "task"}
        assert len(spy.requests) == 1
        assert spy.requests[0].history == ()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("intent", "expected"),
        [
            ("question", {"route": "question"}),
            ("task", {"route": "task"}),
            ("greeting", {"route": "greeting"}),
            (
                "assistance_requested",
                {"route": "greeting", "handoff": HandoffReason.ASSISTANCE_REQUESTED},
            ),
        ],
    )
    async def test_intent_router_maps_all_four_intents_without_trace(self, intent, expected):
        spy = _SpyIntentRouter(RouterResult(intent=intent))
        node = make_router_node(intent_router=spy)
        result = await node(_state("ambiguous message"))
        assert result == expected
        assert "execution_trace" not in result
        assert len(spy.requests) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["human_control", "closed"])
    async def test_state_silent_modes_skip_intent_router_and_prompt_store(self, mode):
        spy = _SpyIntentRouter(RouterResult(intent="task"))
        store = _SpyPromptStore()
        node = make_router_node(prompt_store=store, intent_router=spy)
        result = await node(_state("cancel my order", conversation_mode=mode))
        assert result == {"route": "human_control"}
        assert spy.requests == []
        assert store.calls == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED])
    async def test_refreshed_silent_modes_skip_intent_router_and_prompt_store(self, mode):
        cm, ctx = ConversationManager(), WorkspaceContext(workspace_id="ws-test")
        await cm.set_mode(ctx, "conv-silent", mode, actor="op-1")
        spy = _SpyIntentRouter(RouterResult(intent="task"))
        store = _SpyPromptStore()
        node = make_router_node(cm, prompt_store=store, intent_router=spy)
        state = _state("I need a human", conversation_mode="active").model_copy(
            update={"conversation_id": "conv-silent"}
        )
        result = await node(state)
        assert result == {
            "route": "human_control",
            "conversation_mode": mode.value,
            "sub_agent_id": DEFAULT_SUB_AGENT_ID,
        }
        assert spy.requests == []
        assert store.calls == []

    @pytest.mark.parametrize("mode", ["human_control", "closed"])
    def test_sync_prompt_store_path_skips_resolve_in_silent_modes(self, mode):
        store = _SpyPromptStore()
        node = make_router_node(prompt_store=store)
        result = node(_state("hello", conversation_mode=mode))
        assert result == {"route": "human_control"}
        assert store.calls == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("text", ["", "   \n\t  "])
    async def test_empty_input_skips_intent_router_and_prompt_store(self, text):
        cm, ctx = ConversationManager(), WorkspaceContext(workspace_id="ws-test")
        await cm.get_or_create_thread(ctx, "conv-empty")
        spy = _SpyIntentRouter(RouterResult(intent="task"))
        store = _SpyPromptStore()
        node = make_router_node(cm, prompt_store=store, intent_router=spy)
        state = _state(text).model_copy(update={"conversation_id": "conv-empty"})
        result = await node(state)
        assert result == {
            "route": "greeting",
            "conversation_mode": ConversationMode.ACTIVE.value,
            "sub_agent_id": DEFAULT_SUB_AGENT_ID,
        }
        assert spy.requests == []
        assert store.calls == []

    @pytest.mark.asyncio
    async def test_no_messages_skips_intent_router_and_prompt_store(self):
        spy = _SpyIntentRouter(RouterResult(intent="task"))
        store = _SpyPromptStore()
        node = make_router_node(prompt_store=store, intent_router=spy)
        state = AgentState(workspace_id="ws-test", agent_id="agent-test")
        result = await node(state)
        assert result == {"route": "greeting"}
        assert spy.requests == []
        assert store.calls == []

    @pytest.mark.asyncio
    async def test_history_extraction_filters_skips_latest_human_and_bounds(self):
        spy = _SpyIntentRouter(RouterResult(intent="task"))
        node = make_router_node(intent_router=spy, max_history_messages=3)
        state = AgentState(
            workspace_id="ws-test",
            agent_id="agent-test",
            messages=[
                SystemMessage(content="system instruction"),
                HumanMessage(content="Earlier turn"),
                AIMessage(content="Earlier reply"),
                ToolMessage(content='{"ok": true}', tool_call_id="tc-1"),
                HumanMessage(
                    content=[
                        {"type": "text", "text": "Can you check"},
                        {"type": "text", "text": "my order?"},
                    ]
                ),
                AIMessage(content="Sure, what is the order number?"),
                HumanMessage(content="#1042"),
            ],
        )
        await node(state)
        assert len(spy.requests) == 1
        req = spy.requests[0]
        assert req.user_message == "#1042"
        assert req.history == (
            RouterMessage(role="assistant", content="Earlier reply"),
            RouterMessage(role="user", content="Can you check\nmy order?"),
            RouterMessage(role="assistant", content="Sure, what is the order number?"),
        )

    @pytest.mark.asyncio
    async def test_history_extraction_with_trailing_ai_message_still_excludes_latest_human(self):
        spy = _SpyIntentRouter(RouterResult(intent="task"))
        node = make_router_node(intent_router=spy, max_history_messages=6)
        state = AgentState(
            workspace_id="ws-test",
            agent_id="agent-test",
            messages=[
                HumanMessage(content="First question"),
                AIMessage(content="First answer"),
                HumanMessage(content="Latest human"),
                AIMessage(content="Trailing assistant note"),
            ],
        )
        await node(state)
        assert len(spy.requests) == 1
        req = spy.requests[0]
        assert req.user_message == "Latest human"
        assert req.history == (
            RouterMessage(role="user", content="First question"),
            RouterMessage(role="assistant", content="First answer"),
            RouterMessage(role="assistant", content="Trailing assistant note"),
        )

    @pytest.mark.asyncio
    async def test_prompt_versions_merge_from_dict_and_fallback_from_single_version(self):
        spy_dict = _SpyIntentRouter(
            RouterResult(
                intent="question",
                prompt_version="sha256:ignored",
                prompt_versions={"router": "sha256:dict-v1", "router_extra": "sha256:extra-v1"},
            )
        )
        state = _state("policy question").model_copy(
            update={"prompt_versions": {"existing": "sha256:keep"}}
        )
        result_dict = await make_router_node(intent_router=spy_dict)(state)
        assert result_dict == {
            "route": "question",
            "prompt_versions": {
                "existing": "sha256:keep",
                "router": "sha256:dict-v1",
                "router_extra": "sha256:extra-v1",
            },
        }
        assert "execution_trace" not in result_dict

        spy_single = _SpyIntentRouter(
            RouterResult(
                intent="task",
                prompt_version="sha256:single-v1",
                prompt_versions={},
            )
        )
        result_single = await make_router_node(intent_router=spy_single)(state)
        assert result_single == {
            "route": "task",
            "prompt_versions": {
                "existing": "sha256:keep",
                "router": "sha256:single-v1",
            },
        }

        spy_empty = _SpyIntentRouter(
            RouterResult(intent="greeting", prompt_version=None, prompt_versions={})
        )
        result_empty = await make_router_node(intent_router=spy_empty)(state)
        assert result_empty == {"route": "greeting"}
        assert "prompt_versions" not in result_empty

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("cancel my order SECRET_CUSTOMER_TEXT_4412", {"route": "task"}),
            (
                "I want to talk to a human SECRET_CUSTOMER_TEXT_4412",
                {"route": "greeting", "handoff": HandoffReason.ASSISTANCE_REQUESTED},
            ),
        ],
    )
    async def test_exception_falls_back_deterministically_with_sanitized_log(
        self, caplog: pytest.LogCaptureFixture, text: str, expected: dict
    ):
        cm, ctx = ConversationManager(), WorkspaceContext(workspace_id="ws\ntest\x00id")
        await cm.get_or_create_thread(ctx, "conv\r\tid")
        spy = _SpyIntentRouter(exc=RuntimeError("leaked: SENSITIVE_PII_TEXT_9981"))
        store = _SpyPromptStore(version="sha256:fallback-router")
        node = make_router_node(cm, prompt_store=store, intent_router=spy)
        state = AgentState(
            workspace_id="ws\ntest\x00id",
            agent_id="agent-test",
            sub_agent_id="sub\nagent",
            conversation_id="conv\r\tid",
            messages=[HumanMessage(content=text)],
        )
        with caplog.at_level(logging.WARNING, logger="felops.orchestrator.nodes.router"):
            result = await node(state)

        assert result == {
            **expected,
            "conversation_mode": ConversationMode.ACTIVE.value,
            "sub_agent_id": DEFAULT_SUB_AGENT_ID,
        }
        assert "prompt_versions" not in result
        assert store.calls == []
        assert "execution_trace" not in result
        assert "SENSITIVE_PII_TEXT_9981" not in caplog.text
        assert "SECRET_CUSTOMER_TEXT_4412" not in caplog.text
        assert "error_type=RuntimeError" in caplog.text
        assert r"ws\ntest\x00id" in caplog.text
        assert r"conv\r\tid" in caplog.text

    @pytest.mark.asyncio
    async def test_exception_fallback_does_not_double_crash_when_prompt_store_fails(self):
        class _BrokenPromptStore:
            def __init__(self) -> None:
                self.calls: list[tuple[str, str | None]] = []

            def resolve(self, name: str, sub_agent_id: str | None = None) -> PromptVersion:
                self.calls.append((name, sub_agent_id))
                raise OSError("broken prompt store")

        broken_store = _BrokenPromptStore()
        spy = _SpyIntentRouter(exc=RuntimeError("router boom"))
        node = make_router_node(prompt_store=broken_store, intent_router=spy)
        result = await node(_state("Cancel my order"))
        assert result == {"route": "task"}
        assert "prompt_versions" not in result
        assert broken_store.calls == []

    @pytest.mark.asyncio
    async def test_cancelled_intent_router_propagates_cancelled_error(self):
        class _BlockingIntentRouter:
            def __init__(self) -> None:
                self.started = asyncio.Event()
                self.block = asyncio.Event()

            async def classify(self, request: RouterRequest) -> RouterResult:
                self.started.set()
                await self.block.wait()
                raise AssertionError("unreachable after cancellation")

        blocking = _BlockingIntentRouter()
        node = make_router_node(intent_router=blocking)
        task = asyncio.create_task(node(_state("Cancel my order")))
        await blocking.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    @pytest.mark.asyncio
    async def test_combined_conversation_manager_passes_refreshed_sub_agent_id(self):
        thread = SimpleNamespace(
            mode=ConversationMode.ACTIVE,
            active_sub_agent_id="billing_specialist",
        )
        cm = _StubConversationManager(thread)
        spy = _SpyIntentRouter(RouterResult(intent="task"))
        node = make_router_node(cm, intent_router=spy)
        state = _state("Check invoice INV-2210").model_copy(
            update={
                "conversation_id": "conv-sub",
                "sub_agent_id": "customer_support",
            }
        )
        result = await node(state)
        assert len(spy.requests) == 1
        assert spy.requests[0].sub_agent_id == "billing_specialist"
        assert result == {
            "route": "task",
            "conversation_mode": ConversationMode.ACTIVE.value,
            "sub_agent_id": "billing_specialist",
        }
