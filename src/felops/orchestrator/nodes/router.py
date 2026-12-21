"""Router node — deterministic AR+EN intent classifier (P1, task 1.5).

The P1 router is a small, auditable rule table rather than a model call.  It
reads the latest ``HumanMessage`` (scanning backwards, because assistant
messages stay in the thread) and writes only the ``route`` channel plus an
optional ``handoff`` for explicit human-assistance requests.

Rule precedence:

1. ``conversation_mode`` in ``("human_control", "closed")`` → ``human_control``
   (graph ends without an AI reply).
2. Empty/whitespace input → ``greeting`` (clarification path).
3. Explicit human-assistance request → ``greeting`` with
   ``HandoffReason.ASSISTANCE_REQUESTED`` so the responder can give a
   localized handoff notice.
4. Explicit action/task imperatives → ``task`` (P1 cannot execute them).
   Polite request forms aimed at the agent ("Can you cancel my order?",
   "ممكن تعديل عنواني؟") are requests, not capability questions, so they
   route ``task`` even though they carry a question mark.  Customer-specific
   live status lookups ("Where is my order #1042?", "ما حالة طلبي؟") are
   requests too, so they route ``task`` despite their question form.
5. Greeting/small-talk only when no question or task intent is present.
6. Everything else, including policy questions, → ``question``.

No trace event is emitted; tests intentionally prohibit a router event.

Import rule: only felops.domain and felops.ports are imported here.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable
from functools import lru_cache
from typing import Any

from felops.domain.agent import HandoffReason
from felops.domain.conversation import ConversationMode
from felops.domain.state import AgentState
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.nodes._message_utils import latest_human_text
from felops.ports.conversations import ConversationManagerPort
from felops.ports.prompts import PromptNotFound, PromptStore

logger = logging.getLogger(__name__)

_SILENT_MODES: tuple[str, ...] = (
    ConversationMode.HUMAN_CONTROL.value,
    ConversationMode.CLOSED.value,
)

_WHITESPACE_RE = re.compile(r"\s+")
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")

# Explicit human-assistance requests. Bare mentions of a human, agent, or
# representative are not requests and must remain eligible for question/RAG.
_ASSISTANCE_TERMS: tuple[str, ...] = (
    "i want to talk to a human",
    "i want to talk to someone",
    "i want to speak to a human",
    "i want to speak to someone",
    "let me speak to a representative",
    "can i speak to someone",
    "i need a support agent",
    "i need a human",
    "i need an agent",
    "connect me to an agent",
    "connect me with an agent",
    "connect me to a human",
    "give me a human",
    "talk to a human",
    "speak to a human",
    "talk to someone",
    "speak to someone",
    "talk to a person",
    "speak to a person",
    "talk to an agent",
    "speak to an agent",
    "talk to a representative",
    "speak to a representative",
    "أريد التحدث مع موظف",
    "أريد إنسان",
    "أريد انسان",
    "أحتاج ممثل خدمة العملاء",
    "أريد موظف",
    "اريد موظف",
    "أبغى موظف",
    "ابغى موظف",
    "أبي موظف",
    "ابي موظف",
    "أكلم موظف",
    "اكلم موظف",
    "أتكلم مع موظف",
    "اتكلم مع موظف",
    "أتحدث مع موظف",
    "اتحدث مع موظف",
    "التحدث مع موظف",
)

# Explicit action / task imperatives.  These are the requests P1 cannot
# execute (planner/tools arrive in P2/P3), so they take the safe task fallback.
_TASK_TERMS: tuple[str, ...] = (
    "cancel",
    "refund my",
    "refund order",
    "issue a refund",
    "change my",
    "update my",
    "modify",
    "book",
    "send",
    "create",
    "delete",
    "look up",
    "lookup",
    "check my order",
    "track my order",
    "ألغ طلبي",
    "ألغي طلبي",
    "ألغ الطلب",
    "ألغي الطلب",
    "إلغاء طلبي",
    "إلغاء الطلب",
    "الغاء الطلب",
    "تغيير عنواني",
    "تغيير العنوان",
    "تعديل عنواني",
    "تعديل العنوان",
    "تعديل الطلب",
    "غيّر عنوان",
    "عدّل عنوان",
    "غيّر عنواني",
    "غير عنواني",
    "غيّر العنوان",
    "غير العنوان",
    "عدّل عنواني",
    "عدل عنواني",
    "عدّل طلبي",
    "عدل طلبي",
    "غيّر طلبي",
    "غير طلبي",
    "احجز",
    "أرسل",
    "ارسل",
    "أنشئ",
    "انشئ",
    "تحقق من",
    "تتبع طلبي",
)

_GREETING_TERMS: tuple[str, ...] = (
    "hi",
    "hello",
    "hey",
    "good morning",
    "good afternoon",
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
)

# Sentence-opening interrogatives/modals.  A policy question such as
# "Can I still cancel it free of charge?" starts with one of these, which is
# how it is distinguished from an imperative "Cancel my order".
_LEADING_QUESTION_TERMS: tuple[str, ...] = (
    "what",
    "when",
    "where",
    "who",
    "why",
    "how",
    "which",
    "whose",
    "can i",
    "could i",
    "may i",
    "do i",
    "did i",
    "does",
    "is",
    "are",
    "am i",
    "will",
    "would",
    "should",
    "tell me",
    "هل",
    "كيف",
    "متى",
    "أين",
    "اين",
    "كم",
    "ما",
    "ماذا",
    "لماذا",
    "أخبرني",
    "اخبرني",
)


# Customer-specific live status lookups.  Asking where "my order #1042" is or
# for the status of a specific order, invoice, case or ticket is an action
# request (Design §8.2), so it must reach the planner even when phrased as a
# question.  The patterns require a concrete entity noun, so policy/capability
# and how-to questions ("Where do you ship?", "How can I track my order?",
# "What is the refund order policy?") stay on the question route.
_ARABIC_LOOKUP_NOUN = (
    r"[وفبكل]{0,3}(?:ال)?"
    r"(?:طلب(?:ي|ك|ه|ها)?"
    r"|فاتور(?:ة|تي|تك|ته|تها)"
    r"|قضي(?:ة|تي|تك|ته|تها)"
    r"|تذكر(?:ة|تي|تك|ته|تها))"
)

_EN_ENTITY_META_EXCLUSION = (
    r"(?!\s+(?:number|id|confirmation|policy|lifecycle|meaning|processing|cancellation|shipped)\b)"
)

_ARABIC_GREETING_LEAD = (
    r"(?:(?:مرحبا|مرحباً|أهلا|اهلا|أهلاً|السلام\s+عليكم|صباح\s+الخير|مساء\s+الخير)"
    r"[\s،,!]+)*"
)

_STATUS_LOOKUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?<!\w)where(?:['’]s|\s+is)\s+(?:(?:my|the)\s+)?"
        rf"(?:order|invoice|case|ticket)(?!\w){_EN_ENTITY_META_EXCLUSION}",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\w)what(?:['’]s|\s+is)\s+(?:the\s+)?status\s+of\s+"
        rf"(?:(?:my|the)\s+)?(?:order|invoice|case|ticket)(?!\w){_EN_ENTITY_META_EXCLUSION}",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\w)what(?:['’]s|\s+is)\s+(?:(?:my|the)\s+)?"
        r"(?:order|invoice|case|ticket)\s+status(?!\w)(?!\s+(?:policy|lifecycle|meaning)\b)",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?<!\w)(?:أين|اين|وين)\s+{_ARABIC_LOOKUP_NOUN}(?!\w)",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^\s*{_ARABIC_GREETING_LEAD}(?:(?:من\s+فضلك|لو\s+سمحت)\s+)?"
        rf"(?:ما\s+(?:هي\s+)?)?حالة\s+{_ARABIC_LOOKUP_NOUN}(?!\w)",
        re.IGNORECASE,
    ),
)


def _is_arabic_term(term: str) -> bool:
    return _ARABIC_RE.search(term) is not None


@lru_cache(maxsize=None)
def _english_pattern(term: str) -> re.Pattern[str]:
    """Word-bounded pattern so ``hi`` never matches ``this``."""
    return re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)


@lru_cache(maxsize=None)
def _arabic_pattern(term: str) -> re.Pattern[str]:
    """Match whole Arabic terms, allowing attached proclitics at token starts."""
    tokens: list[str] = []
    for token in term.split():
        # Treat an authored article as optional so it also matches the bare
        # noun and contracted forms such as للطلب. Prefixes cover common
        # conjunctions and prepositions (including combinations like وبالـ).
        stem = token[2:] if token.startswith("ال") else token
        tokens.append(rf"[وفبكل]{{0,3}}(?:ال)?{re.escape(stem)}")
    phrase = r"\s+".join(tokens)
    return re.compile(rf"(?<!\w){phrase}(?!\w)", re.IGNORECASE)


def _term_pattern(term: str) -> re.Pattern[str]:
    return _arabic_pattern(term) if _is_arabic_term(term) else _english_pattern(term)


def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
    for term in terms:
        if _term_pattern(term).search(text) is not None:
            return True
    return False


def _starts_with_any(text: str, terms: tuple[str, ...]) -> bool:
    for term in terms:
        if _term_pattern(term).match(text) is not None:
            return True
    return False


def _term_alternation(terms: tuple[str, ...]) -> str:
    """Regex alternation of whole terms, longest first."""
    return "|".join(
        _term_pattern(term).pattern
        for term in sorted(terms, key=len, reverse=True)
    )


# A second-person request ("can you …", "ممكن …") followed directly by a task
# term is an action request.  Capability/policy questions ("can I …",
# "هل يمكنني …") deliberately do not match, so they keep routing to question.
_TASK_ALTERNATION = _term_alternation(_TASK_TERMS)
_POLITE_REQUEST_RE = re.compile(
    rf"(?:(?:can|could|would|will)\s+you\s+(?:please\s+|kindly\s+)?"
    rf"(?:help\s+me\s+)?(?:{_TASK_ALTERNATION})"
    rf"|(?<!\w)please\s+(?:{_TASK_ALTERNATION})"
    rf"|(?:هل\s+)?(?:يمكنك|تستطيع|بإمكانك|تقدر|ممكن)\s+"
    rf"(?:من\s+فضلك\s+)?(?:{_TASK_ALTERNATION})"
    rf"|(?:لو\s+سمحت|من\s+فضلك)\s+(?:{_TASK_ALTERNATION}))",
    re.IGNORECASE,
)


def _is_polite_request(text: str) -> bool:
    return _POLITE_REQUEST_RE.search(text) is not None


def _is_status_lookup(text: str) -> bool:
    return any(pattern.search(text) is not None for pattern in _STATUS_LOOKUP_PATTERNS)


def _normalize(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _latest_human_text(state: AgentState) -> str:
    return _normalize(latest_human_text(state))


def _looks_like_question(text: str) -> bool:
    """True when the text asks rather than commands.

    A question mark normally means question, but a bare imperative with a
    question mark ("Cancel my order?") still commands.  Without a question
    mark, a sentence-opening interrogative/modal marks a question.
    """
    if "?" in text or "؟" in text:
        return not _starts_with_any(text, _TASK_TERMS)
    return _starts_with_any(text, _LEADING_QUESTION_TERMS)


def _resolve_router_version(
    prompt_store: PromptStore | None, sub_agent_id: str | None
) -> str | None:
    if prompt_store is None:
        return None
    try:
        resolved = prompt_store.resolve("router", sub_agent_id)
    except PromptNotFound:
        logger.debug("router prompt missing: router")
        return None
    return resolved.version if resolved.template.strip() else None


def _classify_route(state: AgentState) -> dict[str, Any]:
    """Classify the latest human turn into a graph route."""
    if state.conversation_mode in _SILENT_MODES:
        return {"route": "human_control"}

    text = _latest_human_text(state)
    if not text:
        return {"route": "greeting"}

    lowered = text.lower()

    is_question = _looks_like_question(lowered)

    if _contains_any(lowered, _ASSISTANCE_TERMS):
        return {
            "route": "greeting",
            "handoff": HandoffReason.ASSISTANCE_REQUESTED,
        }

    is_status_lookup = _is_status_lookup(lowered)
    has_task_intent = _contains_any(lowered, _TASK_TERMS)
    if is_status_lookup or (
        has_task_intent and (not is_question or _is_polite_request(lowered))
    ):
        return {"route": "task"}

    if not is_question and _contains_any(lowered, _GREETING_TERMS):
        return {"route": "greeting"}

    return {"route": "question"}


def router(state: AgentState) -> dict[str, Any]:
    """Classify the latest human turn into a graph route."""
    return _classify_route(state)


def make_router_node(
    conversation_manager: ConversationManagerPort | None = None,
    *,
    prompt_store: PromptStore | None = None,
) -> Callable[[AgentState], dict[str, Any] | Awaitable[dict[str, Any]]]:
    """Return the sync router or an async router that refreshes live mode.

    Routing remains rule-based until Task 4.7; when ``prompt_store`` is supplied,
    the recorded ``router`` hash tracks template resolution by ``sub_agent_id``
    rather than active LLM usage.
    """
    if conversation_manager is None:
        if prompt_store is None:
            return router

        def sync_router_node(state: AgentState) -> dict[str, Any]:
            update = _classify_route(state)
            if update["route"] == "human_control":
                return update
            version = _resolve_router_version(prompt_store, state.sub_agent_id)
            if version is not None:
                update["prompt_versions"] = {**state.prompt_versions, "router": version}
            return update

        return sync_router_node

    async def router_node(state: AgentState) -> dict[str, Any]:
        thread = None
        if state.conversation_id.strip():
            thread = await conversation_manager.get_thread(
                WorkspaceContext(workspace_id=state.workspace_id),
                state.conversation_id,
            )
        effective_mode = (
            thread.mode.value if thread is not None else state.conversation_mode
        )
        if effective_mode in _SILENT_MODES:
            if thread is not None:
                return {
                    "route": "human_control",
                    "conversation_mode": effective_mode,
                    "sub_agent_id": thread.active_sub_agent_id,
                }
            return {"route": "human_control"}

        result = _classify_route(
            state.model_copy(update={"conversation_mode": effective_mode})
        )
        effective_sub_agent = (
            thread.active_sub_agent_id if thread is not None else state.sub_agent_id
        )
        if thread is not None:
            result["conversation_mode"] = effective_mode
            result["sub_agent_id"] = effective_sub_agent
        version = _resolve_router_version(prompt_store, effective_sub_agent)
        if version is not None:
            result["prompt_versions"] = {**state.prompt_versions, "router": version}
        return result

    return router_node
