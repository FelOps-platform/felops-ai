"""Intent router DTOs and the audited deterministic EN+AR fallback rules."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator

from felops.domain.agent import DEFAULT_AUDIENCE, DEFAULT_SUB_AGENT_ID

RouterIntent = Literal["question", "task", "greeting", "assistance_requested"]
RouterSource = Literal["llm", "fallback"]
RouterFallbackReason = Literal[
    "router_timeout",
    "router_error",
    "router_invalid_output",
    "router_disabled",
    "empty_input",
]

_NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class RouterMessage(BaseModel, frozen=True):
    """One bounded conversation turn passed to the intent router."""

    role: Literal["user", "assistant"]
    content: str


class RouterRequest(BaseModel, frozen=True):
    """Input DTO for ``IntentRouterPort.classify`` (Task 4.7, ADR-0013)."""

    workspace_id: _NonEmptyStr
    agent_id: _NonEmptyStr
    sub_agent_id: _NonEmptyStr = DEFAULT_SUB_AGENT_ID
    audience: Literal["external", "internal"] = DEFAULT_AUDIENCE
    conversation_id: str = ""
    locale: str = "en"
    user_message: str
    history: tuple[RouterMessage, ...] = ()


class RouterResult(BaseModel, frozen=True):
    """Canonical intent and safe metadata returned by an intent router."""

    intent: RouterIntent
    source: RouterSource = "llm"
    fallback_reason: RouterFallbackReason | None = None
    prompt_version: str | None = None
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    model: str | None = None

    @model_validator(mode="after")
    def _validate_source_and_fallback_reason(self) -> RouterResult:
        if self.source == "llm" and self.fallback_reason is not None:
            raise ValueError("llm router results cannot have a fallback_reason")
        if self.source == "fallback" and self.fallback_reason is None:
            raise ValueError("fallback router results require a fallback_reason")
        return self


_WHITESPACE_RE = re.compile(r"\s+")
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def _replace_control_char(match: re.Match[str]) -> str:
    ch = match.group(0)
    if ch == "\r":
        return r"\r"
    if ch == "\n":
        return r"\n"
    if ch == "\t":
        return r"\t"
    code = ord(ch)
    if code <= 0xFF:
        return f"\\x{code:02x}"
    return f"\\u{code:04x}"


def sanitize_log_value(value: str | None) -> str:
    """Escape control and line-separator characters before logging metadata values."""
    if value is None:
        return ""
    return _CONTROL_CHARS_RE.sub(_replace_control_char, value)

# Explicit human-assistance requests. Bare mentions of a human, agent, or
# representative are not requests and must remain eligible for question/RAG.
ASSISTANCE_TERMS: tuple[str, ...] = (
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

# Explicit action / task imperatives. These are the requests P1 cannot
# execute (planner/tools arrive in P2/P3), so they take the safe task fallback.
TASK_TERMS: tuple[str, ...] = (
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

GREETING_TERMS: tuple[str, ...] = (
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

# Sentence-opening interrogatives/modals. A policy question such as
# "Can I still cancel it free of charge?" starts with one of these, which is
# how it is distinguished from an imperative "Cancel my order".
LEADING_QUESTION_TERMS: tuple[str, ...] = (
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

# Customer-specific live status lookups. Asking where "my order #1042" is or
# for the status of a specific order, invoice, case or ticket is an action
# request (Design §8.2), so it must reach the planner even when phrased as a
# question. The patterns require a concrete entity noun, so policy/capability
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

STATUS_LOOKUP_PATTERNS: tuple[re.Pattern[str], ...] = (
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


def contains_any_term(text: str, terms: tuple[str, ...]) -> bool:
    """Return whether ``text`` contains one of the whole English or Arabic terms."""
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
# term is an action request. Capability/policy questions ("can I …",
# "هل يمكنني …") deliberately do not match, so they keep routing to question.
_TASK_ALTERNATION = _term_alternation(TASK_TERMS)
POLITE_REQUEST_RE = re.compile(
    rf"(?:(?:can|could|would|will)\s+you\s+(?:please\s+|kindly\s+)?"
    rf"(?:help\s+me\s+)?(?:{_TASK_ALTERNATION})"
    rf"|(?<!\w)please\s+(?:{_TASK_ALTERNATION})"
    rf"|(?:هل\s+)?(?:يمكنك|تستطيع|بإمكانك|تقدر|ممكن)\s+"
    rf"(?:من\s+فضلك\s+)?(?:{_TASK_ALTERNATION})"
    rf"|(?:لو\s+سمحت|من\s+فضلك)\s+(?:{_TASK_ALTERNATION}))",
    re.IGNORECASE,
)


def _is_polite_request(text: str) -> bool:
    return POLITE_REQUEST_RE.search(text) is not None


def _is_status_lookup(text: str) -> bool:
    return any(pattern.search(text) is not None for pattern in STATUS_LOOKUP_PATTERNS)


def normalize_router_text(text: str) -> str:
    """Collapse whitespace and trim the message, matching the P1 router."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def _looks_like_question(text: str) -> bool:
    """True when the text asks rather than commands.

    A question mark normally means question, but a bare imperative with a
    question mark ("Cancel my order?") still commands. Without a question
    mark, a sentence-opening interrogative/modal marks a question.
    """
    if "?" in text or "؟" in text:
        return not _starts_with_any(text, TASK_TERMS)
    return _starts_with_any(text, LEADING_QUESTION_TERMS)


def classify_intent_deterministic(text: str) -> RouterIntent:
    """Classify a message with the audited deterministic EN+AR fallback rules."""
    normalized = normalize_router_text(text)
    if not normalized:
        return "greeting"
    lowered = normalized.lower()
    is_question = _looks_like_question(lowered)
    if contains_any_term(lowered, ASSISTANCE_TERMS):
        return "assistance_requested"
    is_status_lookup = _is_status_lookup(lowered)
    has_task_intent = contains_any_term(lowered, TASK_TERMS)
    if is_status_lookup or (
        has_task_intent and (not is_question or _is_polite_request(lowered))
    ):
        return "task"
    if not is_question and contains_any_term(lowered, GREETING_TERMS):
        return "greeting"
    return "question"


__all__ = [
    "ASSISTANCE_TERMS",
    "GREETING_TERMS",
    "LEADING_QUESTION_TERMS",
    "POLITE_REQUEST_RE",
    "RouterFallbackReason",
    "RouterIntent",
    "RouterMessage",
    "RouterRequest",
    "RouterResult",
    "RouterSource",
    "STATUS_LOOKUP_PATTERNS",
    "TASK_TERMS",
    "classify_intent_deterministic",
    "contains_any_term",
    "normalize_router_text",
    "sanitize_log_value",
]
