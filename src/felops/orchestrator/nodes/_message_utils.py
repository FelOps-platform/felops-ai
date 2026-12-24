"""Shared helpers for reading text from LangChain message content."""

from __future__ import annotations

import re
from typing import Any, Literal

from langchain_core.messages import HumanMessage

from felops.domain.guardrails import (
    is_arabic_locale,
)
from felops.domain.guardrails import (
    resolve_expected_language as _domain_resolve_expected_language,
)
from felops.domain.state import AgentState

_ARABIC_SCRIPT_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
# Match bare alphanumeric reference IDs (e.g., TRK8812, INV-2210, CASE-5512) so a
# script-neutral ID follow-up does not flip an Arabic thread into English replies.
_REFERENCE_ID_RE = re.compile(r"(?<!\w)#?[A-Za-z]{1,6}[-_#]?\d[\w-]*\b")


def content_to_text(content: Any, *, separator: str = " ") -> str:
    """Flatten textual LangChain content blocks into one string.

    Unknown non-list content is converted with ``str``. Unsupported blocks in
    a list are ignored because multimodal payloads are not customer text.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            else:
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return separator.join(parts)
    if content is None:
        return ""
    return str(content)


def latest_human_text(state: AgentState, *, separator: str = " ") -> str:
    """Return the latest human message as text, or ``""`` when absent."""
    for message in reversed(state.messages):
        if isinstance(message, HumanMessage):
            return content_to_text(message.content, separator=separator)
    return ""


def is_arabic_conversation(state: AgentState) -> bool:
    """Detect Arabic from the latest human turn, falling back to earlier turns.

    A short script-neutral reply such as an order number (``#1042``) carries no
    language signal, so earlier human turns decide before defaulting to English.
    """
    for message in reversed(state.messages):
        if not isinstance(message, HumanMessage):
            continue
        text = content_to_text(message.content, separator="\n")
        if _ARABIC_SCRIPT_RE.search(text):
            return True
        stripped_ids = _REFERENCE_ID_RE.sub("", text)
        if _LATIN_LETTER_RE.search(stripped_ids):
            return False
    return is_arabic_locale(state.locale)


def resolve_expected_language(state: AgentState) -> Literal["en", "ar"]:
    """Resolve expected reply language from explicit agent constraints or thread language.

    Bilingual directives always defer to the conversation/locale fallback so
    neither English nor Arabic turns are misclassified.
    """
    fallback: Literal["en", "ar"] = "ar" if is_arabic_conversation(state) else "en"
    return _domain_resolve_expected_language(
        state.agent_config, fallback_language=fallback
    )
