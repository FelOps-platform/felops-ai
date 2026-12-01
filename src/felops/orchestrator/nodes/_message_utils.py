"""Shared helpers for reading text from LangChain message content."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage

from felops.domain.state import AgentState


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
