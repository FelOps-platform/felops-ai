"""Conversation thread domain model and mode transition rules.

A :class:`Thread` is the durable, workspace-scoped view of a conversation:
its mode (AI active, assistance requested, human control, closed), the V1
pinned sub-agent, and lightweight message counters.  :class:`ThreadMessage`
is the ordered, append-only history used to preserve context across turns,
including turns where the AI stays silent.

V1 constants are reused from :mod:`felops.domain.agent` so the conversation
thread and the graph state cannot drift apart.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from felops.domain.agent import DEFAULT_AUDIENCE, DEFAULT_SUB_AGENT_ID
from felops.domain.workspace import make_thread_id


class ConversationMode(StrEnum):
    """Lifecycle mode of a conversation thread."""

    ACTIVE = "active"
    ASSISTANCE_REQUESTED = "assistance_requested"
    HUMAN_CONTROL = "human_control"
    CLOSED = "closed"


# Modes accepted by the Contract §8 manual mode endpoint (not the silent-mode set).
MANUAL_CONVERSATION_MODES: frozenset[ConversationMode] = frozenset(
    {
        ConversationMode.ACTIVE,
        ConversationMode.HUMAN_CONTROL,
        ConversationMode.CLOSED,
    }
)

# Modes where the AI must stay completely silent.
SILENT_CONVERSATION_MODES: frozenset[ConversationMode] = frozenset(
    {
        ConversationMode.HUMAN_CONTROL,
        ConversationMode.CLOSED,
    }
)

# Current mode -> target modes it may transition to.
ALLOWED_MODE_TRANSITIONS: dict[ConversationMode, frozenset[ConversationMode]] = {
    ConversationMode.ACTIVE: frozenset(
        {
            ConversationMode.ACTIVE,
            ConversationMode.ASSISTANCE_REQUESTED,
            ConversationMode.HUMAN_CONTROL,
            ConversationMode.CLOSED,
        }
    ),
    ConversationMode.ASSISTANCE_REQUESTED: frozenset(
        {
            ConversationMode.ASSISTANCE_REQUESTED,
            ConversationMode.ACTIVE,
            ConversationMode.HUMAN_CONTROL,
            ConversationMode.CLOSED,
        }
    ),
    ConversationMode.HUMAN_CONTROL: frozenset(
        {
            ConversationMode.HUMAN_CONTROL,
            ConversationMode.ACTIVE,
            ConversationMode.CLOSED,
        }
    ),
    ConversationMode.CLOSED: frozenset(
        {
            ConversationMode.CLOSED,
            ConversationMode.ACTIVE,
            ConversationMode.HUMAN_CONTROL,
        }
    ),
}


class InvalidModeTransitionError(ValueError):
    """Raised when a mode transition is not permitted by the state machine."""

    def __init__(self, current: ConversationMode, target: ConversationMode) -> None:
        super().__init__(
            f"conversation mode transition not allowed: {current} -> {target}"
        )
        self.current: ConversationMode = current
        self.target: ConversationMode = target


class InvalidSubAgentError(ValueError):
    """Raised when a thread is pinned to a sub-agent unsupported in V1."""

    def __init__(self, active_sub_agent_id: str) -> None:
        super().__init__(
            "active_sub_agent_id must be "
            f"{DEFAULT_SUB_AGENT_ID!r} in V1, got {active_sub_agent_id!r}"
        )
        self.active_sub_agent_id: str = active_sub_agent_id


def validate_mode_transition(current: ConversationMode, target: ConversationMode) -> bool:
    """Return ``True`` when ``current`` may transition to ``target``."""
    return target in ALLOWED_MODE_TRANSITIONS[current]


def _clean_required(value: str, field: str, *, forbid_colon: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a non-blank string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field} must not be blank")
    if forbid_colon and ":" in cleaned:
        raise ValueError(f"{field} must not contain ':'")
    return cleaned


def _clean_optional(value: str | None, field: str) -> str | None:
    if value is None:
        return None
    return _clean_required(value, field)


class MessageRole(StrEnum):
    """Who authored a thread message."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ThreadMessage(BaseModel, frozen=True):
    """A single ordered message in a conversation thread.

    ``seq`` is 1-based and monotonic per ``(workspace_id, conversation_id)``.
    ``content`` is preserved exactly as supplied so customer wording,
    whitespace and formatting survive the silent-mode round trip.
    """

    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    workspace_id: str
    conversation_id: str
    seq: int = Field(ge=1)
    role: MessageRole
    content: str
    sender_id: str | None = None
    sender_name: str | None = None
    job_id: str | None = None
    channel: str = ""
    locale: str = "en"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("workspace_id")
    @classmethod
    def _validate_workspace_id(cls, value: str) -> str:
        return _clean_required(value, "workspace_id", forbid_colon=True)

    @field_validator("conversation_id")
    @classmethod
    def _validate_conversation_id(cls, value: str) -> str:
        return _clean_required(value, "conversation_id")

    @field_validator("message_id")
    @classmethod
    def _validate_message_id(cls, value: str) -> str:
        return _clean_required(value, "message_id")

    @field_validator("job_id")
    @classmethod
    def _validate_job_id(cls, value: str | None) -> str | None:
        return _clean_optional(value, "job_id")


class Thread(BaseModel):
    """Durable, workspace-scoped conversation thread metadata."""

    workspace_id: str
    conversation_id: str
    agent_id: str | None = None
    active_sub_agent_id: str = DEFAULT_SUB_AGENT_ID
    audience: Literal["external", "internal"] = Field(default=DEFAULT_AUDIENCE)
    mode: ConversationMode = ConversationMode.ACTIVE
    mode_updated_by: str | None = None
    mode_updated_at: datetime | None = None
    last_job_id: str | None = None
    message_count: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("workspace_id")
    @classmethod
    def _validate_workspace_id(cls, value: str) -> str:
        return _clean_required(value, "workspace_id", forbid_colon=True)

    @field_validator("conversation_id")
    @classmethod
    def _validate_conversation_id(cls, value: str) -> str:
        return _clean_required(value, "conversation_id")

    @field_validator("agent_id")
    @classmethod
    def _validate_agent_id(cls, value: str | None) -> str | None:
        return _clean_optional(value, "agent_id")

    @field_validator("mode_updated_by")
    @classmethod
    def _validate_mode_updated_by(cls, value: str | None) -> str | None:
        return _clean_optional(value, "mode_updated_by")

    @field_validator("last_job_id")
    @classmethod
    def _validate_last_job_id(cls, value: str | None) -> str | None:
        return _clean_optional(value, "last_job_id")

    @field_validator("active_sub_agent_id")
    @classmethod
    def _validate_active_sub_agent_id(cls, value: str) -> str:
        cleaned = value.strip() if isinstance(value, str) else ""
        if cleaned != DEFAULT_SUB_AGENT_ID:
            raise InvalidSubAgentError(value if isinstance(value, str) else str(value))
        return cleaned

    @property
    def thread_id(self) -> str:
        return make_thread_id(self.workspace_id, self.conversation_id)
