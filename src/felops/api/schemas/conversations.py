"""Request and response schemas for conversation mode changes (Contract §8)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, StringConstraints

from felops.domain.conversation import ConversationMode
from felops.domain.workspace import coerce_domain_id

ManualConversationMode = Literal["active", "human_control", "closed"]


def _coerce_optional_actor(value: object) -> str | None:
    if value is None:
        return None
    cleaned = coerce_domain_id(value)
    if any(ord(character) < 0x20 or ord(character) == 0x7F for character in cleaned):
        raise ValueError("actor must not contain control characters")
    return cleaned


OptionalActorId = Annotated[
    Annotated[str, StringConstraints(max_length=255)] | None,
    BeforeValidator(_coerce_optional_actor),
]


class SetConversationModeRequest(BaseModel):
    """Body of the manual conversation mode endpoint."""

    model_config = ConfigDict(extra="forbid")

    mode: ManualConversationMode
    actor: OptionalActorId = None


class SetConversationModeResponse(BaseModel):
    """Response body for a manual conversation mode change."""

    conversation_id: str
    mode: ConversationMode
    mode_updated_by: str | None = None
    mode_updated_at: datetime | None = None
