"""Request and response schemas for POST /messages (§3.1 of contract)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints, field_validator

from felops.domain.state import StrictAgentConfig
from felops.domain.workspace import IngressId

Channel = Literal["whatsapp", "widget", "hosted", "api"]
NonBlankStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
MessageContent = Annotated[str, StringConstraints(strip_whitespace=False, max_length=32_000)]


class Sender(BaseModel):
    """Message sender identity."""

    id: IngressId
    name: str = ""


class SubmitMessageRequest(BaseModel):
    """Body of POST /workspaces/{workspace_id}/conversations/{id}/messages.

    Mirrors §3.1 of ai-service-contract.md.
    """

    agent_id: IngressId
    channel: Channel
    sender: Sender
    content: MessageContent
    locale: NonBlankStr = "en"
    agent_config: StrictAgentConfig

    @field_validator("content")
    @classmethod
    def _content_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank")
        return value


class SubmitMessageResponse(BaseModel):
    """202 response body."""

    job_id: str
