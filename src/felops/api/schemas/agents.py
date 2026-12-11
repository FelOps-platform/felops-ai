"""Request and response schemas for agent configuration endpoints (§7.1, §8)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from felops.domain.state import StrictAgentConfig


class ConfigValidateRequest(BaseModel):
    """Body of POST /workspaces/{workspace_id}/agents/{agent_id}/config:validate."""

    agent_config: StrictAgentConfig


class ConfigValidateResponse(BaseModel):
    """Minimal validation report returning derived effective_tools per sub-agent."""

    valid: bool
    errors: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[dict[str, Any]] = Field(default_factory=list)
    effective_tools: dict[str, list[str]] = Field(default_factory=dict)
