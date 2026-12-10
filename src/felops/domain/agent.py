"""Agent identity and handoff types.

AgentRef is resolved at ingress by the submit-message use case and pinned in
graph state, checkpoint, events and usage records for the lifetime of the run.

V1 constants:
  sub_agent_id = "customer_support"  (the only sub-agent in V1)
  audience     = "external"          (all channels are external in V1)
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

_NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

# V1 constants

DEFAULT_SUB_AGENT_ID: str = "customer_support"
DEFAULT_AUDIENCE: Literal["external"] = "external"


# Domain types


class AgentRef(BaseModel, frozen=True):
    """Resolved agent + sub-agent identity.

    Frozen and hashable so it can be used as a dict key (e.g. in the
    Tool Registry effective-set cache keyed by AgentRef).

    V1: sub_agent_id is always 'customer_support', audience 'external'.
    The type is future-proof for multi-sub-agent without a schema change.
    """

    agent_id: _NonEmptyStr
    sub_agent_id: _NonEmptyStr = DEFAULT_SUB_AGENT_ID
    audience: Literal["external", "internal"] = Field(default=DEFAULT_AUDIENCE)


class SubAgentSpec(BaseModel):
    """A sub-agent manifest (§4.2).

    V1 ships one manifest, ``customer_support``.  ``predefined_tool_ids`` is
    the platform-owned set ``P_s`` that the Tool Registry intersects with the
    user's agent-level selection ``S``; it is versioned with the code and never
    leaves the AI repo (§4.1 inv. 3).

    Manifests are repo-owned, so unknown keys and a missing tool list are
    rejected instead of silently producing an empty predefined set.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    sub_agent_id: _NonEmptyStr
    audience: Literal["external", "internal"] = Field(default=DEFAULT_AUDIENCE)
    predefined_tool_ids: tuple[_NonEmptyStr, ...]

    @model_validator(mode="after")
    def _check_predefined_tool_ids(self) -> SubAgentSpec:
        seen: set[str] = set()
        for tool_id in self.predefined_tool_ids:
            if tool_id in seen:
                raise ValueError(f"duplicate predefined tool_id: {tool_id}")
            seen.add(tool_id)
        return self


class HandoffReason(StrEnum):
    """Reasons the agent hands off to a human.

    LOW_CONFIDENCE          confidence < τ or retrieval miss on a policy-sensitive topic.
    TOOL_FAILED             tool execution failure or exhausted retries on Backend.
    CONNECTOR_NOT_CONNECTED connector is not connected or authorization is invalid.
    ASSISTANCE_REQUESTED    explicit agent request for human assistance.
    """

    LOW_CONFIDENCE = "low_confidence"
    TOOL_FAILED = "tool_failed"
    CONNECTOR_NOT_CONNECTED = "connector_not_connected"
    ASSISTANCE_REQUESTED = "assistance_requested"


class AgentInstructions(BaseModel):
    """Agent instruction slots populated from wizard step 1."""

    role: str = ""
    language_constraints: str = ""
    response_format: str = ""


class AgentToolConfig(BaseModel):
    """Tool selection S with per-tool user approval toggle."""

    tool_id: _NonEmptyStr
    requires_approval: bool = False


class AgentConfig(BaseModel):
    """Run-scoped agent configuration delivered per-request by the Backend."""

    name: str = ""
    description: str | None = None
    instructions: AgentInstructions = Field(default_factory=AgentInstructions)
    tools: list[AgentToolConfig] = Field(default_factory=list)
    sub_agents: list[str] = Field(default_factory=lambda: ["customer_support"])


class StrictAgentInstructions(BaseModel):
    """Request-facing instructions schema enforcing the contract fields."""

    role: str = Field(min_length=1)
    language_constraints: str
    response_format: str

    @field_validator("role")
    @classmethod
    def _reject_blank_role(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("instructions.role must not be blank")
        return value


class StrictAgentToolConfig(BaseModel):
    """Request-facing tool entry requiring its approval setting."""

    tool_id: str = Field(min_length=1)
    requires_approval: bool

    @field_validator("tool_id")
    @classmethod
    def _reject_blank_tool_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("tool_id must not be blank")
        return stripped


class StrictAgentConfig(BaseModel):
    """Ingress schema; P1/P2 endpoints validate before setting run state."""

    model_config = {"extra": "ignore"}

    name: str = Field(min_length=1)
    description: str | None = None
    instructions: StrictAgentInstructions
    tools: list[StrictAgentToolConfig]
    sub_agents: list[str] = Field(default_factory=lambda: [DEFAULT_SUB_AGENT_ID])

    @field_validator("name")
    @classmethod
    def _reject_blank_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("agent_config.name must not be blank")
        return value

    @field_validator("tools")
    @classmethod
    def _reject_duplicate_tools(
        cls, value: list[StrictAgentToolConfig]
    ) -> list[StrictAgentToolConfig]:
        seen: set[str] = set()
        for entry in value:
            if entry.tool_id in seen:
                raise ValueError(f"duplicate tool_id in agent_config.tools: {entry.tool_id}")
            seen.add(entry.tool_id)
        return value

    @field_validator("sub_agents")
    @classmethod
    def _only_default_sub_agent(cls, value: list[str]) -> list[str]:
        if value != [DEFAULT_SUB_AGENT_ID]:
            raise ValueError("sub_agent_unsupported")
        return value

    def to_agent_config(self) -> AgentConfig:
        return AgentConfig.model_validate(self.model_dump())
