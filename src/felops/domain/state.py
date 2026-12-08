"""LangGraph state schema and supporting value objects.

AgentState is the single object that flows through every graph node.
It is a Pydantic v2 BaseModel.

Message handling uses LangGraph's canonical add_messages reducer together with
langchain_core.messages.BaseMessage, so task 0.9 (walking skeleton graph) can
wire nodes without any state-layer changes.
"""

from __future__ import annotations

import operator
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Any, Literal

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, field_validator

from felops.domain._freeze import FrozenDict, freeze_value
from felops.domain.agent import (
    DEFAULT_AUDIENCE,
    DEFAULT_SUB_AGENT_ID,
    HandoffReason,
)
from felops.domain.retrieval_types import RetrievedChunk

# Supporting value objects


class PlanStep(BaseModel, frozen=True):
    """A single step in a plan.

    status transitions: pending → running → done | failed
    """

    step_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    description: str
    tool_id: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    status: Literal["pending", "running", "done", "failed"] = "pending"


class Plan(BaseModel):
    """Bounded plan over the active sub-agent's effective tools.

    cursor tracks which step is currently executing.
    """

    steps: list[PlanStep] = Field(default_factory=list)
    cursor: int = 0


class AgentInstructions(BaseModel):
    """Agent instruction slots populated from wizard step 1."""

    role: str = ""
    language_constraints: str = ""
    response_format: str = ""


class AgentToolConfig(BaseModel):
    """Tool selection S with per-tool user approval toggle."""

    tool_id: str = Field(min_length=1)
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
        if not value.strip():
            raise ValueError("tool_id must not be blank")
        return value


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


class ToolCall(BaseModel):
    """A proposed or executed tool call.

    Under the V2 contract, ``idem_key`` is required for every tool call (reads and writes).
    tool_id is the primary identifier matching the catalog and backend contract.
    """

    call_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tool_id: str = Field(min_length=1)
    connector_id: str | None = None
    tool_name: str = ""
    arguments: dict[str, Any] = Field(default_factory=dict)
    params_hash: str | None = None
    idem_key: str = Field(min_length=1)
    outcome: dict[str, Any] | None = None

    @field_validator("idem_key")
    @classmethod
    def _reject_blank_idem_key(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("idem_key must not be blank")
        return value


class ApprovalStatus(StrEnum):
    """Approval lifecycle states."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


class Approval(BaseModel):
    """A pending or resolved approval.

    Holds the immutable params snapshot alongside params_hash so the approver
    card in the UI and the approval.required event can render
    actual call parameters.
    effect_summary is rendered from a deterministic template (never free LLM
    text) so the approver sees a stable, auditable description.
    """

    approval_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    call_id: str = Field(min_length=1)
    tool_id: str = Field(min_length=1)
    action: str = ""
    integration: str = ""
    params: Mapping[str, Any] = Field(default_factory=FrozenDict, frozen=True)
    params_hash: str = Field(min_length=1)
    effect_summary: str = ""
    status: ApprovalStatus = ApprovalStatus.PENDING
    expires_at: datetime | None = None
    approver_id: str | None = None

    @field_validator("params", mode="after")
    @classmethod
    def _freeze_params(cls, value: Mapping[str, Any]) -> Mapping[str, Any]:
        return freeze_value(value)


class TraceEvent(BaseModel, frozen=True):
    """A single event appended to the execution trace ."""

    event_type: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    data: dict[str, Any] = Field(default_factory=dict)


# LangGraph state


class AgentState(BaseModel):
    """LangGraph state schema  flows through every graph node.

    Pydantic v2 BaseModel is natively supported by LangGraph 1.x StateGraph:
      StateGraph(AgentState)
    Nodes access fields via attribute notation (state.messages, state.plan).

    Annotated reducers:
      messages         add_messages (LangGraph): append + deduplicate by .id
      execution_trace  operator.add: plain append (immutable TraceEvent items)
    """

    # Identity  pinned at ingress by the submit-message use case
    workspace_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    sub_agent_id: str = Field(default=DEFAULT_SUB_AGENT_ID, min_length=1)
    audience: Literal["external", "internal"] = DEFAULT_AUDIENCE
    channel: str = ""
    conversation_id: str = ""
    preview: bool = False
    agent_config: AgentConfig | None = None
    # Derived turn-ingress cache overwritten on every entry point; not authoritative.
    # Consumers must still call ToolRegistry.effective_for(agent_ref, state.agent_config)
    # (§4.1 inv. 6), and approval resume (task 3.4) must overwrite both fields.
    effective_tools: dict[str, list[str]] = Field(default_factory=dict)

    # Conversation  LangGraph's add_messages deduplicates by message .id
    messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)

    # Planning (Planner)
    plan: Plan | None = None

    # Retrieval (Retriever)
    retrieved_context: list[RetrievedChunk] = Field(default_factory=list)

    # Graph v1 routing and response channels (P1)
    # route is the router classification consumed by the graph edge.
    route: Literal["question", "task", "greeting", "human_control"] | None = None
    # conversation_mode can be set at ingress to suppress AI replies; the
    # human_control route takes precedence over content-based routing.
    conversation_mode: Literal["active", "assistance_requested", "human_control", "closed"] = (
        "active"
    )
    # guardrails_blocked is the input-guardrails stub output.
    guardrails_blocked: bool = False
    # draft_answer is the reasoner draft before the responder finalizes it.
    draft_answer: str | None = None
    # citations are JSON-safe citation records passed to the final event.
    citations: list[dict[str, Any]] = Field(default_factory=list)

    # Tool execution (Executor)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    pending_approvals: list[Approval] = Field(default_factory=list)

    # Execution trace  operator.add appends TraceEvent items
    # TODO(P4): execution_trace grows unboundedly across conversation turns.
    # Bounding/compaction strategy (windowing, summarization, or offloading to storage)
    # is deferred to P4 (observability & trace compaction).
    execution_trace: Annotated[list[TraceEvent], operator.add] = Field(default_factory=list)

    # Confidence & handoff
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    handoff: HandoffReason | None = None


# Msgpack serialization allowlist shared by the P0 in-memory checkpointer and the
# P3 Postgres checkpointer (via JsonPlusSerializer). Must contain classes or
# (module, name) tuples — NEVER dotted strings.
STATE_TYPES: tuple[type, ...] = (
    # Pydantic value objects flowing through state channels
    PlanStep,
    Plan,
    RetrievedChunk,
    AgentInstructions,
    AgentToolConfig,
    AgentConfig,
    ToolCall,
    Approval,
    TraceEvent,
    # StrEnums appearing in state channels
    ApprovalStatus,
    HandoffReason,
)
