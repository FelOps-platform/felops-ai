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
from pydantic import BaseModel, Field, StringConstraints, field_validator

from felops.domain._freeze import FrozenDict, freeze_value
from felops.domain.agent import (
    DEFAULT_AUDIENCE,
    DEFAULT_SUB_AGENT_ID,
    HandoffReason,
)
from felops.domain.agent import (
    AgentConfig as AgentConfig,
)
from felops.domain.agent import (
    AgentInstructions as AgentInstructions,
)
from felops.domain.agent import (
    AgentToolConfig as AgentToolConfig,
)
from felops.domain.agent import (
    StrictAgentConfig as StrictAgentConfig,
)
from felops.domain.agent import (
    StrictAgentInstructions as StrictAgentInstructions,
)
from felops.domain.agent import (
    StrictAgentToolConfig as StrictAgentToolConfig,
)
from felops.domain.conversation import ConversationMode
from felops.domain.guardrails import (
    GuardrailAction,
    GuardrailCategory,
    GuardrailResult,
    GuardrailStage,
    GuardrailViolation,
)
from felops.domain.plan import Plan as Plan
from felops.domain.plan import PlanStep as PlanStep
from felops.domain.policy import Decision, PolicyDecision
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.tools import ProposedToolCall
from felops.domain.tools import ToolCall as ToolCall

_Locale = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

# Supporting value objects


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
    locale: _Locale = "en"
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
    plan_step_args: dict[str, dict[str, Any]] = Field(default_factory=dict)
    plan_started_at: datetime | None = None
    plan_elapsed_seconds: float = 0.0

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
    # guardrails_blocked is the input-guardrails decision.
    guardrails_blocked: bool = False
    # Per-turn guardrail and candidate fields; all reset in guardrails_in.
    guardrails_input_result: GuardrailResult | None = None
    guardrails_output_result: GuardrailResult | None = None
    guardrails_output_blocked: bool = False
    candidate_reply: str | None = None
    candidate_citations: list[dict[str, Any]] = Field(default_factory=list)
    candidate_is_platform_template: bool = False
    responder_silent: bool = False
    # draft_answer is the reasoner draft before the responder finalizes it.
    draft_answer: str | None = None
    # citations are JSON-safe citation records passed to the final event.
    citations: list[dict[str, Any]] = Field(default_factory=list)

    # Tool execution (Executor)
    # tool_calls is the cross-turn history of executed calls on the thread.
    tool_calls: list[ToolCall] = Field(default_factory=list)
    pending_approvals: list[Approval] = Field(default_factory=list)
    active_approval_id: str | None = None
    approved_by: str | None = None

    # Graph v2 per-turn tool pipeline channels (reset by guardrails_in each turn):
    # reasoner -> proposed_tool_call -> tool_selector -> selected_tool_call
    # -> policy_check -> policy_decision -> executor -> turn_tool_calls.
    proposed_tool_call: ProposedToolCall | None = None
    selected_tool_call: ToolCall | None = None
    policy_decision: Decision | None = None
    tool_selection_error: str | None = None
    turn_tool_calls: list[ToolCall] = Field(default_factory=list)
    needs_clarification: bool = False

    # Execution trace  operator.add appends TraceEvent items
    # TODO(P4): execution_trace grows unboundedly across conversation turns.
    # Bounding/compaction strategy (windowing, summarization, or offloading to storage)
    # is deferred to P4 (observability & trace compaction).
    execution_trace: Annotated[list[TraceEvent], operator.add] = Field(default_factory=list)
    # Resolved prompt template content-hash versions for the current turn (reset in guardrails_in).
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    # Per-turn snapshots appended in responder so prior-turn hashes survive guardrails_in resets
    # without adding uncontracted EventType entries to execution_trace (Task 4.4 can project these).
    # TODO(P4): bounding/compaction deferred alongside execution_trace to Task 4.4.
    prompt_version_history: Annotated[list[dict[str, Any]], operator.add] = Field(
        default_factory=list
    )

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
    ProposedToolCall,
    Decision,
    Approval,
    TraceEvent,
    # StrEnums appearing in state channels
    ApprovalStatus,
    ConversationMode,
    HandoffReason,
    PolicyDecision,
    GuardrailViolation,
    GuardrailResult,
    GuardrailAction,
    GuardrailStage,
    GuardrailCategory,
)
