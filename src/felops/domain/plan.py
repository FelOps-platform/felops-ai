"""Pure plan value objects and PlannerPort DTOs (task 3.8).

Kept free of LangChain and LangGraph imports so ``felops.ports.planner`` can
depend solely on ``felops.domain.plan`` without violating ``import-linter``
contracts (ADR-0001, ADR-0010).
"""

from __future__ import annotations

import uuid
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator

from felops.domain.agent import DEFAULT_AUDIENCE, DEFAULT_SUB_AGENT_ID, AgentConfig
from felops.domain.retrieval_types import RetrievedChunk

_NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

PlanRejectionReason = Literal[
    "out_of_effective_set",
    "planner_invalid_output",
    "planner_timeout",
    "planner_error",
]


class PlanStep(BaseModel, frozen=True):
    """A single step in a plan.

    status transitions: pending -> running -> done | failed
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

    def current_step(self) -> PlanStep | None:
        """Return the active step at ``cursor``, or ``None`` if out of bounds."""
        if 0 <= self.cursor < len(self.steps):
            return self.steps[self.cursor]
        return None

    def has_failed_step(self) -> bool:
        """Return ``True`` when any step has status ``"failed"``."""
        return any(step.status == "failed" for step in self.steps)

    def is_complete(self) -> bool:
        """Return ``True`` when a non-empty plan finished all steps without failures."""
        return (
            bool(self.steps)
            and self.cursor >= len(self.steps)
            and not self.has_failed_step()
            and all(step.status == "done" for step in self.steps)
        )

    def _resolve_index(self, index: int | None) -> int:
        target = self.cursor if index is None else index
        if isinstance(target, bool) or not (0 <= target < len(self.steps)):
            raise IndexError(f"plan step index out of range: {target}")
        return target

    def _with_step_status(
        self,
        index: int | None,
        status: Literal["pending", "running", "done", "failed"],
        *,
        cursor: int | None = None,
    ) -> Plan:
        target = self._resolve_index(index)
        updated = list(self.steps)
        updated[target] = updated[target].model_copy(update={"status": status})
        return Plan(steps=updated, cursor=self.cursor if cursor is None else cursor)

    def mark_running(self, index: int | None = None) -> Plan:
        """Return a new ``Plan`` with the target step marked ``"running"``."""
        return self._with_step_status(index, "running")

    def mark_done(self, index: int | None = None, *, advance_cursor: bool = True) -> Plan:
        """Return a new ``Plan`` with the target step marked ``"done"``."""
        target = self._resolve_index(index)
        new_cursor = max(self.cursor, target + 1) if advance_cursor else self.cursor
        return self._with_step_status(target, "done", cursor=new_cursor)

    def mark_failed(self, index: int | None = None) -> Plan:
        """Return a new ``Plan`` with the target step marked ``"failed"``."""
        return self._with_step_status(index, "failed")

    def to_trace_steps(self) -> list[dict[str, Any]]:
        """Serialize steps for Contract §9 ``plan.created`` without raw arguments."""
        return [step.model_dump(mode="json") for step in self.steps]


class PlanMessage(BaseModel, frozen=True):
    """Vendor-free conversation turn item passed into ``PlannerPort.plan``."""

    role: Literal["user", "assistant"]
    content: str


class PlanRequest(BaseModel, frozen=True):
    """Input DTO for ``PlannerPort.plan`` (ADR-0010).

    Intentionally omits ``effective_tools`` so ``Planner`` derives ``E_s``
    solely from ``ToolRegistryPort.effective_for(...)`` (Design §4.1 inv. 1 & 6).
    """

    workspace_id: _NonEmptyStr
    agent_id: _NonEmptyStr
    sub_agent_id: _NonEmptyStr = DEFAULT_SUB_AGENT_ID
    audience: Literal["external", "internal"] = DEFAULT_AUDIENCE
    user_message: str
    history: tuple[PlanMessage, ...] = ()
    retrieved_context: tuple[RetrievedChunk, ...] = ()
    agent_config: AgentConfig
    max_steps: int = Field(default=2, ge=1, le=2)
    has_retriever: bool = False

    @field_validator("max_steps", mode="before")
    @classmethod
    def _reject_bool_max_steps(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("max_steps must be an integer, not bool")
        return value


class PlanResult(BaseModel, frozen=True):
    """Output DTO returned by ``PlannerPort.plan``."""

    plan: Plan = Field(default_factory=Plan)
    step_arguments: dict[str, dict[str, Any]] = Field(default_factory=dict)
    rejection_reason: PlanRejectionReason | None = None
    prompt_version: str | None = None
    prompt_versions: dict[str, str] = Field(default_factory=dict)


__all__ = [
    "Plan",
    "PlanMessage",
    "PlanRejectionReason",
    "PlanRequest",
    "PlanResult",
    "PlanStep",
]
