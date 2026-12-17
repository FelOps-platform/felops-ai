"""Request and response schemas for the approval decision endpoint (Contract §5.2)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints

from felops.domain.state import StrictAgentConfig

ApprovalDecision = Literal["approved", "rejected"]
ApproverId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
DecisionNote = Annotated[str, StringConstraints(max_length=2000)]


class ApprovalDecisionRequest(BaseModel):
    """Body of POST /workspaces/{workspace_id}/approvals/{approval_id}/decision."""

    decision: ApprovalDecision
    approver_id: ApproverId
    note: DecisionNote | None = None
    agent_config: StrictAgentConfig


class ApprovalDecisionResponse(BaseModel):
    """202 response body."""

    job_id: str
