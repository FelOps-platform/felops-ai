"""POST /workspaces/{workspace_id}/approvals/{approval_id}/decision route (Task 3.4).

Contract §5.2: the Backend delivers the approver's decision, and the AI Service
resumes the paused run in the background, returning the resume job's id.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, status
from fastapi.responses import JSONResponse

from felops.api.deps import clean_path_id, get_message_service, get_workspace_context
from felops.api.schemas.approvals import ApprovalDecisionRequest, ApprovalDecisionResponse
from felops.domain.workspace import WorkspaceContext
from felops.services.message_service import (
    ApprovalNotFound,
    ApprovalResumeBusy,
    MessageService,
    ResumeApprovalCommand,
)

router = APIRouter()


@router.post(
    "/workspaces/{workspace_id}/approvals/{approval_id}/decision",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=ApprovalDecisionResponse,
    responses={
        404: {"description": "Approval not found or already decided"},
        409: {"description": "A resume job is already active on the conversation"},
    },
    summary="Deliver an approval decision and resume the paused run",
    description=(
        "Accepts an approved or rejected decision from the Backend, resumes the "
        "paused graph run asynchronously, and returns the resume job_id."
    ),
)
async def decide_approval(
    approval_id: Annotated[
        str, Path(description="Approval identifier", min_length=1, max_length=255)
    ],
    body: ApprovalDecisionRequest,
    workspace: Annotated[WorkspaceContext, Depends(get_workspace_context)],
    message_service: Annotated[MessageService, Depends(get_message_service)],
) -> ApprovalDecisionResponse | JSONResponse:
    """Handle POST /workspaces/{workspace_id}/approvals/{approval_id}/decision."""
    clean_approval_id = clean_path_id(approval_id, "approval_id")
    command = ResumeApprovalCommand(
        workspace=workspace,
        approval_id=clean_approval_id,
        decision=body.decision,
        approver_id=body.approver_id,
        note=body.note,
        agent_config=body.agent_config.to_agent_config(),
    )
    try:
        job = await message_service.resume_approval(command)
    except ApprovalNotFound as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="approval_not_found",
        ) from exc
    except ApprovalResumeBusy as exc:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"job_id": exc.job_id},
        )
    return ApprovalDecisionResponse(job_id=job.job_id)
