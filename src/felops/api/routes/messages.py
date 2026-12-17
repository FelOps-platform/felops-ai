"""POST /workspaces/{workspace_id}/conversations/{id}/messages route.

Task 1.7 — §2.2, §7.1, §3.1 of contract.

This module contains ONLY the HTTP handler. All business logic lives in
felops.services.message_service.MessageService.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, status
from fastapi.responses import JSONResponse

from felops.api.deps import (
    ConversationIdPath,
    clean_path_id,
    get_message_service,
    get_workspace_context,
)
from felops.api.schemas.messages import SubmitMessageRequest, SubmitMessageResponse
from felops.domain.job import JobSender
from felops.domain.workspace import WorkspaceContext
from felops.services.message_service import (
    ConversationBusy,
    DuplicateIdempotencyKey,
    MessageService,
    SubmitMessageCommand,
)

router = APIRouter()


async def _build_submit_command(
    body: SubmitMessageRequest,
    workspace: Annotated[WorkspaceContext, Depends(get_workspace_context)],
    conversation_id: ConversationIdPath,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key", max_length=255)] = None,
) -> SubmitMessageCommand:
    if idempotency_key is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Idempotency-Key is required.",
        )
    return SubmitMessageCommand(
        workspace=workspace,
        conversation_id=clean_path_id(conversation_id, "conversation_id"),
        idempotency_key=clean_path_id(idempotency_key, "Idempotency-Key"),
        agent_id=body.agent_id,
        channel=body.channel,
        content=body.content,
        locale=body.locale,
        sender=JobSender(id=body.sender.id, name=body.sender.name),
        agent_config=body.agent_config.to_agent_config(),
        request=body.model_dump(mode="json"),
    )


@router.post(
    "/workspaces/{workspace_id}/conversations/{conversation_id}/messages",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=SubmitMessageResponse,
    responses={409: {"description": "Conversation already has an active or paused job"}},
    summary="Submit a message to a conversation",
    description=(
        "Accepts a customer message and starts an async graph run. "
        "Returns 202 with a job_id. Duplicate Idempotency-Key returns "
        "the same job_id."
    ),
)
async def submit_message(
    command: Annotated[SubmitMessageCommand, Depends(_build_submit_command)],
    message_service: Annotated[MessageService, Depends(get_message_service)],
) -> SubmitMessageResponse | JSONResponse:
    """Handle POST /workspaces/{workspace_id}/conversations/{conversation_id}/messages."""
    try:
        job = await message_service.submit_message(command)
    except DuplicateIdempotencyKey as exc:
        # Return the same job_id — not an error (§7.1 contract).
        return SubmitMessageResponse(job_id=exc.existing_job.job_id)
    except ConversationBusy as exc:
        if exc.existing_job is not None:
            return JSONResponse(
                status_code=status.HTTP_409_CONFLICT,
                content={"job_id": str(exc.existing_job.job_id)},
            )
        detail = (
            f"Conversation is waiting for approval: {exc.approval_id}"
            if exc.approval_id is not None
            else "Conversation already has an active or pending job."
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=detail,
        ) from exc

    return SubmitMessageResponse(job_id=job.job_id)
