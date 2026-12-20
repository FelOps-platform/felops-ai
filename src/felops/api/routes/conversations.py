"""POST /workspaces/{workspace_id}/conversations/{conversation_id}/mode route (Task 4.3).

Contract §8: the Backend manually changes a conversation's lifecycle mode.
"""

from __future__ import annotations

import logging
import re
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from felops.api.deps import (
    ConversationIdPath,
    clean_path_id,
    get_conversation_manager,
    get_workspace_context,
)
from felops.api.schemas.conversations import (
    SetConversationModeRequest,
    SetConversationModeResponse,
)
from felops.domain.conversation import ConversationMode, InvalidModeTransitionError
from felops.domain.workspace import WorkspaceContext
from felops.ports.conversations import ConversationManagerPort

logger = logging.getLogger(__name__)

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")

router = APIRouter()


def _sanitize_log_value(value: str) -> str:
    return _CONTROL_CHARS.sub(lambda match: f"\\x{ord(match.group()):02x}", value)


@router.post(
    "/workspaces/{workspace_id}/conversations/{conversation_id}/mode",
    status_code=status.HTTP_200_OK,
    response_model=SetConversationModeResponse,
    responses={
        400: {"description": "Invalid workspace_id or conversation_id path parameter"},
        401: {"description": "Missing or invalid backend bearer token"},
        409: {"description": "Requested mode transition is not allowed from the current mode"},
        422: {"description": "Request body failed validation"},
        500: {"description": "AUTH__BACKEND_IDENTITY_TOKEN is not configured"},
    },
    summary="Manually change a conversation's mode",
    description=(
        "Applies a manual conversation mode transition (active, human_control, or closed) "
        "and returns the updated thread metadata."
    ),
)
async def set_conversation_mode(
    conversation_id: ConversationIdPath,
    body: SetConversationModeRequest,
    workspace: Annotated[WorkspaceContext, Depends(get_workspace_context)],
    conversation_manager: Annotated[ConversationManagerPort, Depends(get_conversation_manager)],
) -> SetConversationModeResponse:
    """Handle POST /workspaces/{workspace_id}/conversations/{conversation_id}/mode."""
    clean_conversation_id = clean_path_id(conversation_id, "conversation_id")
    try:
        thread = await conversation_manager.set_mode(
            workspace,
            clean_conversation_id,
            ConversationMode(body.mode),
            actor=body.actor,
        )
    except InvalidModeTransitionError as exc:
        logger.warning(
            "conversation mode transition rejected: "
            "workspace_id=%s conversation_id=%s "
            "current_mode=%s requested_mode=%s",
            _sanitize_log_value(workspace.workspace_id),
            _sanitize_log_value(clean_conversation_id),
            exc.current.value,
            exc.target.value,
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "invalid_mode_transition",
                "current_mode": exc.current.value,
                "requested_mode": exc.target.value,
            },
        ) from exc

    logger.info(
        "conversation mode updated: "
        "workspace_id=%s conversation_id=%s mode=%s has_actor=%s",
        _sanitize_log_value(workspace.workspace_id),
        _sanitize_log_value(thread.conversation_id),
        thread.mode.value,
        thread.mode_updated_by is not None,
    )
    return SetConversationModeResponse(
        conversation_id=thread.conversation_id,
        mode=thread.mode,
        mode_updated_by=thread.mode_updated_by,
        mode_updated_at=thread.mode_updated_at,
    )
