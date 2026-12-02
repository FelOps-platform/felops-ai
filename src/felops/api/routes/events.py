"""GET server-sent events for a conversation."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, status
from fastapi.responses import StreamingResponse

from felops.api.deps import (
    ConversationIdPath,
    clean_path_id,
    get_event_bus,
    get_workspace_context,
)
from felops.domain.workspace import WorkspaceContext
from felops.services.event_bus import EventBus

router = APIRouter()


@router.get(
    "/workspaces/{workspace_id}/conversations/{conversation_id}/events",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
    summary="Stream conversation events over SSE",
)
async def stream_events(
    workspace: Annotated[WorkspaceContext, Depends(get_workspace_context)],
    conversation_id: ConversationIdPath,
    event_bus: Annotated[EventBus, Depends(get_event_bus)],
    last_event_id: Annotated[
        str | None,
        Header(alias="Last-Event-ID", max_length=64),
    ] = None,
) -> StreamingResponse:
    safe_conversation_id = clean_path_id(conversation_id, "conversation_id")
    if last_event_id is None:
        after_seq = 0
    else:
        stripped = last_event_id.strip()
        if not stripped.isascii() or not stripped.isdigit():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Last-Event-ID must be a non-negative integer.",
            )
        after_seq = int(stripped)

    async def event_stream() -> AsyncIterator[str]:
        async for envelope in event_bus.subscribe(
            workspace.workspace_id,
            safe_conversation_id,
            after_seq=after_seq,
        ):
            yield (
                f"id: {envelope.seq}\n"
                f"event: {envelope.type.value}\n"
                f"data: {envelope.model_dump_json()}\n\n"
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
