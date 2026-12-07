from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, ValidationError

from felops.api.deps import clean_path_id, get_knowledge_sources, get_workspace_context
from felops.domain.ingestion import IngestionStatus, SourceType
from felops.domain.workspace import IngressId, WorkspaceContext
from felops.services.ingestion.text import MAX_INGESTION_BYTES
from felops.services.knowledge_sources import DuplicateSourceError, KnowledgeSourceService

MAX_NAME_LENGTH = 255

router = APIRouter(
    prefix="/workspaces/{workspace_id}/knowledge-sources", tags=["knowledge-sources"]
)

WorkspaceDep = Annotated[WorkspaceContext, Depends(get_workspace_context)]
ServiceDep = Annotated[KnowledgeSourceService, Depends(get_knowledge_sources)]


class AddSourceRequest(BaseModel):
    # Strict positive JSON integer owned by the Backend (stricter than agent_id: IngressId).
    source_id: int = Field(strict=True, gt=0)
    agent_id: IngressId  # the Backend sends an integer; IngressId normalizes it to a string
    type: SourceType
    ref: str = Field(min_length=1, max_length=MAX_INGESTION_BYTES)
    name: str = Field(min_length=1, max_length=MAX_NAME_LENGTH)


class AddSourceResponse(BaseModel):
    source_id: int
    status: IngestionStatus


class SourceStatusResponse(BaseModel):
    status: IngestionStatus
    chunks: int
    error: str | None


@router.post("", status_code=202, response_model=AddSourceResponse)
async def add_source(
    body: AddSourceRequest, ctx: WorkspaceDep, service: ServiceDep
) -> AddSourceResponse:
    try:
        record = await service.submit(
            workspace_id=ctx.workspace_id,
            agent_id=body.agent_id,
            source_id=str(body.source_id),
            source_type=body.type,
            name=body.name,
            ref=body.ref,
        )
    except ValidationError as exc:
        # Report only where and why. Never echo the input: it can hold the presigned ref.
        detail = [{"loc": list(error["loc"]), "msg": error["msg"]} for error in exc.errors()]
        raise HTTPException(status_code=422, detail=detail) from exc
    except DuplicateSourceError as exc:
        raise HTTPException(status_code=409, detail="source_already_exists") from exc
    return AddSourceResponse(source_id=body.source_id, status=record.status)


@router.get("/{source_id}", response_model=SourceStatusResponse)
async def get_source(
    source_id: str, ctx: WorkspaceDep, service: ServiceDep
) -> SourceStatusResponse:
    safe_source_id = clean_path_id(source_id, "source_id")
    record = await service.get(ctx.workspace_id, safe_source_id)
    if record is None:
        raise HTTPException(status_code=404, detail="source_not_found")
    return SourceStatusResponse(status=record.status, chunks=record.chunks, error=record.error)
