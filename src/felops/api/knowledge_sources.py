from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from felops.api.deps import clean_path_id, get_knowledge_sources, get_workspace_context
from felops.domain.ingestion import IngestionStatus, SourceType
from felops.domain.workspace import IngressId, WorkspaceContext
from felops.services.ingestion.text import MAX_INGESTION_BYTES
from felops.services.knowledge_sources import (
    KnowledgeSourceService,
    SourceAgentMismatch,
    SourceMetadataMismatch,
    SourceNotFailed,
    SourceNotFound,
    VectorStoreUnavailable,
)

MAX_NAME_LENGTH = 255


def _validation_error_detail(
    exc: ValidationError | RequestValidationError,
) -> list[dict[str, object]]:
    # Report only where and why. Never echo the input: it can hold the presigned ref.
    return [{"loc": list(error["loc"]), "msg": error["msg"]} for error in exc.errors()]


class _SanitizedValidationRoute(APIRoute):
    """Strip request input from FastAPI's body/path validation errors."""

    def get_route_handler(
        self,
    ) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        original_handler = super().get_route_handler()

        async def handler(request: Request) -> Response:
            try:
                return await original_handler(request)
            except RequestValidationError as exc:
                raise HTTPException(
                    status_code=422,
                    detail=_validation_error_detail(exc),
                ) from exc

        return handler


router = APIRouter(
    prefix="/workspaces/{workspace_id}/knowledge-sources",
    tags=["knowledge-sources"],
    route_class=_SanitizedValidationRoute,
)
purge_router = APIRouter(
    prefix="/workspaces/{workspace_id}/agents/{agent_id}/knowledge-sources",
    tags=["knowledge-sources"],
    route_class=_SanitizedValidationRoute,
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


class RetrySourceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ref: str = Field(min_length=1, max_length=MAX_INGESTION_BYTES)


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
        raise HTTPException(status_code=422, detail=_validation_error_detail(exc)) from exc
    except SourceAgentMismatch as exc:
        raise HTTPException(status_code=409, detail="source_agent_mismatch") from exc
    except SourceMetadataMismatch as exc:
        raise HTTPException(status_code=409, detail="source_metadata_mismatch") from exc
    except SourceNotFound as exc:
        raise HTTPException(status_code=404, detail="source_not_found") from exc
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


@router.post("/{source_id}/retry", status_code=202, response_model=AddSourceResponse)
async def retry_source(
    source_id: str,
    body: RetrySourceRequest,
    ctx: WorkspaceDep,
    service: ServiceDep,
) -> AddSourceResponse:
    safe_source_id = clean_path_id(source_id, "source_id")
    try:
        record = await service.retry(
            workspace_id=ctx.workspace_id,
            source_id=safe_source_id,
            ref=body.ref,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=_validation_error_detail(exc)) from exc
    except SourceNotFound as exc:
        raise HTTPException(status_code=404, detail="source_not_found") from exc
    except SourceNotFailed as exc:
        raise HTTPException(status_code=409, detail="source_not_failed") from exc
    except VectorStoreUnavailable as exc:
        raise HTTPException(status_code=502, detail="vector_store_unavailable") from exc
    try:
        response_source_id = int(record.source_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="source_id must be numeric") from exc
    return AddSourceResponse(source_id=response_source_id, status=record.status)


@router.delete("/{source_id}", status_code=204)
async def delete_source(
    source_id: str,
    ctx: WorkspaceDep,
    service: ServiceDep,
) -> Response:
    safe_source_id = clean_path_id(source_id, "source_id")
    try:
        await service.delete(workspace_id=ctx.workspace_id, source_id=safe_source_id)
    except VectorStoreUnavailable as exc:
        raise HTTPException(status_code=502, detail="vector_store_unavailable") from exc
    return Response(status_code=204)


@purge_router.delete("", status_code=204)
async def purge_agent_sources(
    agent_id: str,
    ctx: WorkspaceDep,
    service: ServiceDep,
) -> Response:
    safe_agent_id = clean_path_id(agent_id, "agent_id")
    try:
        await service.purge_agent(
            workspace_id=ctx.workspace_id,
            agent_id=safe_agent_id,
        )
    except VectorStoreUnavailable as exc:
        raise HTTPException(status_code=502, detail="vector_store_unavailable") from exc
    return Response(status_code=204)
