from __future__ import annotations

import hmac
from typing import TYPE_CHECKING, Annotated

from fastapi import Depends, HTTPException, Path, Request, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langgraph.graph.state import CompiledStateGraph

from felops.app.settings import Settings
from felops.domain.workspace import WorkspaceContext, coerce_domain_id, workspace_ctx_var
from felops.ports.connector import Connector
from felops.ports.conversations import ConversationManagerPort
from felops.ports.embedding import EmbeddingModel
from felops.ports.jobs import JobRepository
from felops.ports.tools import ToolRegistryPort
from felops.ports.vector import VectorStore
from felops.services.event_bus import EventBus
from felops.services.knowledge_sources import KnowledgeSourceService
from felops.services.message_service import MessageService

if TYPE_CHECKING:
    from felops.adapters.postgres import PostgresPool

security = HTTPBearer(auto_error=False)
AgentIdPath = Annotated[str, Path(description="Agent identifier", min_length=1, max_length=255)]
ConversationIdPath = Annotated[
    str, Path(description="Conversation identifier", min_length=1, max_length=255)
]


def clean_path_id(value: str, name: str) -> str:
    """Normalize an ID-like path parameter, returning HTTP 400 for blanks."""
    try:
        return coerce_domain_id(value)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{name} must not be blank.",
        ) from None


def _matches_bearer_token(
    credentials: HTTPAuthorizationCredentials | None, expected_token: str
) -> bool:
    if credentials is None:
        return False
    presented = credentials.credentials
    if not presented:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), expected_token.encode("utf-8"))


def get_current_workspace_context() -> WorkspaceContext:
    ctx = workspace_ctx_var.get()
    if ctx is None:
        raise RuntimeError("WorkspaceContext has not been initialized for this request.")
    return ctx


def get_settings(request: Request) -> Settings:
    container = getattr(request.app.state, "container", None)
    if container is not None and getattr(container, "settings", None) is not None:
        return container.settings
    return Settings(_env_file=None)


async def verify_backend_identity(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(security)],
    settings: Annotated[Settings | None, Depends(get_settings)] = None,
) -> None:
    resolved_settings = settings if settings is not None else Settings(_env_file=None)
    expected_token = resolved_settings.auth.backend_identity_token
    if expected_token is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="AUTH__BACKEND_IDENTITY_TOKEN is not configured.",
        )
    if not _matches_bearer_token(credentials, expected_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


async def get_workspace_context(
    workspace_id: Annotated[str, Path(description="Workspace identifier from path")],
    _: Annotated[None, Depends(verify_backend_identity)],
) -> WorkspaceContext:
    try:
        ctx = WorkspaceContext(workspace_id=workspace_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="workspace_id must be non-blank and must not contain ':'.",
        ) from exc
    workspace_ctx_var.set(ctx)
    return ctx


def get_graph(request: Request) -> CompiledStateGraph:
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        raise RuntimeError("Graph has not been initialized on app.state.")
    return graph


def get_embedding_model(request: Request) -> EmbeddingModel:
    embedding = getattr(request.app.state, "embedding", None)
    if embedding is None:
        raise RuntimeError("EmbeddingModel has not been initialized on app.state.")
    return embedding


def get_vector_store(request: Request) -> VectorStore:
    vector_store = getattr(request.app.state, "vector_store", None)
    if vector_store is None:
        raise RuntimeError("VectorStore has not been initialized on app.state.")
    return vector_store


def get_connector(request: Request) -> Connector:
    connector = getattr(request.app.state, "connector", None)
    if connector is None:
        raise RuntimeError("Connector has not been initialized on app.state.")
    return connector


def get_postgres(request: Request) -> PostgresPool:
    postgres = getattr(request.app.state, "postgres", None)
    if postgres is None:
        raise RuntimeError("PostgresPool has not been initialized on app.state.")
    return postgres


def get_knowledge_sources(request: Request) -> KnowledgeSourceService:
    service = getattr(request.app.state, "knowledge_sources", None)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ingestion_not_configured",
        )
    return service


def get_message_service(request: Request) -> MessageService:
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise RuntimeError("Container has not been initialized on app.state.")
    svc = getattr(container, "message_service", None)
    if svc is None:
        raise RuntimeError("MessageService has not been initialized in the container.")
    return svc


def get_event_bus(request: Request) -> EventBus:
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise RuntimeError("Container has not been initialized on app.state.")
    event_bus = getattr(container, "event_bus", None)
    if event_bus is None:
        raise RuntimeError("EventBus has not been initialized in the container.")
    return event_bus


def get_tool_registry(request: Request) -> ToolRegistryPort:
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise RuntimeError("Container has not been initialized on app.state.")
    registry = getattr(container, "tool_registry", None)
    if registry is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="tool_registry_not_configured",
        )
    return registry


def get_jobs(request: Request) -> JobRepository:
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise RuntimeError("Container has not been initialized on app.state.")
    jobs = getattr(container, "jobs", None)
    if jobs is None:
        raise RuntimeError("JobRepository has not been initialized in the container.")
    return jobs


def get_conversation_manager(request: Request) -> ConversationManagerPort:
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise RuntimeError("Container has not been initialized on app.state.")
    manager = getattr(container, "conversation_manager", None)
    if manager is None:
        raise RuntimeError("ConversationManager has not been initialized in the container.")
    return manager
