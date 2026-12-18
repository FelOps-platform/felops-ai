"""Workspace isolation types.

WorkspaceContext is set once at ingress (from the /workspaces/{workspace_id}/ path parameter) and
propagated into graph state, background-task context, tool calls, log and trace
baggage.  Repositories require it as a non-optional argument.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field, field_validator


class WorkspaceContext(BaseModel, frozen=True):
    """Immutable workspace identity, propagated everywhere"""

    workspace_id: str = Field(min_length=1)

    @field_validator("workspace_id")
    @classmethod
    def _valid_workspace_id(cls, value: str) -> str:
        value = value.strip()
        if not value or ":" in value:
            raise ValueError("workspace_id must be non-blank and must not contain ':'")
        return value


workspace_ctx_var: ContextVar[WorkspaceContext | None] = ContextVar(
    "workspace_context", default=None
)


def make_thread_id(workspace_id: str, conversation_id: str) -> str:
    """Return the canonical domain thread identifier."""
    return f"{workspace_id}:{conversation_id}"


class NameSpace(BaseModel, frozen=True):
    """Knowledge namespace: workspace + agent + source .

    Knowledge is agent-level and shared by all of the agent's sub-agents.
    Default: shared collection per embedding model with indexed workspace_id
    payload.  Enterprise tier: dedicated collection.

    ``source_id`` is required for writes (upsert/delete), where a source is the
    unit of ownership.  It is optional for reads: ``None`` means "every source
    of this agent", which is how chat retrieval is scoped (§3.2: workspace +
    agent).  A blank string is never accepted.
    """

    workspace_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    source_id: str | None = Field(default=None, min_length=1)

    @field_validator("source_id")
    @classmethod
    def _reject_blank_source(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("source_id must not be blank when provided")
        return value


def validate_namespace(ns: object, *, require_source: bool) -> None:
    """Validate vector operation scope, including runtime or duck-typed values.

    Reads require workspace and agent scope and may use ``source_id=None``
    for agent-wide retrieval. Writes also require a nonblank source identifier.
    """
    for field in ("workspace_id", "agent_id"):
        value = getattr(ns, field, None)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"namespace {field} is required; workspace scoping is derived from NameSpace"
            )

    source_id = getattr(ns, "source_id", None)
    if source_id is None:
        if require_source:
            raise ValueError(
                "namespace source_id is required for writes; "
                "workspace scoping is derived from NameSpace"
            )
        return
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError(
            "namespace source_id must be a non-empty string when provided; "
            "workspace scoping is derived from NameSpace"
        )


def coerce_domain_id(value: Any) -> str:
    """Normalize wire str or integer IDs at API ingress to canonical strings."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("identifier must be a non-empty string or integer")
    normalized = str(value).strip()
    if not normalized:
        raise ValueError("identifier must not be blank")
    return normalized


def to_wire_id(value: str) -> int | str:
    """Convert canonical string IDs to integers on the wire when strictly numeric."""
    stripped = value.strip()
    if (
        stripped.isascii()
        and stripped.isdigit()
        and (stripped == "0" or not stripped.startswith("0"))
    ):
        try:
            return int(stripped)
        except ValueError:
            return stripped
    return stripped


IngressId = Annotated[str, BeforeValidator(coerce_domain_id)]
