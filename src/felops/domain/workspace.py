"""Workspace isolation types.

WorkspaceContext is set once at ingress (from the /workspaces/{workspace_id}/ path parameter) and
propagated into graph state, background-task context, MCP calls, log and trace
baggage.  Repositories require it as a non-optional argument.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field, field_validator


class WorkspaceContext(BaseModel, frozen=True):
    """Immutable workspace identity, propagated everywhere"""

    workspace_id: str = Field(min_length=1)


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


def coerce_domain_id(value: Any) -> str:
    """Normalize wire str or integer IDs at API ingress to canonical strings."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("identifier must be a non-empty string or integer")
    normalized = str(value)
    if not normalized.strip():
        raise ValueError("identifier must not be blank")
    return normalized


IngressId = Annotated[str, BeforeValidator(coerce_domain_id)]
