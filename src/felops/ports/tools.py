"""Tool Registry and Executor protocols — §4.1, §4 Executor, §5.1.

Boundary between orchestration (``tool_selector``, ``executor`` nodes) and the
services that implement the registry and the executor.  Graph nodes import these
Protocols instead of ``felops.services`` so the ``orchestrator`` layer keeps its
strict ``ports | domain`` import contract.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol, runtime_checkable

from felops.domain.agent import DEFAULT_AUDIENCE, AgentConfig, AgentRef
from felops.domain.events import EventType
from felops.domain.tools import (
    CatalogSnapshot,
    ExecutionScope,
    ToolCall,
    ToolOutcome,
    ToolSpec,
)
from felops.domain.workspace import WorkspaceContext

ToolEventSink = Callable[[EventType, dict[str, Any]], None]


@runtime_checkable
class ToolRegistryPort(Protocol):
    """Local catalog copy plus per-sub-agent effective tool sets (§4.1, §4.3)."""

    @property
    def catalog(self) -> CatalogSnapshot: ...

    @property
    def subagent_ids(self) -> frozenset[str]:
        """Return the set of registered sub-agent identifiers."""
        ...

    def predefined_tool_ids(self, sub_agent_id: str) -> frozenset[str] | None:
        """Return ``P_s`` for *sub_agent_id*, or ``None`` if unknown (internal only)."""
        ...

    def apply_catalog(self, payload: Mapping[str, object] | CatalogSnapshot) -> None:
        """Validate and atomically replace the local catalog copy (§4.3)."""
        ...

    def get(self, tool_id: str) -> ToolSpec | None:
        """Return the catalog entry for *tool_id*, or ``None`` when absent."""
        ...

    def effective_for(self, agent_ref: AgentRef, agent_config: AgentConfig) -> frozenset[str]:
        """Return ``E_s = P_s ∩ S`` minus unusable tools."""
        ...

    def recompute(
        self,
        agent_config: AgentConfig,
        *,
        agent_id: str = "config",
        audience: Literal["external", "internal"] = DEFAULT_AUDIENCE,
    ) -> dict[str, frozenset[str]]:
        """Derive ``E_s = P_s ∩ S`` for each sub-agent in *agent_config* (§4.1)."""
        ...

    def validate_args(self, call: ToolCall) -> list[str]:
        """Return argument violations for *call*; an empty list means valid."""
        ...


class CatalogFetchError(Exception):
    """Raised when pulling the global catalog from the Backend fails (§4.3, §7)."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


@runtime_checkable
class CatalogSource(Protocol):
    """Outbound source for pulling the full Backend catalog snapshot (§7)."""

    async def fetch_catalog(self) -> CatalogSnapshot:
        """Fetch and validate the full system catalog; raises ``CatalogFetchError`` on failure."""
        ...


@runtime_checkable
class ToolExecutor(Protocol):
    """Runs one already-authorised call and reports ``tool.*`` events."""

    async def execute(
        self,
        call: ToolCall,
        ctx: WorkspaceContext,
        scope: ExecutionScope,
        *,
        emit: ToolEventSink | None = None,
    ) -> ToolOutcome:
        """Execute *call*; *emit* receives this run's ``tool.*`` events."""
        ...


__all__ = [
    "CatalogFetchError",
    "CatalogSource",
    "ToolEventSink",
    "ToolExecutor",
    "ToolRegistryPort",
]
