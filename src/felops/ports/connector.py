"""Connector protocol — §5.1, ``ai-service-contract.md`` §4.1.

The single swap point for tool transport.  In production and local
development, the AI Service executes tools through the Backend REST endpoint
``POST /internal/workspaces/{workspace_id}/tools/call`` (``BackendConnector``).
Catalog definitions are Backend-owned and arrive via ``PUT /catalog`` push and
``GET /catalog`` startup pull rather than runtime MCP tool discovery.

Idempotency (§4.3, ``ai-service-contract.md`` §4.3): **every** call (reads and
writes) carries a required ``idem_key`` on ``ToolCallRequest``.  The connector
forwards the key verbatim and never invents one.  Duplicate suppression
belongs to the executor's ledger and the backend, not to this port.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from felops.domain.tools import ToolCallRequest, ToolResult
from felops.domain.workspace import WorkspaceContext


@runtime_checkable
class Connector(Protocol):
    """Async tool connector.

    Methods
    -------
    `call`
        Invoke *request* under *ctx*, returning a structured ``ToolResult``.

    Isolation (§2.3): ``ctx`` scopes workspace execution on every call.
    Credentials never leave the backend.

    Errors (§4.2): execution failures — including provider errors, exhausted
    retries, disconnected or unauthorized connectors
    (``code="connector_not_connected"``), and unresolved ``202 running``
    executions — are returned as
    ``ToolResult(status="failed", data=None, error=ToolError(...))`` so the
    executor can route directly to the appropriate handoff path instead of
    crashing with an uncaught exception.
    """

    async def call(
        self,
        request: ToolCallRequest,
        ctx: WorkspaceContext,
    ) -> ToolResult: ...
