"""Contract test suite for ``Connector`` (§5.1, task 0.6, #148).

A *contract test* proves that a concrete adapter satisfies the ``Connector``
protocol.  This module provides:

1. ``FakeConnector`` — an in-memory stub that is itself a valid adapter, keyed
   by ``WorkspaceContext.workspace_id``.
2. ``TestConnectorContract`` — protocol-typed tests that any real adapter
   module can subclass by overriding the fixtures.

The contract enforces:

* **Idempotency** (§4.3): **every** call (reads and writes) carries a required
  ``idem_key``.  The connector forwards the key verbatim and never invents one.
* **Isolation** (§2.3): tools allowed under one workspace are never callable
  from another workspace.
* **Preview** (§8): preview reads omit ``conversation_id`` and run live;
  side-effecting writes in preview are rejected before transport.
* **Errors** (§4.2): execution failures and disconnected/unauthorized
  connectors (``connector_not_connected``) are returned as
  ``ToolResult(status="failed", error=ToolError(...))`` rather than raised.
"""

from __future__ import annotations

from typing import Any

import pytest

from felops.domain.tools import (
    SideEffectClass,
    ToolCallRequest,
    ToolError,
    ToolResult,
    ToolSpec,
)
from felops.domain.workspace import WorkspaceContext
from felops.ports.connector import Connector

_READ = ToolSpec(
    tool_id="lookup_order",
    connector_id="shopify",
    description="Read an order with its fulfillment, payment and refund status.",
    parameters={
        "type": "object",
        "properties": {"order_number": {"type": "string"}},
        "required": ["order_number"],
        "additionalProperties": False,
    },
    result_summary="Order {order_number} · {status}",
    effect_summary=None,
    version=1,
    deprecated=False,
)

_WRITE = ToolSpec(
    tool_id="send_invoice",
    connector_id="quickbooks",
    description="Email an existing tax invoice to the customer.",
    parameters={
        "type": "object",
        "properties": {
            "invoice_number": {"type": "string"},
            "amount": {"type": "number"},
            "recipient_email": {"type": "string"},
        },
        "required": ["invoice_number", "amount", "recipient_email"],
        "additionalProperties": False,
    },
    result_summary="Invoice {invoice_number} sent to {recipient_email}",
    effect_summary="Send invoice {invoice_number} for AED {amount} to {recipient_email}",
    version=1,
    deprecated=False,
)

_WS2_TOOL = ToolSpec(
    tool_id="get_case",
    connector_id="salesforce",
    description="Read a support case with its status and subject.",
    parameters={
        "type": "object",
        "properties": {"case_id": {"type": "string"}},
        "required": ["case_id"],
        "additionalProperties": False,
    },
    result_summary="Case {case_id} · {status} · {priority}",
    effect_summary=None,
    version=1,
    deprecated=False,
)

_WS1 = WorkspaceContext(workspace_id="ws-1")
_WS2 = WorkspaceContext(workspace_id="ws-2")


def _request(spec: ToolSpec, **overrides: Any) -> ToolCallRequest:
    preview = bool(overrides.get("preview", False))
    conversation_id = None if preview else overrides.get("conversation_id", "456")
    return ToolCallRequest(
        agent_id="12",
        conversation_id=conversation_id,
        call_id="call_1",
        connector_id=spec.connector_id,
        tool_id=spec.tool_id,
        arguments=overrides.get("arguments") or {},
        idem_key=overrides.get("idem_key", "idem-1"),
        preview=preview,
        side_effect_class=spec.side_effect_class,
    )


class FakeConnector:
    """In-memory ``Connector`` keyed by ``workspace_id``.

    Each workspace receives only its own registered ``ToolSpec`` list.  Calls
    record the exact forwarded ``request`` and ``ctx``.  Configured
    ``failing_tools`` return structured ``ToolResult(status="failed")``
    envelopes without relying on magic sentinel tool names.
    """

    def __init__(
        self,
        tools_by_workspace: dict[str, list[ToolSpec]],
        failing_tools: dict[str, ToolError] | None = None,
    ) -> None:
        self._tools_by_workspace = {
            ws_id: list(specs) for ws_id, specs in tools_by_workspace.items()
        }
        self._failing_tools = dict(failing_tools or {})
        self.calls: list[dict[str, Any]] = []

    async def call(
        self,
        request: ToolCallRequest,
        ctx: WorkspaceContext,
    ) -> ToolResult:
        if not isinstance(request.idem_key, str) or not request.idem_key.strip():
            raise ValueError("idem_key is required for every connector call")
        if request.preview and request.side_effect_class is SideEffectClass.SIDE_EFFECTING:
            raise ValueError("preview side-effecting calls must be mocked")
        if not request.preview and not request.conversation_id:
            raise ValueError("conversation_id is required for non-preview calls")

        self.calls.append({"request": request, "ctx": ctx})

        if request.tool_id in self._failing_tools:
            return ToolResult(
                status="failed", data=None, error=self._failing_tools[request.tool_id]
            )

        workspace_tool_ids = {
            spec.tool_id for spec in self._tools_by_workspace.get(ctx.workspace_id, ())
        }
        if request.tool_id not in workspace_tool_ids:
            return ToolResult(
                status="failed",
                data=None,
                error=ToolError(
                    code="connector_not_connected",
                    message=(
                        f"tool '{request.tool_id}' is not available in workspace "
                        f"'{ctx.workspace_id}'"
                    ),
                    retryable=False,
                ),
            )

        return ToolResult(
            status="succeeded",
            data={
                "workspace_id": ctx.workspace_id,
                "tool_id": request.tool_id,
                "args": dict(request.arguments),
            },
            error=None,
        )


# ---------------------------------------------------------------------------
# Protocol structural conformance
# ---------------------------------------------------------------------------


class TestConnectorProtocol:
    def test_is_structurally_compatible(self) -> None:
        connector: Connector = FakeConnector({_WS1.workspace_id: [_READ]})
        assert isinstance(connector, Connector)


# ---------------------------------------------------------------------------
# Contract tests — every Connector adapter must pass these
# ---------------------------------------------------------------------------


class TestConnectorContract:
    @pytest.fixture()
    def connector(self) -> Connector:
        return FakeConnector(
            {
                _WS1.workspace_id: [_READ, _WRITE],
                _WS2.workspace_id: [_WS2_TOOL],
            }
        )

    @pytest.fixture()
    def failing_connector(self) -> tuple[Connector, ToolCallRequest]:
        """Return ``(connector, request)`` whose call yields a structured failure."""
        err = ToolError(
            code="connector_not_connected",
            message="QuickBooks connector is not connected.",
            retryable=False,
        )
        return (
            FakeConnector(
                {_WS1.workspace_id: [_WRITE]},
                failing_tools={_WRITE.tool_id: err},
            ),
            _request(_WRITE, idem_key="idem-fail-1"),
        )

    def test_satisfies_protocol(self, connector: Connector) -> None:
        assert isinstance(connector, Connector)

    @pytest.mark.parametrize("idem_key", ["", "   ", "\t\n"])
    @pytest.mark.asyncio
    async def test_blank_idem_key_is_rejected(
        self, connector: Connector, idem_key: str
    ) -> None:
        bad_request = ToolCallRequest.model_construct(
            agent_id="12",
            conversation_id="456",
            call_id="call_1",
            connector_id="shopify",
            tool_id="lookup_order",
            arguments={},
            idem_key=idem_key,
            preview=False,
            side_effect_class=SideEffectClass.READ_ONLY,
        )
        with pytest.raises(ValueError):
            await connector.call(bad_request, _WS1)

    @pytest.mark.asyncio
    async def test_read_only_call_accepts_required_idem_key(
        self, connector: Connector
    ) -> None:
        request = _request(
            _READ,
            arguments={"order_number": "#1042"},
            idem_key="idem-read-1",
        )

        result = await connector.call(request, _WS1)

        assert result.status == "succeeded"
        assert result.error is None
        assert result.data is not None

    @pytest.mark.asyncio
    async def test_side_effecting_call_accepts_required_idem_key(
        self, connector: Connector
    ) -> None:
        request = _request(
            _WRITE,
            arguments={
                "invoice_number": "INV-2210",
                "amount": 349.0,
                "recipient_email": "sara.ali@example.com",
            },
            idem_key="idem-write-1",
        )

        result = await connector.call(request, _WS1)

        assert result.status == "succeeded"
        assert result.error is None
        assert result.data is not None

    @pytest.mark.asyncio
    async def test_preview_read_omits_conversation_id_and_runs_live(
        self, connector: Connector
    ) -> None:
        request = _request(
            _READ,
            arguments={"order_number": "#1042"},
            idem_key="idem-preview-1",
            preview=True,
        )

        result = await connector.call(request, _WS1)

        assert result.status == "succeeded"
        assert result.error is None
        assert result.data is not None

    @pytest.mark.asyncio
    async def test_workspaces_are_isolated(self, connector: Connector) -> None:
        """Tools in one workspace are never callable from another (§2.3)."""
        ws1_ok = await connector.call(
            _request(_READ, arguments={"order_number": "#1042"}, idem_key="idem-ws1"),
            _WS1,
        )
        ws2_ok = await connector.call(
            _request(_WS2_TOOL, arguments={"case_id": "CASE-5512"}, idem_key="idem-ws2"),
            _WS2,
        )
        assert ws1_ok.status == "succeeded"
        assert ws2_ok.status == "succeeded"

        cross_ws = await connector.call(
            _request(_READ, arguments={"order_number": "#1042"}, idem_key="idem-cross-ws"),
            _WS2,
        )
        assert cross_ws.status == "failed"
        assert cross_ws.error is not None
        assert cross_ws.error.code == "connector_not_connected"

    @pytest.mark.asyncio
    async def test_tool_error_is_returned_not_raised(
        self, failing_connector: tuple[Connector, ToolCallRequest]
    ) -> None:
        connector, request = failing_connector

        result = await connector.call(request, _WS1)

        assert result.status == "failed"
        assert result.data is None
        assert result.error is not None
        assert result.error.code
        assert result.error.message
        assert isinstance(result.error.retryable, bool)


# ---------------------------------------------------------------------------
# FakeConnector forwarding checks (specific to the in-memory test double)
# ---------------------------------------------------------------------------


class TestFakeConnectorForwarding:
    @pytest.mark.asyncio
    async def test_forwards_request_and_context_verbatim(self) -> None:
        fake = FakeConnector({_WS1.workspace_id: [_READ, _WRITE]})
        read_args = {"order_number": "#1042"}
        read_req = _request(_READ, arguments=read_args, idem_key="idem-read-42")
        write_req = _request(
            _WRITE, arguments={"invoice_number": "INV-2210"}, idem_key="idem-99"
        )

        read_result = await fake.call(read_req, _WS1)
        await fake.call(write_req, _WS1)

        assert read_result.data is not None
        assert read_result.data["args"] == read_args
        assert fake.calls[0] == {"request": read_req, "ctx": _WS1}
        assert fake.calls[1] == {"request": write_req, "ctx": _WS1}

    @pytest.mark.parametrize("idem_key", ["", "   ", "\t\n"])
    @pytest.mark.asyncio
    async def test_rejected_blank_idem_key_is_not_recorded(
        self, idem_key: str
    ) -> None:
        fake = FakeConnector({_WS1.workspace_id: [_READ]})
        bad_request = ToolCallRequest.model_construct(
            agent_id="12",
            conversation_id="456",
            call_id="call_1",
            connector_id="shopify",
            tool_id="lookup_order",
            arguments={},
            idem_key=idem_key,
            preview=False,
            side_effect_class=SideEffectClass.READ_ONLY,
        )
        with pytest.raises(ValueError):
            await fake.call(bad_request, _WS1)
        assert fake.calls == []
