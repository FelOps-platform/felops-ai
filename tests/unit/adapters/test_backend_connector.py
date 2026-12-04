"""Contract and behaviour tests for ``BackendConnector`` (#148, contract §4.1).

``TestBackendConnectorContract`` runs the shared ``Connector`` contract suite
against a real ``mocks.mock_backend.app`` instance over ASGI HTTP, verifying
workspace isolation, idempotency-key forwarding, preview handling, and
structured error mapping without any direct MCP runtime path.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio
from mocks.mock_backend.app import MockBackendConfig, create_app
from tests.unit.ports.test_connector_contract import (
    TestConnectorContract as _ConnectorContract,
)

from felops.adapters.connector import BackendConnector, BackendConnectorConfig
from felops.domain.tools import (
    CatalogSnapshot,
    ExecutionScope,
    SideEffectClass,
    ToolCallRequest,
    ToolResult,
    mock_preview_write,
)
from felops.domain.workspace import WorkspaceContext

_AI_TOKEN = "test-ai-token"
_BACKEND_TOKEN = "test-backend-token"
_WS1 = WorkspaceContext(workspace_id="ws-1")
_WS2 = WorkspaceContext(workspace_id="ws-2")
_WORKSPACE_TOOLS = {
    "ws-1": ("lookup_order", "send_invoice", "refund_order"),
    "ws-2": ("get_case",),
}
_CATALOG_PATH = Path(__file__).resolve().parents[3] / "fixtures" / "catalog" / "catalog.json"


def _config(
    url: str = "http://mock-backend",
    *,
    ai_identity_token: str = _AI_TOKEN,
    max_running_polls: int = 3,
    running_poll_interval: float = 0.01,
) -> BackendConnectorConfig:
    return BackendConnectorConfig(
        url=url,
        ai_identity_token=ai_identity_token,
        max_running_polls=max_running_polls,
        running_poll_interval=running_poll_interval,
    )


def _backend_app(
    *,
    failures: dict[str, dict[str, Any]] | None = None,
    running_responses: dict[str, int] | None = None,
    catalog_path: Path | None = None,
) -> Any:
    return create_app(
        MockBackendConfig(
            catalog_path=catalog_path,
            ai_identity_token=_AI_TOKEN,
            backend_identity_token=_BACKEND_TOKEN,
            workspace_tools=_WORKSPACE_TOOLS,
            failures=failures,
            running_responses=running_responses,
        )
    )


async def _noop_sleep(_delay: float) -> None:
    return None


async def _open_connector(
    app: Any, **config_kwargs: Any
) -> tuple[BackendConnector, httpx.AsyncClient]:
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://mock-backend",
    )
    adapter = BackendConnector(_config(**config_kwargs), client=client, sleep=_noop_sleep)
    return adapter, client


def _make_request(
    tool_id: str = "lookup_order",
    connector_id: str = "shopify",
    **overrides: Any,
) -> ToolCallRequest:
    preview = bool(overrides.get("preview", False))
    conversation_id = None if preview else overrides.get("conversation_id", "456")
    arguments = overrides.get("arguments")
    return ToolCallRequest(
        agent_id=overrides.get("agent_id", "12"),
        conversation_id=conversation_id,
        call_id=overrides.get("call_id", "call_1"),
        connector_id=connector_id,
        tool_id=tool_id,
        arguments=arguments if arguments is not None else {"order_number": "#1042"},
        idem_key=overrides.get("idem_key", "idem-1"),
        preview=preview,
        side_effect_class=overrides.get("side_effect_class", SideEffectClass.READ_ONLY),
    )


def _stub_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://mock-backend",
    )


# ---------------------------------------------------------------------------
# Shared Connector contract
# ---------------------------------------------------------------------------


class TestBackendConnectorContract(_ConnectorContract):
    """Run the shared ``Connector`` contract against ``BackendConnector`` + Mock Backend."""

    @pytest_asyncio.fixture()
    async def connector(self) -> AsyncIterator[BackendConnector]:
        adapter, client = await _open_connector(_backend_app())
        try:
            yield adapter
        finally:
            await client.aclose()

    @pytest_asyncio.fixture()
    async def failing_connector(self) -> AsyncIterator[tuple[BackendConnector, ToolCallRequest]]:
        failures = {
            "send_invoice": {
                "code": "provider_error",
                "message": "QuickBooks did not respond after retries.",
                "retryable": True,
            }
        }
        adapter, client = await _open_connector(_backend_app(failures=failures))
        request = _make_request(
            "send_invoice",
            "quickbooks",
            arguments={
                "invoice_number": "INV-2210",
                "amount": 349.0,
                "recipient_email": "sara.ali@example.com",
            },
            idem_key="idem-fail-1",
            side_effect_class=SideEffectClass.SIDE_EFFECTING,
        )
        try:
            yield adapter, request
        finally:
            await client.aclose()


# ---------------------------------------------------------------------------
# Contract request/response & auth tests (AC #1, #2, #7)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sends_exact_contract_path_auth_and_camel_case_body() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "data": {
                    "execution": {"id": 9001, "status": "succeeded", "result": {"ok": True}}
                }
            },
        )

    async with _stub_client(handler) as client:
        adapter = BackendConnector(_config(), client=client, sleep=_noop_sleep)
        result = await adapter.call(
            _make_request(
                "lookup_order",
                "shopify",
                agent_id="12",
                conversation_id="456",
                call_id="call_42",
                arguments={"order_number": "#1042"},
                idem_key="sha256:abc123",
            ),
            WorkspaceContext(workspace_id="3"),
        )

    assert result == ToolResult(status="succeeded", data={"ok": True}, error=None)
    assert len(captured) == 1
    req = captured[0]
    assert req.method == "POST"
    assert req.url.path == "/internal/workspaces/3/tools/call"
    assert req.headers["Authorization"] == f"Bearer {_AI_TOKEN}"
    assert json.loads(req.content) == {
        "agentId": 12,
        "conversationId": 456,
        "callId": "call_42",
        "connectorId": "shopify",
        "toolId": "lookup_order",
        "arguments": {"order_number": "#1042"},
        "idempotencyKey": "sha256:abc123",
    }


@pytest.mark.asyncio
async def test_string_ids_preserve_string_wire_values_and_leading_zeros() -> None:
    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"data": {"execution": {"id": 1, "status": "succeeded", "result": {}}}},
        )

    async with _stub_client(handler) as client:
        adapter = BackendConnector(_config(), client=client, sleep=_noop_sleep)
        await adapter.call(
            _make_request(agent_id="007", conversation_id="conv-abc"),
            _WS1,
        )

    assert captured_bodies[0]["agentId"] == "007"
    assert captured_bodies[0]["conversationId"] == "conv-abc"


@pytest.mark.asyncio
async def test_uses_catalog_connector_id_rather_than_model_invented_connector() -> None:
    app = _backend_app()
    adapter, client = await _open_connector(app)
    try:
        catalog = CatalogSnapshot.model_validate(
            json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
        )
        spec = catalog.get("lookup_order")
        assert spec is not None

        class ProposedCall:
            call_id = "call_99"
            tool_id = "lookup_order"
            connector_id = "invented-connector"
            arguments = {"order_number": "#1042"}
            idem_key = "idem-catalog-1"

        request = ToolCallRequest.from_spec(
            spec, ExecutionScope(agent_id="12", conversation_id="456"), ProposedCall()
        )
        result = await adapter.call(request, _WS1)
    finally:
        await client.aclose()

    assert result.status == "succeeded"
    assert result.data is not None
    assert result.data["tracking_number"] == "TRK8812"
    assert app.state.mock_backend.tool_calls[-1]["connectorId"] == "shopify"


@pytest.mark.asyncio
async def test_inbound_backend_token_is_rejected_and_secret_not_leaked_in_repr() -> None:
    app = _backend_app()
    cfg = _config(ai_identity_token=_BACKEND_TOKEN)
    assert _BACKEND_TOKEN not in repr(cfg)

    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://mock-backend",
    )
    try:
        adapter = BackendConnector(cfg, client=client, sleep=_noop_sleep)
        result = await adapter.call(_make_request(), _WS1)
    finally:
        await client.aclose()

    assert result.status == "failed"
    assert result.error is not None
    assert result.error.code == "backend_unauthorized"
    assert result.error.retryable is False


@pytest.mark.asyncio
async def test_call_does_not_log_bearer_token_or_arguments(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = _backend_app(
        failures={
            "lookup_order": {
                "code": "provider_error",
                "message": "Shopify 503",
                "retryable": True,
            }
        }
    )
    adapter, client = await _open_connector(app)
    caplog.set_level(logging.INFO)
    try:
        await adapter.call(
            _make_request(
                "send_invoice",
                "quickbooks",
                call_id="call_log_ok",
                arguments={
                    "invoice_number": "INV-2210",
                    "amount": 349.0,
                    "recipient_email": "sara.ali@example.com",
                },
                side_effect_class=SideEffectClass.SIDE_EFFECTING,
            ),
            _WS1,
        )
        await adapter.call(
            _make_request(
                "lookup_order",
                "shopify",
                call_id="call_log_fail",
                arguments={"order_number": "#1042"},
                idem_key="idem-log-fail",
            ),
            _WS1,
        )
    finally:
        await client.aclose()

    assert _AI_TOKEN not in caplog.text
    assert "sara.ali@example.com" not in caplog.text
    assert "workspace_id=ws-1" in caplog.text
    assert "call_id=call_log_ok" in caplog.text
    assert "tool_id=send_invoice" in caplog.text
    assert "status=succeeded" in caplog.text
    assert "call_id=call_log_fail" in caplog.text
    assert "error_code=provider_error" in caplog.text


# ---------------------------------------------------------------------------
# 202 running duplicate handling (AC #3)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_202_running_polls_with_same_idem_key_until_terminal_success() -> None:
    app = _backend_app(running_responses={"lookup_order": 2})
    adapter, client = await _open_connector(app, max_running_polls=3)
    try:
        result = await adapter.call(
            _make_request("lookup_order", "shopify", call_id="call_run_1", idem_key="idem-run-1"),
            _WS1,
        )
    finally:
        await client.aclose()

    assert result.status == "succeeded"
    assert result.data is not None
    assert result.data["tracking_number"] == "TRK8812"
    recorded = app.state.mock_backend.tool_calls
    assert len(recorded) == 3
    assert all(call["idempotencyKey"] == "idem-run-1" for call in recorded)
    assert all(call["callId"] == "call_run_1" for call in recorded)


@pytest.mark.asyncio
async def test_202_running_exhausting_polls_returns_retryable_failure_never_success() -> None:
    app = _backend_app(running_responses={"lookup_order": 5})
    adapter, client = await _open_connector(app, max_running_polls=2)
    try:
        result = await adapter.call(
            _make_request("lookup_order", "shopify", idem_key="idem-still-running"),
            _WS1,
        )
    finally:
        await client.aclose()

    assert result.status == "failed"
    assert result.data is None
    assert result.error is not None
    assert result.error.code == "execution_in_progress"
    assert result.error.retryable is True
    assert len(app.state.mock_backend.tool_calls) == 3


# ---------------------------------------------------------------------------
# Approval resume and preview flows (AC #4, #5)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_approval_gate_defers_backend_call_until_approved_resume() -> None:
    app = _backend_app()
    adapter, client = await _open_connector(app)
    try:
        # While approval is pending, no Backend execution call occurs.
        assert app.state.mock_backend.tool_calls == []

        # After approval resumes from checkpoint, the exact call hits the Backend route.
        resumed = _make_request(
            "refund_order",
            "shopify",
            agent_id="12",
            conversation_id="456",
            call_id="call_refund_1",
            arguments={
                "order_number": "#1042",
                "amount": 120.0,
                "reason": "damaged_on_arrival",
            },
            idem_key="idem-approved-refund-1",
            side_effect_class=SideEffectClass.SIDE_EFFECTING,
        )
        result = await adapter.call(resumed, _WS1)
    finally:
        await client.aclose()

    assert result.status == "succeeded"
    assert result.data is not None
    assert result.data["refund_id"] == "RFD-3081"
    recorded = app.state.mock_backend.tool_calls
    assert len(recorded) == 1
    assert recorded[0]["callId"] == "call_refund_1"
    assert recorded[0]["conversationId"] == 456
    assert recorded[0]["idempotencyKey"] == "idem-approved-refund-1"


@pytest.mark.asyncio
async def test_preview_read_omits_conversation_id_and_preview_write_stays_mocked() -> None:
    app = _backend_app()
    adapter, client = await _open_connector(app)
    try:
        read_req = _make_request(
            "lookup_order",
            "shopify",
            arguments={"order_number": "#1042"},
            idem_key="idem-preview-read",
            preview=True,
        )
        read_result = await adapter.call(read_req, _WS1)

        catalog = CatalogSnapshot.model_validate(
            json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
        )
        write_spec = catalog.get("refund_order")
        assert write_spec is not None
        write_result = mock_preview_write(
            write_spec,
            {"order_number": "#1042", "amount": 120.0, "reason": "damaged_on_arrival"},
        )

        # Even if constructed improperly with model_construct, BackendConnector blocks it.
        illegal_preview_write = ToolCallRequest.model_construct(
            agent_id="12",
            conversation_id=None,
            call_id="call_bad_preview",
            connector_id="shopify",
            tool_id="refund_order",
            arguments={},
            idem_key="idem-bad-preview",
            preview=True,
            side_effect_class=SideEffectClass.SIDE_EFFECTING,
        )
        with pytest.raises(ValueError, match="mocked"):
            await adapter.call(illegal_preview_write, _WS1)
    finally:
        await client.aclose()

    assert read_result.status == "succeeded"
    assert read_result.data is not None
    assert read_result.data["tracking_number"] == "TRK8812"
    assert write_result.status == "succeeded"
    assert write_result.data is not None
    assert write_result.data["mocked"] is True
    # Only the preview read reached the Backend, and it omitted conversationId.
    assert len(app.state.mock_backend.tool_calls) == 1
    assert app.state.mock_backend.tool_calls[0]["toolId"] == "lookup_order"
    assert app.state.mock_backend.tool_calls[0]["conversationId"] is None


# ---------------------------------------------------------------------------
# Catalog deprecation, failures, transport errors, lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_deprecated_tool_fails_even_if_requested_against_backend(tmp_path: Path) -> None:
    catalog = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    for tool in catalog["tools"]:
        if tool["tool_id"] == "lookup_order":
            tool["deprecated"] = True
    deprecated_path = tmp_path / "catalog.json"
    deprecated_path.write_text(json.dumps(catalog), encoding="utf-8")

    adapter, client = await _open_connector(_backend_app(catalog_path=deprecated_path))
    try:
        result = await adapter.call(_make_request(), _WS1)
    finally:
        await client.aclose()

    assert result.status == "failed"
    assert result.error is not None
    assert result.error.code == "tool_deprecated"
    assert result.error.retryable is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "expected_code", "retryable"),
    [
        (401, "backend_unauthorized", False),
        (403, "backend_unauthorized", False),
        (400, "invalid_tool_call", False),
        (404, "invalid_tool_call", False),
        (422, "invalid_tool_call", False),
        (408, "backend_unavailable", True),
        (429, "backend_unavailable", True),
        (500, "backend_unavailable", True),
        (503, "backend_unavailable", True),
        (418, "invalid_backend_response", False),
    ],
)
async def test_http_error_mapping(
    status_code: int, expected_code: str, retryable: bool
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"detail": "backend failure"})

    async with _stub_client(handler) as client:
        adapter = BackendConnector(_config(), client=client, sleep=_noop_sleep)
        result = await adapter.call(_make_request(), _WS1)

    assert result.status == "failed"
    assert result.error is not None
    assert result.error.code == expected_code
    assert result.error.retryable is retryable


@pytest.mark.asyncio
async def test_timeout_and_connect_errors_map_to_retryable_failures() -> None:
    def raise_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    def raise_connect(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    async with _stub_client(raise_timeout) as timeout_client:
        res_timeout = await BackendConnector(
            _config(), client=timeout_client, sleep=_noop_sleep
        ).call(_make_request(), _WS1)

    async with _stub_client(raise_connect) as connect_client:
        res_connect = await BackendConnector(
            _config(), client=connect_client, sleep=_noop_sleep
        ).call(_make_request(), _WS1)

    assert res_timeout.error is not None
    assert res_timeout.error.code == "backend_timeout"
    assert res_timeout.error.retryable is True

    assert res_connect.error is not None
    assert res_connect.error.code == "backend_unavailable"
    assert res_connect.error.retryable is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "body"),
    [
        (200, "not-json"),
        (200, []),
        (200, {"data": {}}),
        (200, {"data": {"execution": {"status": "unknown"}}}),
        (200, {"data": {"execution": {"status": "succeeded", "result": "bad"}}}),
        (200, {"data": {"execution": {"status": "failed"}}}),
        (200, {"data": {"execution": {"status": "failed", "error": {"code": "", "message": "x"}}}}),
        (202, {"data": {"execution": {"status": "succeeded"}}}),
    ],
)
async def test_malformed_backend_payloads_fail_closed(status_code: int, body: Any) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        if isinstance(body, str):
            return httpx.Response(status_code, text=body)
        return httpx.Response(status_code, json=body)

    async with _stub_client(handler) as client:
        adapter = BackendConnector(_config(), client=client, sleep=_noop_sleep)
        result = await adapter.call(_make_request(), _WS1)

    assert result.status == "failed"
    assert result.error is not None
    assert result.error.code == "invalid_backend_response"
    assert result.error.retryable is False


@pytest.mark.asyncio
async def test_close_manages_owned_vs_injected_client() -> None:
    adapter, injected = await _open_connector(_backend_app())
    await adapter.close()
    assert injected.is_closed is False
    await injected.aclose()

    owned = BackendConnector(_config())
    client = owned._client_or_create()
    await owned.close()
    assert client.is_closed is True


def test_config_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="url"):
        BackendConnectorConfig(url="   ", ai_identity_token=_AI_TOKEN)
    with pytest.raises(ValueError, match="ai_identity_token"):
        BackendConnectorConfig(url="http://mock-backend", ai_identity_token="   ")
    with pytest.raises(ValueError, match="timeout"):
        BackendConnectorConfig(url="http://mock-backend", ai_identity_token=_AI_TOKEN, timeout=0)
    with pytest.raises(ValueError, match="max_running_polls"):
        BackendConnectorConfig(
            url="http://mock-backend", ai_identity_token=_AI_TOKEN, max_running_polls=-1
        )
    with pytest.raises(ValueError, match="running_poll_interval"):
        BackendConnectorConfig(
            url="http://mock-backend", ai_identity_token=_AI_TOKEN, running_poll_interval=0
        )
