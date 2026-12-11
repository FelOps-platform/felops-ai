"""Unit and mock-backend integration tests for ``BackendCatalogClient`` (#142, §4.3, §7)."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from mocks.mock_backend.app import MockBackendConfig, create_app

from felops.adapters.connector import BackendCatalogClient, BackendConnectorConfig
from felops.domain.tools import CatalogSnapshot, SideEffectClass
from felops.ports.tools import CatalogFetchError, CatalogSource

_AI_TOKEN = "test-ai-token"
_REPO_ROOT = Path(__file__).resolve().parents[3]
_CATALOG_PATH = _REPO_ROOT / "fixtures" / "catalog" / "catalog.json"
_SUBAGENTS_DIR = _REPO_ROOT / "config" / "subagents"


def _config(
    url: str = "http://mock-backend",
    *,
    ai_identity_token: str = _AI_TOKEN,
    timeout: float = 10.0,
) -> BackendConnectorConfig:
    return BackendConnectorConfig(
        url=url,
        ai_identity_token=ai_identity_token,
        timeout=timeout,
    )


def _stub_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://mock-backend",
    )


def _full_catalog_payload() -> dict[str, Any]:
    return {
        "tools": [
            {
                "tool_id": "lookup_order",
                "connector_id": "shopify",
                "description": "Read an order by number.",
                "parameters": {
                    "type": "object",
                    "properties": {"order_number": {"type": "string"}},
                    "required": ["order_number"],
                },
                "result_summary": "Order {order_number} · {status}",
                "effect_summary": None,
                "version": 1,
                "deprecated": False,
            },
            {
                "tool_id": "refund_order",
                "connector_id": "shopify",
                "description": "Refund an order.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_number": {"type": "string"},
                        "amount": {"type": "number"},
                    },
                    "required": ["order_number", "amount"],
                },
                "result_summary": "Refund {refund_id}",
                "effect_summary": "Refund AED {amount} on order {order_number}",
                "version": 2,
                "deprecated": False,
            },
        ]
    }


def _recording_sleep() -> tuple[list[float], Callable[[float], Any]]:
    delays: list[float] = []

    async def _sleep(delay: float) -> None:
        delays.append(delay)

    return delays, _sleep


# ---------------------------------------------------------------------------
# Protocol conformance & constructor validation
# ---------------------------------------------------------------------------


def test_implements_catalog_source_protocol() -> None:
    client = BackendCatalogClient(_config())
    assert isinstance(client, CatalogSource)


@pytest.mark.parametrize("bad_attempts", [0, -1, True, False, 1.5])
def test_rejects_invalid_max_attempts(bad_attempts: Any) -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        BackendCatalogClient(_config(), max_attempts=bad_attempts)


@pytest.mark.parametrize("bad_interval", [-0.1, math.nan, math.inf, -math.inf, True, False])
def test_rejects_invalid_retry_interval(bad_interval: Any) -> None:
    with pytest.raises(ValueError, match="retry_interval"):
        BackendCatalogClient(_config(), retry_interval=bad_interval)


# ---------------------------------------------------------------------------
# MockTransport request/response, retry & error mapping tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetches_full_catalog_with_expected_query_and_bearer_header() -> None:
    captured: list[httpx.Request] = []
    payload = _full_catalog_payload()

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=payload)

    async with _stub_client(handler) as http_client:
        adapter = BackendCatalogClient(_config(), client=http_client)
        snapshot = await adapter.fetch_catalog()

    assert isinstance(snapshot, CatalogSnapshot)
    assert len(captured) == 1
    req = captured[0]
    assert req.method == "GET"
    assert req.url.path == "/catalog"
    assert req.url.params["full"] == "true"
    assert req.headers["Authorization"] == f"Bearer {_AI_TOKEN}"
    assert req.headers["Accept"] == "application/json"

    assert len(snapshot.tools) == 2
    lookup = snapshot.get("lookup_order")
    refund = snapshot.get("refund_order")
    assert lookup is not None
    assert lookup.connector_id == "shopify"
    assert lookup.description == "Read an order by number."
    assert lookup.parameters["required"] == ["order_number"]
    assert lookup.result_summary == "Order {order_number} · {status}"
    assert lookup.effect_summary is None
    assert lookup.side_effect_class is SideEffectClass.READ_ONLY
    assert lookup.version == 1
    assert lookup.deprecated is False

    assert refund is not None
    assert refund.effect_summary == "Refund AED {amount} on order {order_number}"
    assert refund.side_effect_class is SideEffectClass.SIDE_EFFECTING
    assert refund.version == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 403])
async def test_auth_errors_fail_immediately_without_retry(status_code: int) -> None:
    attempts = 0
    delays, sleep = _recording_sleep()

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status_code, json={"detail": "unauthorized"})

    async with _stub_client(handler) as http_client:
        adapter = BackendCatalogClient(
            _config(), client=http_client, sleep=sleep, max_attempts=3, retry_interval=0.1
        )
        with pytest.raises(CatalogFetchError) as exc_info:
            await adapter.fetch_catalog()

    assert attempts == 1
    assert delays == []
    assert exc_info.value.retryable is False
    assert exc_info.value.status_code == status_code
    assert "AI identity token" in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 404, 422])
async def test_client_http_errors_fail_immediately_without_retry(status_code: int) -> None:
    attempts = 0
    delays, sleep = _recording_sleep()

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status_code, json={"detail": "bad request"})

    async with _stub_client(handler) as http_client:
        adapter = BackendCatalogClient(
            _config(), client=http_client, sleep=sleep, max_attempts=3, retry_interval=0.1
        )
        with pytest.raises(CatalogFetchError) as exc_info:
            await adapter.fetch_catalog()

    assert attempts == 1
    assert delays == []
    assert exc_info.value.retryable is False
    assert exc_info.value.status_code == status_code


@pytest.mark.asyncio
@pytest.mark.parametrize("transient_status", [408, 429, 500, 503])
async def test_transient_http_status_retries_and_succeeds(transient_status: int) -> None:
    attempts = 0
    delays, sleep = _recording_sleep()

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(transient_status, json={"detail": "temporary outage"})
        return httpx.Response(200, json=_full_catalog_payload())

    async with _stub_client(handler) as http_client:
        adapter = BackendCatalogClient(
            _config(), client=http_client, sleep=sleep, max_attempts=3, retry_interval=0.2
        )
        snapshot = await adapter.fetch_catalog()

    assert attempts == 3
    assert delays == [0.2, 0.2]
    assert len(snapshot.tools) == 2


@pytest.mark.asyncio
async def test_503_exhausts_retries_and_raises_retryable_error() -> None:
    attempts = 0
    delays, sleep = _recording_sleep()

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, json={"detail": "unavailable"})

    async with _stub_client(handler) as http_client:
        adapter = BackendCatalogClient(
            _config(), client=http_client, sleep=sleep, max_attempts=3, retry_interval=0.05
        )
        with pytest.raises(CatalogFetchError) as exc_info:
            await adapter.fetch_catalog()

    assert attempts == 3
    assert delays == [0.05, 0.05]
    assert exc_info.value.retryable is True
    assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_timeout_retries_then_succeeds_and_raises_when_exhausted() -> None:
    attempts = 0
    delays, sleep = _recording_sleep()

    def flaky_timeout(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json=_full_catalog_payload())

    async with _stub_client(flaky_timeout) as http_client:
        adapter = BackendCatalogClient(
            _config(), client=http_client, sleep=sleep, max_attempts=3, retry_interval=0.1
        )
        snapshot = await adapter.fetch_catalog()

    assert attempts == 2
    assert delays == [0.1]
    assert len(snapshot.tools) == 2

    exhausted_attempts = 0
    exhausted_delays, exhausted_sleep = _recording_sleep()

    def always_timeout(request: httpx.Request) -> httpx.Response:
        nonlocal exhausted_attempts
        exhausted_attempts += 1
        raise httpx.ReadTimeout("timed out", request=request)

    async with _stub_client(always_timeout) as http_client:
        adapter = BackendCatalogClient(
            _config(),
            client=http_client,
            sleep=exhausted_sleep,
            max_attempts=2,
            retry_interval=0.1,
        )
        with pytest.raises(CatalogFetchError) as exc_info:
            await adapter.fetch_catalog()

    assert exhausted_attempts == 2
    assert exhausted_delays == [0.1]
    assert exc_info.value.retryable is True
    assert exc_info.value.status_code is None
    assert "timed out" in str(exc_info.value).lower()


@pytest.mark.asyncio
async def test_http_transport_error_retries_and_raises_retryable_when_exhausted() -> None:
    attempts = 0
    delays, sleep = _recording_sleep()

    def always_connect_error(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("connection refused", request=request)

    async with _stub_client(always_connect_error) as http_client:
        adapter = BackendCatalogClient(
            _config(), client=http_client, sleep=sleep, max_attempts=2, retry_interval=0.05
        )
        with pytest.raises(CatalogFetchError) as exc_info:
            await adapter.fetch_catalog()

    assert attempts == 2
    assert delays == [0.05]
    assert exc_info.value.retryable is True
    assert exc_info.value.status_code is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        "not-valid-json",
        [],
        {"unexpected": "shape"},
        {"tools": []},
        {
            # Summary payload as returned by GET /catalog?full=false (missing required fields).
            "tools": [
                {
                    "tool_id": "lookup_order",
                    "connector_id": "shopify",
                    "version": 1,
                    "deprecated": False,
                }
            ]
        },
    ],
)
async def test_malformed_and_summary_payloads_fail_closed_without_retry(body: Any) -> None:
    attempts = 0
    delays, sleep = _recording_sleep()

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if isinstance(body, str):
            return httpx.Response(200, text=body)
        return httpx.Response(200, json=body)

    async with _stub_client(handler) as http_client:
        adapter = BackendCatalogClient(
            _config(), client=http_client, sleep=sleep, max_attempts=3, retry_interval=0.1
        )
        with pytest.raises(CatalogFetchError) as exc_info:
            await adapter.fetch_catalog()

    assert attempts == 1
    assert delays == []
    assert exc_info.value.retryable is False
    assert exc_info.value.status_code == 200


@pytest.mark.asyncio
async def test_close_and_aclose_manage_owned_vs_injected_client() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_full_catalog_payload())

    injected = _stub_client(handler)
    adapter = BackendCatalogClient(_config(), client=injected)
    await adapter.close()
    assert injected.is_closed is False
    await adapter.aclose()
    assert injected.is_closed is False
    await injected.aclose()

    owned = BackendCatalogClient(_config())
    created = owned._client_or_create()
    await owned.close()
    assert created.is_closed is True

    owned_two = BackendCatalogClient(_config())
    created_two = owned_two._client_or_create()
    await owned_two.aclose()
    assert created_two.is_closed is True


@pytest.mark.asyncio
async def test_owned_client_timeout_caps_within_startup_budget(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("INFO", logger="felops.adapters.connector.catalog"):
        capped_adapter = BackendCatalogClient(_config(timeout=10.0))
    assert "capping attempt timeout from 10.0s to 3.0s" in caplog.text
    capped_client = capped_adapter._client_or_create()
    try:
        assert capped_client.timeout.connect is not None
        assert capped_client.timeout.read is not None
        assert capped_client.timeout.connect <= 3.0
        assert capped_client.timeout.read <= 3.0
    finally:
        await capped_adapter.close()

    short_adapter = BackendCatalogClient(_config(timeout=1.5))
    short_client = short_adapter._client_or_create()
    try:
        assert short_client.timeout.connect == 1.5
        assert short_client.timeout.read == 1.5
    finally:
        await short_adapter.close()


@pytest.mark.asyncio
async def test_logs_and_errors_never_leak_token_or_payload_bodies(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_token = "super-secret-ai-token-999"
    secret_body_marker = "TOP_SECRET_TOOL_PAYLOAD_MARKER"

    def ok_handler(_request: httpx.Request) -> httpx.Response:
        payload = _full_catalog_payload()
        payload["tools"][0]["description"] = secret_body_marker
        return httpx.Response(200, json=payload)

    def bad_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"tools": [{"tool_id": secret_body_marker, "connector_id": "shopify"}]},
        )

    def auth_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"{secret_body_marker} {secret_token}")

    caplog.set_level(logging.INFO)
    cfg = _config(ai_identity_token=secret_token)

    async with _stub_client(ok_handler) as ok_client:
        await BackendCatalogClient(cfg, client=ok_client).fetch_catalog()

    async with _stub_client(bad_handler) as bad_client:
        with pytest.raises(CatalogFetchError) as bad_exc:
            await BackendCatalogClient(cfg, client=bad_client).fetch_catalog()

    async with _stub_client(auth_handler) as auth_client:
        with pytest.raises(CatalogFetchError) as auth_exc:
            await BackendCatalogClient(cfg, client=auth_client).fetch_catalog()

    assert secret_token not in caplog.text
    assert secret_body_marker not in caplog.text
    assert secret_token not in str(bad_exc.value)
    assert secret_body_marker not in str(bad_exc.value)
    assert secret_token not in str(auth_exc.value)
    assert secret_body_marker not in str(auth_exc.value)
    assert "status_code=200" in caplog.text
    assert "tool_count=2" in caplog.text
    assert "attempts=1" in caplog.text
    assert "elapsed_ms=" in caplog.text


# ---------------------------------------------------------------------------
# Live mock_backend ASGI integration tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_mock_backend_fetches_full_catalog_covering_all_subagent_manifests() -> None:
    app = create_app(MockBackendConfig(ai_identity_token=_AI_TOKEN))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://mock-backend",
    ) as http_client:
        adapter = BackendCatalogClient(_config(), client=http_client)
        snapshot = await adapter.fetch_catalog()

    expected_fixture = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    assert len(snapshot.tools) == len(expected_fixture["tools"]) == 6

    manifest_files = sorted(_SUBAGENTS_DIR.glob("*.json"))
    assert manifest_files, "expected at least one subagent manifest in config/subagents/"
    for manifest_path in manifest_files:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for tool_id in manifest["predefined_tool_ids"]:
            spec = snapshot.get(tool_id)
            assert spec is not None, f"predefined tool {tool_id!r} missing from backend catalog"
            assert spec.deprecated is False, f"predefined tool {tool_id!r} is deprecated"


@pytest.mark.asyncio
async def test_live_mock_backend_rejects_wrong_ai_identity_token() -> None:
    app = create_app(MockBackendConfig(ai_identity_token=_AI_TOKEN))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://mock-backend",
    ) as http_client:
        adapter = BackendCatalogClient(
            _config(ai_identity_token="wrong-token"),
            client=http_client,
            max_attempts=3,
        )
        with pytest.raises(CatalogFetchError) as exc_info:
            await adapter.fetch_catalog()

    assert exc_info.value.retryable is False
    assert exc_info.value.status_code == 401
