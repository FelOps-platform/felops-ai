"""Unit and mock-backend tests for ``BackendWebhookSender`` (Task 3.10, Contract §9)."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import httpx
import pytest
from mocks.mock_backend.app import MockBackendConfig, create_app

import felops.adapters.connector.webhook as webhook_module
from felops.adapters.connector import BackendConnectorConfig, BackendWebhookSender
from felops.domain.events import EventEnvelope, EventType
from felops.ports.events import EventSender

_AI_TOKEN = "super-secret-ai-token"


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


def _event(
    *,
    event_type: EventType = EventType.JOB_COMPLETED,
    **overrides: Any,
) -> EventEnvelope:
    values: dict[str, Any] = {
        "event_id": "evt-default",
        "seq": 7,
        "ts": datetime(2026, 12, 17, 12, 0, 0, tzinfo=timezone.utc),
        "type": event_type,
        "workspace_id": "3",
        "agent_id": "12",
        "sub_agent_id": "customer_support",
        "conversation_id": "456",
        "job_id": "9f5c2e1a-job",
        "data": {"status": "done"},
    }
    values.update(overrides)
    return EventEnvelope(**values)


def _stub_client(handler: Callable[[httpx.Request], Any]) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://mock-backend",
    )


def _recording_sleep() -> tuple[list[float], Callable[[float], Any]]:
    delays: list[float] = []

    async def _sleep(delay: float) -> None:
        delays.append(delay)

    return delays, _sleep


def test_implements_event_sender_protocol() -> None:
    sender = BackendWebhookSender(_config())
    assert isinstance(sender, EventSender)


@pytest.mark.parametrize("bad_attempts", [0, -1, True, False, 1.5])
def test_rejects_invalid_max_attempts(bad_attempts: Any) -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        BackendWebhookSender(_config(), max_attempts=bad_attempts)


@pytest.mark.parametrize("bad_interval", [-0.1, math.nan, math.inf, -math.inf, True, False])
def test_rejects_invalid_retry_interval(bad_interval: Any) -> None:
    with pytest.raises(ValueError, match="retry_interval"):
        BackendWebhookSender(_config(), retry_interval=bad_interval)


@pytest.mark.parametrize("bad_timeout", [0, -1, 31.0, math.nan, math.inf, True, False])
def test_rejects_invalid_timeout(bad_timeout: Any) -> None:
    with pytest.raises(ValueError, match="timeout"):
        BackendWebhookSender(_config(), timeout=bad_timeout)


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://backend.example/api?env=1",
        "https://backend.example/api#frag",
    ],
)
def test_backend_connector_config_rejects_query_or_fragment(bad_url: str) -> None:
    with pytest.raises(ValueError, match="query parameters or fragments"):
        BackendConnectorConfig(url=bad_url, ai_identity_token=_AI_TOKEN)


def test_default_attempt_timeout_matches_three_second_cap() -> None:
    assert BackendWebhookSender(_config(timeout=10.0))._attempt_timeout == 3.0
    assert BackendWebhookSender(_config(timeout=1.5))._attempt_timeout == 1.5
    assert BackendWebhookSender(_config(timeout=10.0), timeout=0.5)._attempt_timeout == 0.5
    assert BackendWebhookSender(_config(timeout=10.0), timeout=30.0)._attempt_timeout == 30.0


@pytest.mark.asyncio
async def test_posts_contract_payload_with_bearer_token_and_accepts_202() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(202, json={"received": True, "duplicate": False})

    event = _event(
        event_type=EventType.APPROVAL_REQUIRED,
        data={
            "approval_id": "apr_501",
            "action": "send_invoice",
            "integration": "quickbooks",
            "params": {"customerId": "cus_123"},
            "params_hash": "sha256:abc",
            "effect_summary": "Invoice",
            "expires_at": "2026-12-18T12:00:00Z",
        },
    )
    async with _stub_client(handler) as http_client:
        sender = BackendWebhookSender(_config(), client=http_client)
        assert await sender.send(event) is True

    assert len(captured) == 1
    request = captured[0]
    assert request.method == "POST"
    assert request.url.path == "/webhooks/ai"
    assert request.headers["Authorization"] == f"Bearer {_AI_TOKEN}"
    assert request.headers["Accept"] == "application/json"
    assert request.headers["Content-Type"].startswith("application/json")

    payload = json.loads(request.content)
    assert payload == {
        "event_id": "evt-default",
        "seq": 7,
        "ts": "2026-12-17T12:00:00Z",
        "type": "approval.required",
        "workspace_id": 3,
        "agent_id": 12,
        "sub_agent_id": "customer_support",
        "conversation_id": 456,
        "job_id": "9f5c2e1a-job",
        "data": event.data,
    }


@pytest.mark.asyncio
async def test_invalid_event_type_raises_before_sending() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(202)

    async with _stub_client(handler) as http_client:
        sender = BackendWebhookSender(_config(), client=http_client)
        with pytest.raises(ValueError, match="not a webhook event"):
            await sender.send(_event(event_type=EventType.MESSAGE_FINAL, data={"text": "hi"}))
    assert calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [408, 429, 500, 503])
async def test_retryable_statuses_retry_with_exponential_backoff_then_succeed(
    status_code: int,
) -> None:
    attempts = 0
    delays, sleep = _recording_sleep()

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(status_code, json={"detail": "temporary"})
        return httpx.Response(202, json={"received": True, "duplicate": False})

    async with _stub_client(handler) as http_client:
        sender = BackendWebhookSender(
            _config(),
            client=http_client,
            sleep=sleep,
            max_attempts=3,
            retry_interval=0.1,
        )
        assert await sender.send(_event()) is True

    assert attempts == 3
    assert delays == [0.1, 0.2]


@pytest.mark.asyncio
async def test_retryable_statuses_return_false_after_exhausting_attempts() -> None:
    attempts = 0
    delays, sleep = _recording_sleep()

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, json={"detail": "down"})

    async with _stub_client(handler) as http_client:
        sender = BackendWebhookSender(
            _config(),
            client=http_client,
            sleep=sleep,
            max_attempts=3,
            retry_interval=0.1,
        )
        assert await sender.send(_event()) is False

    assert attempts == 3
    assert delays == [0.1, 0.2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retry_after", "expected_delay"),
    [
        ("1", 1.0),
        ("30", 5.0),
        ("Wed, 21 Oct 2026 07:28:00 GMT", 0.25),
        ("invalid", 0.25),
        ("-2", 0.25),
    ],
)
async def test_429_honors_bounded_retry_after_and_falls_back_to_backoff(
    retry_after: str,
    expected_delay: float,
) -> None:
    attempts = 0
    delays, sleep = _recording_sleep()

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": retry_after})
        return httpx.Response(202, json={"received": True, "duplicate": False})

    async with _stub_client(handler) as http_client:
        sender = BackendWebhookSender(
            _config(),
            client=http_client,
            sleep=sleep,
            max_attempts=2,
            retry_interval=0.25,
        )
        assert await sender.send(_event()) is True

    assert attempts == 2
    assert delays == [expected_delay]


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
async def test_non_retryable_http_errors_fail_immediately(status_code: int) -> None:
    attempts = 0
    delays, sleep = _recording_sleep()

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status_code, json={"detail": "nope"})

    async with _stub_client(handler) as http_client:
        sender = BackendWebhookSender(
            _config(),
            client=http_client,
            sleep=sleep,
            max_attempts=3,
            retry_interval=0.1,
        )
        assert await sender.send(_event()) is False

    assert attempts == 1
    assert delays == []


@pytest.mark.asyncio
async def test_transport_errors_retry_then_return_false() -> None:
    attempts = 0
    delays, sleep = _recording_sleep()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("connection refused", request=request)

    async with _stub_client(handler) as http_client:
        sender = BackendWebhookSender(
            _config(),
            client=http_client,
            sleep=sleep,
            max_attempts=3,
            retry_interval=0.25,
        )
        assert await sender.send(_event()) is False

    assert attempts == 3
    assert delays == [0.25, 0.5]


@pytest.mark.asyncio
async def test_per_attempt_timeout_retries_and_returns_false() -> None:
    attempts = 0
    delays, sleep = _recording_sleep()

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(5)
        return httpx.Response(202)

    async with _stub_client(handler) as http_client:
        sender = BackendWebhookSender(
            _config(),
            client=http_client,
            sleep=sleep,
            timeout=0.01,
            max_attempts=2,
            retry_interval=0.1,
        )
        assert await sender.send(_event()) is False

    assert attempts == 2
    assert delays == [0.1]


@pytest.mark.asyncio
async def test_cancellation_propagates_cleanly() -> None:
    started = asyncio.Event()

    async def handler(_request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(10)
        return httpx.Response(202)

    async with _stub_client(handler) as http_client:
        sender = BackendWebhookSender(_config(), client=http_client, timeout=10)
        task = asyncio.create_task(sender.send(_event()))
        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_success_and_failure_logs_are_sanitized(
    caplog: pytest.LogCaptureFixture,
) -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(202) if attempts == 1 else httpx.Response(500)

    event = _event(
        event_type=EventType.APPROVAL_REQUIRED,
        data={
            "approval_id": "apr_secret",
            "params": {"card": "4111-secret-card-number"},
        },
    )
    with caplog.at_level(logging.INFO, logger="felops.adapters.connector.webhook"):
        async with _stub_client(handler) as http_client:
            sender = BackendWebhookSender(
                _config(),
                client=http_client,
                max_attempts=1,
            )
            assert await sender.send(event) is True
            assert await sender.send(event) is False

    assert "backend webhook sent" in caplog.text
    assert "backend webhook failed" in caplog.text
    assert "evt-default" in caplog.text
    assert "approval.required" in caplog.text
    assert _AI_TOKEN not in caplog.text
    assert "4111-secret-card-number" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "level"),
    [(401, logging.ERROR), (403, logging.ERROR), (400, logging.WARNING)],
)
async def test_auth_errors_log_at_error_and_other_client_errors_at_warning(
    status_code: int,
    level: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"detail": "no"})

    with caplog.at_level(logging.WARNING, logger="felops.adapters.connector.webhook"):
        async with _stub_client(handler) as http_client:
            sender = BackendWebhookSender(_config(), client=http_client)
            assert await sender.send(_event()) is False

    records = [
        record
        for record in caplog.records
        if record.name == "felops.adapters.connector.webhook"
    ]
    assert [record.levelno for record in records] == [level]


@pytest.mark.asyncio
async def test_owned_client_is_created_lazily_and_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[httpx.AsyncClient] = []
    real_client = httpx.AsyncClient

    def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs.setdefault("transport", httpx.MockTransport(lambda _r: httpx.Response(202)))
        client = real_client(*args, **kwargs)
        created.append(client)
        return client

    monkeypatch.setattr(webhook_module.httpx, "AsyncClient", _factory)
    sender = BackendWebhookSender(_config())
    assert created == []
    assert await sender.send(_event()) is True
    assert len(created) == 1
    assert created[0].is_closed is False

    await sender.close()
    assert created[0].is_closed is True
    assert sender._client is None


@pytest.mark.asyncio
async def test_injected_client_is_not_closed_by_sender() -> None:
    async with _stub_client(lambda _r: httpx.Response(202)) as http_client:
        sender = BackendWebhookSender(_config(), client=http_client)
        await sender.close()
        assert http_client.is_closed is False


@pytest.mark.asyncio
async def test_mock_backend_sink_receives_and_deduplicates_webhook() -> None:
    mock_app = create_app(MockBackendConfig(ai_identity_token=_AI_TOKEN))
    transport = httpx.ASGITransport(app=mock_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://mock-backend") as client:
        sender = BackendWebhookSender(_config(url="http://mock-backend"), client=client)
        event = _event(
            event_type=EventType.APPROVAL_REQUIRED,
            data={
                "approval_id": "apr_501",
                "action": "send_invoice",
                "integration": "quickbooks",
                "params": {"customerId": "cus_123", "amount": 250},
                "params_hash": "sha256:7b1e",
                "effect_summary": "Invoice of 250 will be sent.",
                "expires_at": "2026-12-18T12:00:00Z",
            },
        )
        assert await sender.send(event) is True
        assert await sender.send(event) is True

    received = mock_app.state.mock_backend.list_webhooks(None)
    assert len(received) == 1
    stored = received[0]
    assert stored["event_id"] == "evt-default"
    assert stored["seq"] == 7
    assert stored["type"] == "approval.required"
    assert stored["workspace_id"] == 3
    assert stored["agent_id"] == 12
    assert stored["sub_agent_id"] == "customer_support"
    assert stored["conversation_id"] == 456
    assert stored["job_id"] == "9f5c2e1a-job"
    assert stored["data"] == event.data


@pytest.mark.asyncio
async def test_mock_backend_sink_rejects_wrong_token_fail_soft() -> None:
    mock_app = create_app(MockBackendConfig(ai_identity_token=_AI_TOKEN))
    transport = httpx.ASGITransport(app=mock_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://mock-backend") as client:
        sender = BackendWebhookSender(
            _config(url="http://mock-backend", ai_identity_token="wrong-token"),
            client=client,
        )
        assert await sender.send(_event()) is False
    assert mock_app.state.mock_backend.list_webhooks(None) == []
