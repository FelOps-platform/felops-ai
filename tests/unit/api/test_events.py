"""HTTP tests for the conversation events SSE endpoint."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient, Response

from felops.api.main import app
from felops.domain.job import JobStatus
from felops.services.event_bus import EventBus

_EVENT_URL = "/workspaces/{workspace_id}/conversations/{conversation_id}/events"
_MESSAGE_URL = "/workspaces/{workspace_id}/conversations/{conversation_id}/messages"


@pytest_asyncio.fixture
async def client(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[AsyncClient]:
    monkeypatch.setenv("BACKEND_IDENTITY_TOKEN", "test-backend-token")
    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as async_client:
            yield async_client


def _event_url(workspace_id: str = "ws-1", conversation_id: str = "conv-1") -> str:
    return _EVENT_URL.format(
        workspace_id=workspace_id,
        conversation_id=conversation_id,
    )


def _message_url(workspace_id: str = "ws-1", conversation_id: str = "conv-1") -> str:
    return _MESSAGE_URL.format(
        workspace_id=workspace_id,
        conversation_id=conversation_id,
    )


def _auth_headers(token: str = "test-backend-token") -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _message_headers(idempotency_key: str) -> dict[str, str]:
    return {
        **_auth_headers(),
        "Idempotency-Key": idempotency_key,
    }


def _valid_payload(channel: str = "widget") -> dict[str, Any]:
    return {
        "agent_id": "agent-1",
        "channel": channel,
        "sender": {"id": "cus_123", "name": "Sara Ali"},
        "content": "Where is my order?",
        "locale": "en",
        "agent_config": {
            "name": "Customer Experience",
            "instructions": {
                "role": "Help customers.",
                "language_constraints": "",
                "response_format": "",
            },
            "tools": [],
        },
    }


async def _parse_sse_events(response: Response) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    async for line in response.aiter_lines():
        if line.startswith("id: "):
            current["id"] = line[4:]
        elif line.startswith("event: "):
            current["event"] = line[7:]
        elif line.startswith("data: "):
            current["data"] = json.loads(line[6:])
            events.append(current)
            is_final = current["event"] == "message.final"
            current = {}
            if is_final:
                break
    return events


async def _consume_sse(
    client: AsyncClient,
    url: str,
    headers: dict[str, str],
) -> tuple[int, str, list[dict[str, Any]]]:
    async with client.stream("GET", url, headers=headers) as response:
        status_code = response.status_code
        media_type = response.headers.get("content-type", "").split(";", maxsplit=1)[0]
        events = await _parse_sse_events(response)
    return status_code, media_type, events


async def _wait_for_subscribers(
    event_bus: EventBus,
    key: tuple[str, str],
    count: int = 1,
) -> None:
    for _ in range(200):
        if len(event_bus._subscribers.get(key, ())) >= count:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"Expected {count} SSE subscriber(s) for {key!r}.")


async def _wait_for_job(workspace_id: str, job_id: str) -> None:
    service = app.state.container.message_service
    for _ in range(200):
        job = service.get_job(workspace_id, job_id)
        if job is not None and job.status is JobStatus.DONE:
            return
        if job is not None and job.status is JobStatus.FAILED:
            raise AssertionError(f"Job {job_id} failed: {job.error}")
        await asyncio.sleep(0.01)
    raise AssertionError(f"Job {job_id} did not complete.")


async def _post_turn(
    client: AsyncClient,
    *,
    workspace_id: str,
    conversation_id: str,
    idempotency_key: str,
    channel: str = "widget",
) -> str:
    response = await client.post(
        _message_url(workspace_id, conversation_id),
        headers=_message_headers(idempotency_key),
        json=_valid_payload(channel),
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    await _wait_for_job(workspace_id, job_id)
    return job_id


async def _run_live_turn(
    client: AsyncClient,
    *,
    channel: str,
    idempotency_key: str,
) -> list[dict[str, Any]]:
    workspace_id, conversation_id = "ws-1", "conv-1"
    event_bus = app.state.container.event_bus
    key = (workspace_id, conversation_id)
    stream_task = asyncio.create_task(
        _consume_sse(client, _event_url(workspace_id, conversation_id), _auth_headers())
    )
    await _wait_for_subscribers(event_bus, key)

    await _post_turn(
        client,
        workspace_id=workspace_id,
        conversation_id=conversation_id,
        idempotency_key=idempotency_key,
        channel=channel,
    )
    assert event_bus._subscribers.get(key)
    await event_bus.close()
    status_code, media_type, events = await stream_task

    assert status_code == 200
    assert media_type == "text/event-stream"
    return events


@pytest.mark.parametrize(
    ("headers", "expected_status"),
    [
        ({}, 401),
        (_auth_headers("wrong-token"), 401),
    ],
)
@pytest.mark.asyncio
async def test_events_requires_auth(
    client: AsyncClient,
    headers: dict[str, str],
    expected_status: int,
) -> None:
    async with client.stream("GET", _event_url(), headers=headers) as response:
        assert response.status_code == expected_status


@pytest.mark.parametrize(
    ("url", "headers", "expected_status"),
    [
        ("/workspaces/%20%20/conversations/conv-1/events", _auth_headers(), 400),
        ("/workspaces/ws%3A1/conversations/conv-1/events", _auth_headers(), 400),
        ("/workspaces/ws-1/conversations/%20%20/events", _auth_headers(), 400),
        (
            _event_url(conversation_id="c" * 256),
            _auth_headers(),
            422,
        ),
        (_event_url(), {**_auth_headers(), "Last-Event-ID": "abc"}, 400),
        (_event_url(), {**_auth_headers(), "Last-Event-ID": "-1"}, 400),
        (_event_url(), {**_auth_headers(), "Last-Event-ID": "+1"}, 400),
        (_event_url(), {**_auth_headers(), "Last-Event-ID": "  "}, 400),
    ],
)
@pytest.mark.asyncio
async def test_events_validates_path_and_last_event_id(
    client: AsyncClient,
    url: str,
    headers: dict[str, str],
    expected_status: int,
) -> None:
    async with client.stream("GET", url, headers=headers) as response:
        assert response.status_code == expected_status


@pytest.mark.asyncio
async def test_widget_live_sse_stream_emits_deltas_then_final(client: AsyncClient) -> None:
    events = await _run_live_turn(
        client,
        channel="widget",
        idempotency_key="events-widget",
    )

    delta_events = [event for event in events if event["event"] == "message.delta"]
    final_events = [event for event in events if event["event"] == "message.final"]
    assert delta_events
    assert len(final_events) == 1
    assert events[-1] is final_events[0]
    assert (
        "".join(event["data"]["data"]["text"] for event in delta_events)
        == (final_events[0]["data"]["data"]["text"])
    )
    expected_keys = {
        "event_id",
        "seq",
        "ts",
        "type",
        "workspace_id",
        "agent_id",
        "sub_agent_id",
        "conversation_id",
        "job_id",
        "data",
    }
    for event in events:
        assert event["id"] == str(event["data"]["seq"])
        assert event["event"] == event["data"]["type"]
        assert set(event["data"]) == expected_keys


@pytest.mark.asyncio
async def test_whatsapp_live_sse_stream_has_no_deltas(client: AsyncClient) -> None:
    events = await _run_live_turn(
        client,
        channel="whatsapp",
        idempotency_key="events-whatsapp",
    )

    assert any(event["event"] == "message.final" for event in events)
    assert not any(event["event"] == "message.delta" for event in events)


@pytest.mark.asyncio
async def test_last_event_id_replays_final_without_deltas(client: AsyncClient) -> None:
    workspace_id, conversation_id = "ws-replay", "conv-replay"
    await _post_turn(
        client,
        workspace_id=workspace_id,
        conversation_id=conversation_id,
        idempotency_key="events-replay",
    )
    event_bus = app.state.container.event_bus
    key = (workspace_id, conversation_id)
    history = list(event_bus._history[key])
    assert any(envelope.type.value == "message.final" for envelope in history)

    replay_specs = [("0", 0)]
    if len(history) > 1:
        replay_specs.append((str(history[0].seq), history[0].seq))

    stream_tasks = [
        asyncio.create_task(
            _consume_sse(
                client,
                _event_url(workspace_id, conversation_id),
                {**_auth_headers(), "Last-Event-ID": last_event_id},
            )
        )
        for last_event_id, _ in replay_specs
    ]
    await _wait_for_subscribers(event_bus, key, len(stream_tasks))
    await event_bus.close()
    responses = await asyncio.gather(*stream_tasks)

    for (_, after_seq), (status_code, media_type, events) in zip(
        replay_specs,
        responses,
        strict=True,
    ):
        assert status_code == 200
        assert media_type == "text/event-stream"
        assert any(event["event"] == "message.final" for event in events)
        assert not any(event["event"] == "message.delta" for event in events)
        assert all(int(event["id"]) > after_seq for event in events)


@pytest.mark.asyncio
async def test_events_are_isolated_by_workspace(client: AsyncClient) -> None:
    workspace_id, conversation_id = "ws-1", "shared-conv"
    other_workspace_id = "ws-2"
    event_bus = app.state.container.event_bus
    key = (workspace_id, conversation_id)
    stream_task = asyncio.create_task(
        _consume_sse(
            client,
            _event_url(workspace_id, conversation_id),
            _auth_headers(),
        )
    )
    await _wait_for_subscribers(event_bus, key)

    await _post_turn(
        client,
        workspace_id=other_workspace_id,
        conversation_id=conversation_id,
        idempotency_key="events-ws-2",
    )
    assert event_bus._subscribers.get(key)
    assert (other_workspace_id, conversation_id) in event_bus._history

    await _post_turn(
        client,
        workspace_id=workspace_id,
        conversation_id=conversation_id,
        idempotency_key="events-ws-1",
    )
    assert event_bus._subscribers.get(key)
    await event_bus.close()
    status_code, media_type, events = await stream_task

    assert status_code == 200
    assert media_type == "text/event-stream"
    assert events
    assert all(event["data"]["workspace_id"] == workspace_id for event in events)
