"""HTTP tests for the conversation events SSE endpoint."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
import uvicorn
from httpx import ASGITransport, AsyncClient, Response
from tests.fakes.llm import StubLLMProvider
from tests.fakes.retriever import FakeRetriever

from felops.api.main import app
from felops.domain.events import EventType
from felops.domain.job import JobStatus
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import build_graph
from felops.ports.llm import LLMChunk
from felops.services.event_bus import EventBus

_EVENT_URL = "/workspaces/{workspace_id}/conversations/{conversation_id}/events"
_MESSAGE_URL = "/workspaces/{workspace_id}/conversations/{conversation_id}/messages"


@pytest.fixture(autouse=True)
def _isolate_database_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.startswith("DATABASE__"):
            monkeypatch.delenv(key, raising=False)


@pytest_asyncio.fixture
async def client(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[AsyncClient]:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "test-backend-token")
    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as async_client:
            yield async_client


@pytest_asyncio.fixture
async def live_server(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "test-backend-token")
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=0,
        log_level="warning",
        lifespan="on",
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    try:
        for _ in range(200):
            if server.started:
                break
            await asyncio.sleep(0.01)
        assert server.started
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}", app
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, 5)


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
        "content": "What is your shipping policy?",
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


async def _wait_for_job_completed_delivery(
    event_bus: EventBus,
    key: tuple[str, str],
    job_id: str,
) -> None:
    for _ in range(200):
        completed = any(
            envelope.type is EventType.JOB_COMPLETED and envelope.job_id == job_id
            for envelope in event_bus._history.get(key, ())
        )
        queues = event_bus._subscribers.get(key, ())
        if completed and all(queue.empty() for queue in queues):
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"job.completed was not delivered for {job_id}.")


async def _next_line(lines: AsyncIterator[str]) -> str:
    return await asyncio.wait_for(anext(lines), 2)


async def _read_frame(lines: AsyncIterator[str]) -> list[str]:
    frame: list[str] = []
    while True:
        line = await _next_line(lines)
        frame.append(line)
        if not line:
            return frame


def _publish_live_event(
    event_bus: EventBus,
    *,
    workspace_id: str = "ws-demo",
    conversation_id: str = "c1",
    label: str,
) -> None:
    event_bus.publish(
        event_type=EventType.MESSAGE_FINAL,
        workspace_id=workspace_id,
        agent_id="agent-1",
        conversation_id=conversation_id,
        job_id="job-1",
        data={"label": label},
    )


async def _wait_for_job(workspace_id: str, job_id: str) -> None:
    service = app.state.container.message_service
    ctx = WorkspaceContext(workspace_id=workspace_id)
    for _ in range(200):
        job = await service.get_job(ctx, job_id)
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

    job_id = await _post_turn(
        client,
        workspace_id=workspace_id,
        conversation_id=conversation_id,
        idempotency_key=idempotency_key,
        channel=channel,
    )
    await _wait_for_job_completed_delivery(event_bus, key, job_id)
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
        (_event_url(), {**_auth_headers(), "Last-Event-ID": "  "}, 200),
    ],
)
@pytest.mark.asyncio
async def test_events_validates_path_and_last_event_id(
    client: AsyncClient,
    url: str,
    headers: dict[str, str],
    expected_status: int,
) -> None:
    if headers.get("Last-Event-ID") == "  ":
        await app.state.container.event_bus.close()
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


@pytest.mark.asyncio
async def test_live_sse_transport_delivers_events_progressively(live_server) -> None:
    base_url, server_app = live_server
    event_bus = server_app.state.container.event_bus
    async with AsyncClient(timeout=None) as client:
        async with client.stream(
            "GET",
            f"{base_url}{_event_url('ws-demo', 'c1')}",
            headers=_auth_headers(),
        ) as response:
            assert response.status_code == 200
            lines = response.aiter_lines()
            assert await _next_line(lines) == "retry: 3000"
            assert await _next_line(lines) == ""

            _publish_live_event(event_bus, label="A")
            first = await _read_frame(lines)
            await asyncio.sleep(0.05)
            _publish_live_event(event_bus, label="B")
            second = await _read_frame(lines)

            assert first[0] == "id: 1"
            assert second[0] == "id: 2"
            assert '"label":"A"' in first[2]
            assert '"label":"B"' in second[2]
            await event_bus.close()


@pytest.mark.asyncio
async def test_live_sse_receives_model_delta_before_generation_finishes(
    live_server,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url, server_app = live_server
    event_bus = server_app.state.container.event_bus
    service = server_app.state.container.message_service
    workspace_id, conversation_id = "ws-demo", "c-progressive-model-stream"
    key = (workspace_id, conversation_id)
    allow_remaining_chunks = asyncio.Event()
    generation_finished = asyncio.Event()

    provider = StubLLMProvider()

    async def gated_stream(_request):
        yield LLMChunk(
            delta=(
                '{"confidence":0.95,"citations":[1],'
                '"answer":"Progressive answer arrives before generation '
            )
        )
        await allow_remaining_chunks.wait()
        yield LLMChunk(delta='finishes."}')
        generation_finished.set()
        yield LLMChunk(finish_reason="stop")

    monkeypatch.setattr(provider, "stream", gated_stream)
    graph = build_graph(
        llm=provider,
        retriever=FakeRetriever(
            [
                RetrievedChunk(
                    chunk_id="chunk-1",
                    source_id="source-1",
                    content="Grounded answer test reference.",
                    score=0.95,
                    metadata={"source_name": "Test reference"},
                )
            ]
        ),
    )
    monkeypatch.setattr(service, "_graph", graph)

    try:
        async with AsyncClient(timeout=None) as client:
            async with client.stream(
                "GET",
                f"{base_url}{_event_url(*key)}",
                headers=_auth_headers(),
            ) as response:
                assert response.status_code == 200
                lines = response.aiter_lines()
                assert await _next_line(lines) == "retry: 3000"
                assert await _next_line(lines) == ""
                await _wait_for_subscribers(event_bus, key)

                post_response = await client.post(
                    f"{base_url}{_message_url(*key)}",
                    headers=_message_headers("events-progressive-model-stream"),
                    json=_valid_payload(),
                )
                assert post_response.status_code == 202
                job_id = post_response.json()["job_id"]

                frames = []
                while True:
                    frame = await _read_frame(lines)
                    frames.append(frame)
                    event_name = next(line[7:] for line in frame if line.startswith("event: "))
                    if event_name == EventType.MESSAGE_DELTA.value:
                        break
                    assert event_name not in {
                        EventType.JOB_COMPLETED.value,
                        EventType.ERROR.value,
                    }
                assert not generation_finished.is_set()
                allow_remaining_chunks.set()

                while True:
                    frame = await _read_frame(lines)
                    frames.append(frame)
                    event_name = next(line[7:] for line in frame if line.startswith("event: "))
                    if event_name == EventType.JOB_COMPLETED.value:
                        break

                envelopes = [
                    json.loads(next(line[6:] for line in frame if line.startswith("data: ")))
                    for frame in frames
                ]
                deltas = [
                    envelope["data"]["text"]
                    for envelope in envelopes
                    if envelope["type"] == EventType.MESSAGE_DELTA.value
                ]
                final = next(
                    envelope
                    for envelope in envelopes
                    if envelope["type"] == EventType.MESSAGE_FINAL.value
                )
                assert generation_finished.is_set()
                assert "".join(deltas) == final["data"]["text"]
                assert final["job_id"] == job_id
                final_job = await service.get_job(
                    WorkspaceContext(workspace_id=workspace_id), job_id
                )
                assert final_job is not None and final_job.status is JobStatus.DONE
                await event_bus.close()
    finally:
        allow_remaining_chunks.set()


@pytest.mark.asyncio
async def test_live_sse_stream_sends_keepalive_without_event_id(
    live_server,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("felops.api.routes.events._KEEPALIVE_SECONDS", 0.05)
    base_url, server_app = live_server
    event_bus = server_app.state.container.event_bus
    async with AsyncClient(timeout=None) as client:
        async with client.stream(
            "GET",
            f"{base_url}{_event_url('ws-demo', 'c1')}",
            headers=_auth_headers(),
        ) as response:
            assert response.status_code == 200
            lines = response.aiter_lines()
            first = await _next_line(lines)
            assert first == "retry: 3000"
            assert await _next_line(lines) == ""
            keepalive = await _next_line(lines)

            assert keepalive == ": keepalive"
            assert not first.startswith("id:")
            await event_bus.close()


@pytest.mark.asyncio
async def test_live_sse_disconnect_removes_subscriber(
    live_server,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("felops.api.routes.events._KEEPALIVE_SECONDS", 0.05)
    base_url, server_app = live_server
    event_bus = server_app.state.container.event_bus
    key = ("ws-demo", "c1")
    async with AsyncClient(timeout=None) as client:
        async with client.stream(
            "GET",
            f"{base_url}{_event_url(*key)}",
            headers=_auth_headers(),
        ) as response:
            assert response.status_code == 200
            lines = response.aiter_lines()
            assert await _next_line(lines) == "retry: 3000"
            assert await _next_line(lines) == ""
            await _wait_for_subscribers(event_bus, key)

        for _ in range(300):
            if key not in event_bus._subscribers:
                break
            await asyncio.sleep(0.01)
        assert key not in event_bus._subscribers
    await event_bus.close()


@pytest.mark.asyncio
async def test_live_sse_accepts_empty_last_event_id(live_server) -> None:
    base_url, server_app = live_server
    event_bus = server_app.state.container.event_bus
    async with AsyncClient(timeout=None) as client:
        async with client.stream(
            "GET",
            f"{base_url}{_event_url('ws-demo', 'c1')}",
            headers={**_auth_headers(), "Last-Event-ID": ""},
        ) as response:
            assert response.status_code == 200
            lines = response.aiter_lines()
            assert await _next_line(lines) == "retry: 3000"
            assert await _next_line(lines) == ""
            await event_bus.close()


@pytest.mark.asyncio
async def test_live_sse_stale_cursor_receives_new_events(live_server) -> None:
    base_url, server_app = live_server
    event_bus = server_app.state.container.event_bus
    key = ("ws-demo", "c1")
    _publish_live_event(event_bus, label="old-1")
    _publish_live_event(event_bus, label="old-2")

    async with AsyncClient(timeout=None) as client:
        async with client.stream(
            "GET",
            f"{base_url}{_event_url(*key)}",
            headers={**_auth_headers(), "Last-Event-ID": "500"},
        ) as response:
            assert response.status_code == 200
            lines = response.aiter_lines()
            assert await _next_line(lines) == "retry: 3000"
            assert await _next_line(lines) == ""
            await _wait_for_subscribers(event_bus, key)
            _publish_live_event(event_bus, label="new")
            frame = await _read_frame(lines)

            assert frame[0] == "id: 3"
            assert frame[1] == "event: message.final"
            assert '"label":"new"' in frame[2]
            await event_bus.close()


@pytest.mark.asyncio
async def test_live_sse_delivers_job_completed_after_message_final(live_server) -> None:
    base_url, server_app = live_server
    event_bus = server_app.state.container.event_bus
    service = server_app.state.container.message_service
    workspace_id, conversation_id = "ws-demo", "c-job-completed"
    key = (workspace_id, conversation_id)

    async with AsyncClient(timeout=None) as client:
        async with client.stream(
            "GET",
            f"{base_url}{_event_url(*key)}",
            headers=_auth_headers(),
        ) as response:
            assert response.status_code == 200
            lines = response.aiter_lines()
            assert await _next_line(lines) == "retry: 3000"
            assert await _next_line(lines) == ""
            await _wait_for_subscribers(event_bus, key)

            post_response = await client.post(
                f"{base_url}{_message_url(*key)}",
                headers=_message_headers("events-job-completed"),
                json=_valid_payload(),
            )
            assert post_response.status_code == 202
            job_id = post_response.json()["job_id"]

            envelopes = []
            while True:
                frame = await _read_frame(lines)
                event_name = next(line[7:] for line in frame if line.startswith("event: "))
                data_line = next(line[6:] for line in frame if line.startswith("data: "))
                envelope = json.loads(data_line)
                assert envelope["type"] == event_name
                envelopes.append(envelope)
                if event_name == EventType.JOB_COMPLETED.value:
                    break

            event_types = [envelope["type"] for envelope in envelopes]
            assert event_types.count(EventType.JOB_COMPLETED.value) == 1
            assert event_types.index(EventType.MESSAGE_FINAL.value) < event_types.index(
                EventType.JOB_COMPLETED.value
            )
            completed = envelopes[-1]
            assert completed["job_id"] == job_id
            completed_job = await service.get_job(
                WorkspaceContext(workspace_id=workspace_id), job_id
            )
            assert completed_job is not None and completed_job.status is JobStatus.DONE
            await event_bus.close()
