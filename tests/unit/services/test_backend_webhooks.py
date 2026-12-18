"""Unit tests for MessageService Contract §9 webhook hooks (Task 3.10)."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import MagicMock

import httpx
import pytest
from langgraph.types import Interrupt
from mocks.mock_backend.app import MockBackendConfig, create_app

from felops.adapters.connector import BackendConnectorConfig, BackendWebhookSender
from felops.domain.agent import DEFAULT_SUB_AGENT_ID
from felops.domain.events import EventEnvelope, EventType
from felops.domain.job import JobStatus
from felops.domain.state import AgentConfig, AgentInstructions, TraceEvent
from felops.domain.workspace import WorkspaceContext
from felops.services.jobs import InMemoryJobRepository
from felops.services.message_service import MessageService, SubmitMessageCommand
from tests.fakes.webhooks import FakeWebhookSender

pytestmark = pytest.mark.asyncio


def _make_config() -> AgentConfig:
    return AgentConfig(
        name="Customer Experience",
        instructions=AgentInstructions(role="Help customers."),
    )


def _make_graph(astream_impl=None) -> MagicMock:
    graph = MagicMock()

    async def _astream(*args, **kwargs):
        if astream_impl is None:
            if False:
                yield ("updates", {})
            return
        if isinstance(astream_impl, BaseException):
            raise astream_impl
        result = astream_impl(*args, **kwargs)
        if hasattr(result, "__aiter__"):
            async for item in result:
                yield item
        else:
            await result

    graph.astream = MagicMock(side_effect=_astream)
    return graph


def _stream_updates(*updates: dict[str, object]):
    async def _astream(*args, **kwargs):
        for item in updates:
            yield ("updates", item)

    return _astream


async def _submit(service: MessageService, graph: MagicMock, **overrides):
    values = {
        "workspace": WorkspaceContext(workspace_id="ws-1"),
        "conversation_id": "conv-1",
        "idempotency_key": "key-1",
        "agent_id": "agent-1",
        "channel": "whatsapp",
        "content": "Hello",
        "locale": "en",
        "sender": None,
        "agent_config": _make_config(),
    }
    values.update(overrides)
    return await service.submit_message(SubmitMessageCommand(**values))


async def _drain(service: MessageService) -> None:
    if service._tasks:
        await asyncio.gather(*list(service._tasks), return_exceptions=True)


async def test_approval_required_webhook_follows_pause_and_matches_sse_envelope() -> None:
    approval_ev = TraceEvent(
        event_type=EventType.APPROVAL_REQUIRED.value,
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
    holding_final = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={"message_id": "msg-1", "text": "Waiting for approval.", "citations": []},
    )
    graph = _make_graph(
        _stream_updates(
            {"approval_request": {"execution_trace": [approval_ev, holding_final]}},
            {"__interrupt__": (Interrupt(value={"approval_id": "apr_501"}, id="int-1"),)},
        )
    )
    jobs = InMemoryJobRepository()
    observed: dict[str, object] = {}

    def _on_send(envelope: EventEnvelope) -> None:
        stored = jobs._jobs.get((envelope.workspace_id, envelope.job_id))
        observed["status"] = stored.status if stored is not None else None
        observed["approval_id"] = stored.approval_id if stored is not None else None
        observed["history_types"] = [
            event.type for event in service.event_bus._history.get(("ws-1", "conv-1"), ())
        ]

    sender = FakeWebhookSender(on_send=_on_send)
    service = MessageService(graph, jobs=jobs, event_sender=sender)
    job = await _submit(service, graph)
    await _drain(service)

    assert job.status is JobStatus.WAITING_APPROVAL
    assert observed == {
        "status": JobStatus.WAITING_APPROVAL,
        "approval_id": "apr_501",
        "history_types": [EventType.APPROVAL_REQUIRED, EventType.MESSAGE_FINAL],
    }
    assert len(sender.envelopes) == 1
    envelope = sender.envelopes[0]
    assert envelope.type is EventType.APPROVAL_REQUIRED
    assert envelope.workspace_id == "ws-1"
    assert envelope.agent_id == "agent-1"
    assert envelope.sub_agent_id == DEFAULT_SUB_AGENT_ID
    assert envelope.conversation_id == "conv-1"
    assert envelope.job_id == job.job_id
    assert envelope.data == approval_ev.data
    history = service.event_bus._history.get(("ws-1", "conv-1"), ())
    assert envelope in history
    assert not any(e.type is EventType.JOB_COMPLETED for e in history)
    assert not any(e.type is EventType.JOB_COMPLETED for e in sender.envelopes)


async def test_done_job_completed_webhook_matches_sse_envelope_and_follows_transition() -> None:
    final = TraceEvent(event_type=EventType.MESSAGE_FINAL.value, data={"text": "Finished."})
    graph = _make_graph(_stream_updates({"responder": {"execution_trace": [final]}}))
    jobs = InMemoryJobRepository()
    observed_status: list[JobStatus | None] = []

    def _on_send(envelope: EventEnvelope) -> None:
        stored = jobs._jobs.get((envelope.workspace_id, envelope.job_id))
        observed_status.append(stored.status if stored is not None else None)

    sender = FakeWebhookSender(on_send=_on_send)
    service = MessageService(graph, jobs=jobs, event_sender=sender)
    job = await _submit(service, graph)
    await _drain(service)

    assert job.status is JobStatus.DONE
    assert observed_status == [JobStatus.DONE]
    history = service.event_bus._history.get(("ws-1", "conv-1"), ())
    sse_completed = [e for e in history if e.type is EventType.JOB_COMPLETED]
    assert len(sse_completed) == 1
    assert sender.envelopes == sse_completed
    assert sender.envelopes[0].data == {"status": "done"}
    assert sender.envelopes[0].job_id == job.job_id


async def test_silent_done_sends_job_completed_webhook_without_sse_event() -> None:
    graph = _make_graph()
    sender = FakeWebhookSender()
    service = MessageService(graph, event_sender=sender)
    job = await _submit(service, graph, channel="whatsapp")
    await _drain(service)

    assert job.status is JobStatus.DONE
    history = service.event_bus._history.get(("ws-1", "conv-1"), ())
    assert not any(e.type is EventType.JOB_COMPLETED for e in history)
    assert len(sender.envelopes) == 1
    envelope = sender.envelopes[0]
    assert envelope.type is EventType.JOB_COMPLETED
    assert envelope.seq >= 1
    assert envelope.event_id
    assert envelope.workspace_id == "ws-1"
    assert envelope.agent_id == "agent-1"
    assert envelope.sub_agent_id == DEFAULT_SUB_AGENT_ID
    assert envelope.conversation_id == "conv-1"
    assert envelope.job_id == job.job_id
    assert envelope.data == {"status": "done"}


async def test_silent_turn_after_active_turn_keeps_sequence_monotonic() -> None:
    final = TraceEvent(event_type=EventType.MESSAGE_FINAL.value, data={"text": "Active."})
    sender = FakeWebhookSender()
    service = MessageService(
        _make_graph(_stream_updates({"responder": {"execution_trace": [final]}})),
        event_sender=sender,
    )

    active_job = await _submit(service, MagicMock(), idempotency_key="active-turn")
    await _drain(service)
    active_completion = sender.envelopes[-1]
    assert active_completion.type is EventType.JOB_COMPLETED

    service._graph = _make_graph()
    silent_job = await _submit(service, MagicMock(), idempotency_key="silent-turn")
    await _drain(service)

    silent_completion = sender.envelopes[-1]
    assert active_job.status is JobStatus.DONE
    assert silent_job.status is JobStatus.DONE
    assert active_completion.seq >= 1
    assert silent_completion.seq > active_completion.seq


async def test_failed_job_sends_failed_job_completed_webhook_after_transition() -> None:
    graph = _make_graph(RuntimeError("boom"))
    jobs = InMemoryJobRepository()
    observed: list[tuple[JobStatus | None, str | None]] = []

    def _on_send(envelope: EventEnvelope) -> None:
        stored = jobs._jobs.get((envelope.workspace_id, envelope.job_id))
        observed.append(
            (stored.status if stored is not None else None, stored.error if stored else None)
        )

    sender = FakeWebhookSender(on_send=_on_send)
    service = MessageService(graph, jobs=jobs, event_sender=sender)
    job = await _submit(service, graph)
    await _drain(service)

    assert job.status is JobStatus.FAILED
    assert job.error == "internal_error"
    assert observed == [(JobStatus.FAILED, "internal_error")]
    history = service.event_bus._history.get(("ws-1", "conv-1"), ())
    assert [e.type for e in history] == [EventType.ERROR]
    assert len(sender.envelopes) == 1
    envelope = sender.envelopes[0]
    assert envelope.type is EventType.JOB_COMPLETED
    assert envelope.seq >= 1
    assert envelope.job_id == job.job_id
    assert envelope.data == {"status": "failed", "error": "internal_error"}


@pytest.mark.parametrize("mode", ["denied", "raises"])
async def test_failed_transition_suppresses_failed_job_completed_webhook(mode: str) -> None:
    class _FailTransitionRepo(InMemoryJobRepository):
        async def transition(self, ctx, job_id, to, *, error=None, approval_id=None):
            if to is JobStatus.FAILED:
                if mode == "raises":
                    raise RuntimeError("db gone")
                return False
            return await super().transition(
                ctx, job_id, to, error=error, approval_id=approval_id
            )

    graph = _make_graph(RuntimeError("boom"))
    sender = FakeWebhookSender()
    service = MessageService(graph, jobs=_FailTransitionRepo(), event_sender=sender)
    job = await _submit(service, graph)
    await _drain(service)

    assert job.status is not JobStatus.FAILED
    assert sender.envelopes == []


async def test_done_transition_failure_suppresses_job_completed_webhook() -> None:
    class _DenyDoneRepo(InMemoryJobRepository):
        async def transition(self, ctx, job_id, to, *, error=None, approval_id=None):
            if to is JobStatus.DONE:
                return False
            return await super().transition(
                ctx, job_id, to, error=error, approval_id=approval_id
            )

    final = TraceEvent(event_type=EventType.MESSAGE_FINAL.value, data={"text": "Finished."})
    graph = _make_graph(_stream_updates({"responder": {"execution_trace": [final]}}))
    sender = FakeWebhookSender()
    service = MessageService(graph, jobs=_DenyDoneRepo(), event_sender=sender)
    await _submit(service, graph)
    await _drain(service)

    history = service.event_bus._history.get(("ws-1", "conv-1"), ())
    assert not any(e.type is EventType.JOB_COMPLETED for e in history)
    assert sender.envelopes == []


async def test_cancelled_job_sends_failed_job_completed_webhook() -> None:
    started = asyncio.Event()

    async def _blocking(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()
        yield ("updates", {})

    graph = _make_graph(_blocking)
    jobs = InMemoryJobRepository()
    sender = FakeWebhookSender()
    service = MessageService(graph, jobs=jobs, event_sender=sender)
    job = await _submit(service, graph)
    await asyncio.wait_for(started.wait(), timeout=1)
    task = service._tasks_by_job[("ws-1", job.job_id)]
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    stored = await jobs.get(WorkspaceContext(workspace_id="ws-1"), job.job_id)
    assert stored is not None
    assert stored.status is JobStatus.FAILED
    assert stored.error == "cancelled"
    assert len(sender.envelopes) == 1
    envelope = sender.envelopes[0]
    assert envelope.type is EventType.JOB_COMPLETED
    assert envelope.seq >= 1
    assert envelope.job_id == job.job_id
    assert envelope.data == {"status": "failed", "error": "cancelled"}


async def test_cancellation_webhook_is_bounded_when_sender_hangs() -> None:
    started = asyncio.Event()

    async def _blocking(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()
        yield ("updates", {})

    class _HangingSender:
        def __init__(self) -> None:
            self.calls = 0

        async def send(self, envelope: EventEnvelope) -> bool:
            self.calls += 1
            await asyncio.sleep(5)
            return True

    graph = _make_graph(_blocking)
    sender = _HangingSender()
    service = MessageService(graph, event_sender=sender)
    job = await _submit(service, graph)
    await asyncio.wait_for(started.wait(), timeout=1)
    task = service._tasks_by_job[("ws-1", job.job_id)]
    started_at = time.monotonic()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    elapsed = time.monotonic() - started_at

    assert sender.calls == 1
    assert elapsed < 1.8


async def test_webhook_sender_exception_does_not_fail_job_or_sse() -> None:
    final = TraceEvent(event_type=EventType.MESSAGE_FINAL.value, data={"text": "Finished."})
    graph = _make_graph(_stream_updates({"responder": {"execution_trace": [final]}}))
    sender = FakeWebhookSender(raises=RuntimeError("sink down"))
    service = MessageService(graph, event_sender=sender)
    job = await _submit(service, graph)
    await _drain(service)

    assert job.status is JobStatus.DONE
    history = service.event_bus._history.get(("ws-1", "conv-1"), ())
    assert [e.type for e in history] == [EventType.MESSAGE_FINAL, EventType.JOB_COMPLETED]
    assert len(sender.envelopes) == 1


async def test_approval_webhook_failure_does_not_prevent_pause() -> None:
    approval_ev = TraceEvent(
        event_type=EventType.APPROVAL_REQUIRED.value,
        data={"approval_id": "apr_501"},
    )
    graph = _make_graph(
        _stream_updates(
            {"approval_request": {"execution_trace": [approval_ev]}},
            {"__interrupt__": (Interrupt(value={"approval_id": "apr_501"}, id="int-1"),)},
        )
    )
    sender = FakeWebhookSender(raises=RuntimeError("sink down"))
    service = MessageService(graph, event_sender=sender)
    job = await _submit(service, graph)
    await _drain(service)

    assert job.status is JobStatus.WAITING_APPROVAL
    assert job.approval_id == "apr_501"
    assert len(sender.envelopes) == 1
    history = service.event_bus._history.get(("ws-1", "conv-1"), ())
    assert [e.type for e in history] == [EventType.APPROVAL_REQUIRED]


async def test_mock_backend_sink_receives_message_service_job_completed_webhook() -> None:
    mock_app = create_app(MockBackendConfig(ai_identity_token="dev-ai-token"))
    transport = httpx.ASGITransport(app=mock_app)
    final = TraceEvent(event_type=EventType.MESSAGE_FINAL.value, data={"text": "Finished."})
    graph = _make_graph(_stream_updates({"responder": {"execution_trace": [final]}}))

    async with httpx.AsyncClient(
        transport=transport, base_url="http://mock-backend"
    ) as http_client:
        sender = BackendWebhookSender(
            BackendConnectorConfig(
                url="http://mock-backend", ai_identity_token="dev-ai-token"
            ),
            client=http_client,
        )
        service = MessageService(graph, event_sender=sender)
        job = await _submit(
            service,
            graph,
            workspace=WorkspaceContext(workspace_id="3"),
            agent_id="12",
            conversation_id="456",
        )
        await _drain(service)

    assert job.status is JobStatus.DONE
    events = mock_app.state.mock_backend.list_webhooks("job.completed")
    assert len(events) == 1
    stored = events[0]
    assert stored["workspace_id"] == 3
    assert stored["agent_id"] == 12
    assert stored["conversation_id"] == 456
    assert stored["job_id"] == job.job_id
    assert stored["data"] == {"status": "done"}


async def test_done_webhook_falls_back_when_event_bus_publish_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    final = TraceEvent(event_type=EventType.MESSAGE_FINAL.value, data={"text": "Finished."})
    graph = _make_graph(_stream_updates({"responder": {"execution_trace": [final]}}))
    sender = FakeWebhookSender()
    service = MessageService(graph, event_sender=sender)

    def _fail_job_completed(**kwargs):
        if kwargs["event_type"] is EventType.JOB_COMPLETED:
            raise RuntimeError("bus down")
        return orig_publish(**kwargs)

    orig_publish = service.event_bus.publish
    monkeypatch.setattr(service.event_bus, "publish", _fail_job_completed)

    job = await _submit(service, graph)
    await _drain(service)

    assert job.status is JobStatus.DONE
    assert len(sender.envelopes) == 1
    assert sender.envelopes[0].type is EventType.JOB_COMPLETED
    assert sender.envelopes[0].seq >= 1
    assert sender.envelopes[0].data == {"status": "done"}


async def test_fallback_sequence_is_zero_when_next_seq_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = _make_graph()
    sender = FakeWebhookSender()
    service = MessageService(graph, event_sender=sender)

    def _fail_next_seq(workspace_id: str, conversation_id: str) -> int:
        raise RuntimeError("sequence allocator unavailable")

    monkeypatch.setattr(service.event_bus, "next_seq", _fail_next_seq)
    job = await _submit(service, graph, channel="whatsapp")
    await _drain(service)

    assert job.status is JobStatus.DONE
    assert len(sender.envelopes) == 1
    assert sender.envelopes[0].seq == 0


async def test_approval_required_falls_back_when_event_bus_publish_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    approval_ev = TraceEvent(
        event_type=EventType.APPROVAL_REQUIRED.value,
        data={"approval_id": "apr_bus_down"},
    )
    graph = _make_graph(
        _stream_updates(
            {"approval_request": {"execution_trace": [approval_ev]}},
            {"__interrupt__": (Interrupt(value={"approval_id": "apr_bus_down"}, id="int-1"),)},
        )
    )
    sender = FakeWebhookSender()
    service = MessageService(graph, event_sender=sender)
    orig_publish = service.event_bus.publish

    def _fail_approval_publish(**kwargs):
        if kwargs["event_type"] is EventType.APPROVAL_REQUIRED:
            raise RuntimeError("bus down")
        return orig_publish(**kwargs)

    monkeypatch.setattr(service.event_bus, "publish", _fail_approval_publish)
    job = await _submit(service, graph)
    await _drain(service)

    assert job.status is JobStatus.WAITING_APPROVAL
    assert len(sender.envelopes) == 1
    assert sender.envelopes[0].type is EventType.APPROVAL_REQUIRED
    assert sender.envelopes[0].seq >= 1
    assert sender.envelopes[0].data == approval_ev.data


async def test_cancelling_inflight_approval_webhook_retries_same_event_id() -> None:
    approval_ev = TraceEvent(
        event_type=EventType.APPROVAL_REQUIRED.value,
        data={"approval_id": "apr_retry_webhook"},
    )
    graph = _make_graph(
        _stream_updates(
            {"approval_request": {"execution_trace": [approval_ev]}},
            {
                "__interrupt__": (
                    Interrupt(value={"approval_id": "apr_retry_webhook"}, id="int-1"),
                )
            },
        )
    )

    class _RetryAfterCancellationSender:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.attempts: list[EventEnvelope] = []
            self.delivered: list[EventEnvelope] = []

        async def send(self, envelope: EventEnvelope) -> bool:
            self.attempts.append(envelope)
            if len(self.attempts) == 1:
                self.started.set()
                await asyncio.Event().wait()
            self.delivered.append(envelope)
            return True

    sender = _RetryAfterCancellationSender()
    service = MessageService(graph, event_sender=sender)
    job = await _submit(service, graph)
    await asyncio.wait_for(sender.started.wait(), timeout=1)
    task = service._tasks_by_job[("ws-1", job.job_id)]
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert job.status is JobStatus.WAITING_APPROVAL
    assert len(sender.attempts) == 2
    assert len(sender.delivered) == 1
    assert sender.attempts[0].event_id == sender.attempts[1].event_id
    assert sender.delivered[0].event_id == sender.attempts[0].event_id


async def test_cancelling_inflight_done_webhook_retries_same_event_id_and_status() -> None:
    final = TraceEvent(event_type=EventType.MESSAGE_FINAL.value, data={"text": "Done."})
    graph = _make_graph(_stream_updates({"responder": {"execution_trace": [final]}}))

    class _RetryAfterCancellationSender:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.attempts: list[EventEnvelope] = []
            self.delivered: list[EventEnvelope] = []

        async def send(self, envelope: EventEnvelope) -> bool:
            self.attempts.append(envelope)
            if len(self.attempts) == 1:
                self.started.set()
                await asyncio.Event().wait()
            self.delivered.append(envelope)
            return True

    sender = _RetryAfterCancellationSender()
    service = MessageService(graph, event_sender=sender)
    job = await _submit(service, graph)
    await asyncio.wait_for(sender.started.wait(), timeout=1)
    task = service._tasks_by_job[("ws-1", job.job_id)]
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert job.status is JobStatus.DONE
    assert len(sender.attempts) == 2
    assert len(sender.delivered) == 1
    assert sender.attempts[0].type is EventType.JOB_COMPLETED
    assert sender.attempts[1].type is EventType.JOB_COMPLETED
    assert sender.attempts[0].data == {"status": "done"}
    assert sender.attempts[0].event_id == sender.attempts[1].event_id
    assert sender.delivered[0].event_id == sender.attempts[0].event_id


async def test_cancellation_approval_flush_is_bounded_when_sender_hangs() -> None:
    approval_ev = TraceEvent(
        event_type=EventType.APPROVAL_REQUIRED.value,
        data={
            "approval_id": "apr_cancel",
            "action": "send_invoice",
            "integration": "quickbooks",
            "params": {"invoice_id": "inv-1"},
            "params_hash": "hash-1",
            "effect_summary": "Send invoice",
            "expires_at": "2026-12-18T12:00:00Z",
        },
    )
    started = asyncio.Event()

    async def _stream_then_block(*args, **kwargs):
        yield ("updates", {"approval_request": {"execution_trace": [approval_ev]}})
        started.set()
        await asyncio.Event().wait()

    class _HangingSender:
        def __init__(self) -> None:
            self.calls = 0

        async def send(self, envelope: EventEnvelope) -> bool:
            self.calls += 1
            await asyncio.sleep(5)
            return True

    graph = _make_graph(_stream_then_block)
    graph.checkpointer = object()

    async def _aget_state(config):
        return MagicMock(
            interrupts=(
                [Interrupt(value={"approval_id": "apr_cancel"}, id="int-1")]
                if started.is_set()
                else []
            )
        )

    graph.aget_state = _aget_state
    sender = _HangingSender()
    service = MessageService(graph, event_sender=sender)
    job = await _submit(service, graph)
    await asyncio.wait_for(started.wait(), timeout=1)
    task = service._tasks_by_job[("ws-1", job.job_id)]
    started_at = time.monotonic()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    elapsed = time.monotonic() - started_at

    assert job.status is JobStatus.WAITING_APPROVAL
    assert sender.calls == 1
    assert elapsed < 1.8
    history = service.event_bus._history.get(("ws-1", "conv-1"), ())
    assert [e.type for e in history] == [EventType.APPROVAL_REQUIRED]
