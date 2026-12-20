"""Unit tests for felops.services.message_service.MessageService."""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import HumanMessage

from felops.domain.agent import DEFAULT_AUDIENCE, DEFAULT_SUB_AGENT_ID
from felops.domain.conversation import ConversationMode
from felops.domain.events import EventEnvelope, EventType
from felops.domain.job import JobSender, JobStatus, JobType
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.state import AgentConfig, AgentInstructions, AgentToolConfig, TraceEvent
from felops.domain.workspace import WorkspaceContext, make_thread_id, workspace_ctx_var
from felops.orchestrator.graph import build_graph
from felops.ports.llm import LLMChunk
from felops.services.event_bus import EventBus
from felops.services.message_service import (
    ERROR_CANCELLED,
    ERROR_INTERNAL,
    ConversationBusy,
    DuplicateIdempotencyKey,
    MessageService,
    SubmitMessageCommand,
    _iter_text_deltas,
)
from felops.services.tool_registry import ToolRegistry
from tests.fakes.llm import StubLLMProvider
from tests.fakes.retriever import FakeRetriever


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


def _make_service_graph(astream_impl=None) -> tuple[MessageService, MagicMock]:
    graph = _make_graph(astream_impl)
    return MessageService(graph), graph


def _make_command(**overrides) -> SubmitMessageCommand:
    values = {
        "workspace": WorkspaceContext(workspace_id="ws-1"),
        "conversation_id": "conv-1",
        "idempotency_key": "key-1",
        "agent_id": "agent-1",
        "channel": "widget",
        "content": "Hello",
        "locale": "en",
        "sender": None,
        "agent_config": _make_config(),
    }
    values.update(overrides)
    return SubmitMessageCommand(**values)


async def _submit(
    service: MessageService,
    graph: MagicMock,
    **overrides,
):
    return await service.submit_message(_make_command(**overrides))


def _make_config() -> AgentConfig:
    return AgentConfig(
        name="Customer Experience",
        instructions=AgentInstructions(role="Help customers."),
    )


async def _drain_tasks(service: MessageService) -> None:
    if service._tasks:
        await asyncio.gather(*list(service._tasks), return_exceptions=True)


async def _collect_events(
    bus: EventBus,
    count: int,
    *,
    workspace_id: str = "ws-1",
    conversation_id: str = "conv-1",
) -> list[EventEnvelope]:
    subscription = bus.subscribe(workspace_id, conversation_id)
    try:
        return [await anext(subscription) for _ in range(count)]
    finally:
        await subscription.aclose()


def _stream_updates(*updates: dict[str, object] | tuple[str, dict[str, object]]):
    async def _astream(*args, **kwargs):
        for item in updates:
            yield item if isinstance(item, tuple) else ("updates", item)

    return _astream


@pytest.mark.asyncio
async def test_submit_returns_job_with_queued_status() -> None:
    gate = asyncio.Event()

    async def slow_graph(*args, **kwargs):
        await gate.wait()
        return {}

    service, graph = _make_service_graph(slow_graph)
    job = await _submit(service, graph)
    assert job.status == JobStatus.QUEUED
    gate.set()
    await _drain_tasks(service)


@pytest.mark.asyncio
async def test_submit_returns_job_id_in_response() -> None:
    service, graph = _make_service_graph()
    job = await _submit(service, graph)
    assert isinstance(job.job_id, str)
    assert len(job.job_id) > 0
    await _drain_tasks(service)


@pytest.mark.asyncio
async def test_submit_stores_job_retrievable_by_id() -> None:
    service, graph = _make_service_graph()
    job = await _submit(service, graph)
    stored = await service.get_job(WorkspaceContext(workspace_id=job.workspace_id), job.job_id)
    assert stored is not None
    assert stored.job_id == job.job_id
    await _drain_tasks(service)


@pytest.mark.asyncio
async def test_get_job_is_workspace_scoped() -> None:
    service, graph = _make_service_graph()
    job = await _submit(service, graph, workspace=WorkspaceContext(workspace_id="ws-1"))
    stored = await service.get_job(WorkspaceContext(workspace_id="ws-1"), job.job_id)
    assert stored is not None
    assert stored.job_id == job.job_id
    assert await service.get_job(WorkspaceContext(workspace_id="ws-2"), job.job_id) is None
    await _drain_tasks(service)


@pytest.mark.asyncio
async def test_duplicate_idempotency_key_raises() -> None:
    service, graph = _make_service_graph()
    first = await _submit(service, graph, idempotency_key="key-dup")
    with pytest.raises(DuplicateIdempotencyKey) as exc_info:
        await _submit(
            service,
            graph,
            idempotency_key="key-dup",
            content="Changed content",
        )
    assert exc_info.value.existing_job is not None
    assert exc_info.value.existing_job.job_id == first.job_id
    await _drain_tasks(service)
    assert graph.astream.call_count == 1
    assert graph.astream.call_args.kwargs["stream_mode"] == ["updates", "custom"]


@pytest.mark.asyncio
async def test_duplicate_key_different_workspace_ok() -> None:
    service, graph = _make_service_graph()
    job1 = await _submit(service, graph, idempotency_key="shared-key")
    job2 = await _submit(
        service,
        graph,
        workspace=WorkspaceContext(workspace_id="ws-2"),
        idempotency_key="shared-key",
    )
    assert job1.job_id != job2.job_id
    await _drain_tasks(service)


@pytest.mark.asyncio
async def test_conversation_busy_raises() -> None:
    gate = asyncio.Event()

    async def slow_graph(*args, **kwargs):
        await gate.wait()
        return {}

    service, graph = _make_service_graph(slow_graph)
    first = await _submit(service, graph, content="First")
    with pytest.raises(ConversationBusy) as exc_info:
        await _submit(service, graph, idempotency_key="key-2", content="Second")
    assert exc_info.value.existing_job is not None
    assert exc_info.value.existing_job.job_id == first.job_id
    gate.set()
    await _drain_tasks(service)


@pytest.mark.asyncio
async def test_conversation_accepts_new_job_after_completion() -> None:
    service, graph = _make_service_graph()
    job1 = await _submit(service, graph, content="First")
    await _drain_tasks(service)
    assert job1.status == JobStatus.DONE

    job2 = await _submit(service, graph, idempotency_key="key-2", content="Second")
    await _drain_tasks(service)
    assert job2.job_id != job1.job_id
    assert job2.status == JobStatus.DONE


@pytest.mark.asyncio
async def test_graph_runs_in_background() -> None:
    service, graph = _make_service_graph()
    await _submit(service, graph)
    await _drain_tasks(service)
    assert graph.astream.call_count == 1


@pytest.mark.asyncio
async def test_job_status_transitions_to_done() -> None:
    service, graph = _make_service_graph()
    job = await _submit(service, graph)
    await _drain_tasks(service)
    assert job.status == JobStatus.DONE
    assert job.finished_at is not None
    assert job.error is None


@pytest.mark.asyncio
async def test_job_status_transitions_to_failed_on_error() -> None:
    service, graph = _make_service_graph(RuntimeError("boom"))
    job = await _submit(service, graph)
    await _drain_tasks(service)
    assert job.status == JobStatus.FAILED
    assert job.finished_at is not None
    assert job.error == ERROR_INTERNAL  # sanitized: never the raw exception text


@pytest.mark.asyncio
async def test_initial_state_has_correct_fields() -> None:
    service, graph = _make_service_graph()
    cfg = _make_config()
    await _submit(
        service,
        graph,
        workspace=WorkspaceContext(workspace_id="ws-42"),
        conversation_id="conv-99",
        agent_id="agent-7",
        channel="whatsapp",
        content="Where is my order?",
        locale="ar-EG",
        agent_config=cfg,
    )
    await _drain_tasks(service)
    turn_input = graph.astream.call_args.args[0]
    assert turn_input["workspace_id"] == "ws-42"
    assert turn_input["agent_id"] == "agent-7"
    assert turn_input["sub_agent_id"] == DEFAULT_SUB_AGENT_ID
    assert turn_input["audience"] == DEFAULT_AUDIENCE
    assert turn_input["channel"] == "whatsapp"
    assert turn_input["conversation_id"] == "conv-99"
    assert turn_input["locale"] == "ar-EG"
    assert turn_input["agent_config"] == cfg
    assert len(turn_input["messages"]) == 1
    assert isinstance(turn_input["messages"][0], HumanMessage)
    assert turn_input["messages"][0].content == "Where is my order?"


@pytest.mark.asyncio
async def test_turn_input_only_has_this_turns_fields() -> None:
    """Fields owned by later nodes must not be sent, or turn 2 would reset them."""
    service, graph = _make_service_graph()
    await _submit(service, graph)
    await _drain_tasks(service)
    turn_input = graph.astream.call_args.args[0]
    assert set(turn_input) == {
        "workspace_id",
        "agent_id",
        "sub_agent_id",
        "audience",
        "channel",
        "conversation_id",
        "locale",
        "agent_config",
        "effective_tools",
        "messages",
    }


@pytest.mark.asyncio
async def test_thread_config_uses_canonical_thread_id() -> None:
    service, graph = _make_service_graph()
    job = await _submit(
        service,
        graph,
        workspace=WorkspaceContext(workspace_id="ws-42"),
        conversation_id="conv-99",
        agent_id="agent-7",
        content="Hi",
    )
    await _drain_tasks(service)
    thread_cfg = graph.astream.call_args.kwargs["config"]
    assert thread_cfg == {
        "configurable": {
            "thread_id": make_thread_id("ws-42", "conv-99"),
            "job_id": job.job_id,
        }
    }


@pytest.mark.asyncio
async def test_submit_stores_locale_and_sender_on_job() -> None:
    service, graph = _make_service_graph()
    sender = JobSender(id="cus_123", name="Sara Ali")
    job = await _submit(
        service,
        graph,
        idempotency_key="key-locale-sender",
        content="مرحبا",
        locale="ar",
        sender=sender,
    )
    await _drain_tasks(service)
    assert job.locale == "ar"
    assert job.sender == sender


@pytest.mark.asyncio
async def test_failed_job_frees_slot_and_hides_raw_error() -> None:
    service, graph = _make_service_graph(RuntimeError("secret-token-123"))
    job = await _submit(service, graph, idempotency_key="k-fail")
    await _drain_tasks(service)
    assert job.status == JobStatus.FAILED
    assert job.error == ERROR_INTERNAL
    assert "secret" not in (job.error or "")
    # FAILED → a new message with a new key is accepted on the same conversation.
    again = await _submit(service, graph, idempotency_key="k-after-fail")
    assert again.job_id != job.job_id


@pytest.mark.asyncio
async def test_busy_rejection_does_not_poison_idempotency_key() -> None:
    gate = asyncio.Event()

    async def _wait(*_args, **_kwargs):
        await gate.wait()

    service, graph = _make_service_graph(_wait)
    first = await _submit(service, graph, idempotency_key="k1")
    with pytest.raises(ConversationBusy):
        await _submit(service, graph, idempotency_key="k2")
    gate.set()
    await _drain_tasks(service)
    assert first.status == JobStatus.DONE
    retry = await _submit(service, graph, idempotency_key="k2")  # same key, now accepted
    assert retry.job_id != first.job_id


@pytest.mark.asyncio
async def test_shutdown_cancels_running_job_and_frees_slot() -> None:
    async def _forever(*_args, **_kwargs):
        await asyncio.sleep(30)

    service, graph = _make_service_graph(_forever)
    job = await _submit(service, graph)
    await asyncio.sleep(0)  # let the task start
    await service.shutdown()
    assert job.status == JobStatus.FAILED
    assert job.error == ERROR_CANCELLED
    assert job.finished_at is not None
    assert not service._in_flight_jobs


@pytest.mark.asyncio
async def test_shutdown_before_task_starts_marks_failed_and_frees_slot() -> None:
    async def _forever(*_args, **_kwargs):
        await asyncio.sleep(30)

    service, graph = _make_service_graph(_forever)
    job = await _submit(service, graph, idempotency_key="k-prestart-1")
    await service.shutdown()
    assert job.status == JobStatus.FAILED
    assert job.error == ERROR_CANCELLED
    assert job.finished_at is not None
    assert not service._in_flight_jobs
    resubmitted = await _submit(service, graph, idempotency_key="k-prestart-2")
    assert resubmitted.job_id != job.job_id
    await service.shutdown()


@pytest.mark.asyncio
async def test_background_run_has_workspace_context() -> None:
    seen = {}

    async def _peek(*_args, **_kwargs):
        seen["ctx"] = workspace_ctx_var.get()

    service, graph = _make_service_graph(_peek)
    await _submit(service, graph, workspace=WorkspaceContext(workspace_id="ws-ctx"))
    await _drain_tasks(service)
    assert seen["ctx"] == WorkspaceContext(workspace_id="ws-ctx")


def test_service_requires_a_graph() -> None:
    with pytest.raises(TypeError):
        MessageService()  # type: ignore[call-arg]


@pytest.mark.parametrize("text", ["Hello, world!", "مرحبا بالعالم!", ""])
def test_iter_text_deltas_preserves_text(text: str) -> None:
    assert "".join(_iter_text_deltas(text)) == text


@pytest.mark.asyncio
async def test_widget_stream_emits_retrieval_deltas_and_full_final_envelope() -> None:
    text = "Hello, world! مرحبا بك."
    retrieval = TraceEvent(
        event_type=EventType.RETRIEVAL_COMPLETED.value,
        data={"sources": [], "chunk_count": 0},
    )
    final = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={"message_id": "message-1", "text": text, "citations": []},
    )
    chunks = list(_iter_text_deltas(text))
    service, graph = _make_service_graph(
        _stream_updates(
            {"retriever": {"execution_trace": [retrieval]}},
            {"responder": {"execution_trace": [final]}},
        )
    )
    events_task = asyncio.create_task(_collect_events(service.event_bus, 3 + len(chunks)))
    await asyncio.sleep(0)

    job = await _submit(service, graph)
    await _drain_tasks(service)
    events = await events_task

    assert [event.type for event in events] == [
        EventType.RETRIEVAL_COMPLETED,
        *([EventType.MESSAGE_DELTA] * len(chunks)),
        EventType.MESSAGE_FINAL,
        EventType.JOB_COMPLETED,
    ]
    assert "".join(event.data["text"] for event in events[1:-2]) == text
    final_envelope = events[-2]
    assert final_envelope.data == final.data
    assert final_envelope.workspace_id == job.workspace_id
    assert final_envelope.agent_id == job.agent_id
    assert final_envelope.conversation_id == job.conversation_id
    assert final_envelope.job_id == job.job_id
    assert final_envelope.sub_agent_id == DEFAULT_SUB_AGENT_ID
    assert final_envelope.seq == len(events) - 1
    assert events[-1].seq == len(events)
    assert final_envelope.event_id
    assert final_envelope.ts is not None


@pytest.mark.asyncio
async def test_whatsapp_stream_does_not_emit_message_deltas() -> None:
    retrieval = TraceEvent(event_type=EventType.RETRIEVAL_COMPLETED.value)
    final = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={"text": "No deltas for WhatsApp."},
    )
    service, graph = _make_service_graph(
        _stream_updates(
            ("custom", {"text": "Provider delta must be suppressed."}),
            {"retriever": {"execution_trace": [retrieval]}},
            {"responder": {"execution_trace": [final]}},
        )
    )
    events_task = asyncio.create_task(_collect_events(service.event_bus, 3))
    await asyncio.sleep(0)

    await _submit(service, graph, channel="whatsapp")
    await _drain_tasks(service)
    events = await events_task

    assert [event.type for event in events] == [
        EventType.RETRIEVAL_COMPLETED,
        EventType.MESSAGE_FINAL,
        EventType.JOB_COMPLETED,
    ]


@pytest.mark.asyncio
async def test_custom_stream_deltas_precede_final_without_synthetic_duplicates() -> None:
    text = "Grounded answer."
    final = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={"message_id": "message-streamed", "text": text, "citations": []},
    )
    service, graph = _make_service_graph(
        _stream_updates(
            ("custom", {"text": "Grounded "}),
            ("custom", {"text": "answer."}),
            {"responder": {"execution_trace": [final]}},
        )
    )
    events_task = asyncio.create_task(_collect_events(service.event_bus, 4))
    await asyncio.sleep(0)

    await _submit(service, graph)
    await _drain_tasks(service)
    events = await events_task

    assert [event.type for event in events] == [
        EventType.MESSAGE_DELTA,
        EventType.MESSAGE_DELTA,
        EventType.MESSAGE_FINAL,
        EventType.JOB_COMPLETED,
    ]
    deltas = [event.data["text"] for event in events if event.type is EventType.MESSAGE_DELTA]
    assert "".join(deltas) == events[2].data["text"]


@pytest.mark.asyncio
async def test_handoff_event_precedes_final_and_its_deltas() -> None:
    handoff = TraceEvent(
        event_type=EventType.HANDOFF_REQUESTED.value,
        data={"reason": "assistance_requested"},
    )
    final = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={"text": "A human will help."},
    )
    chunks = list(_iter_text_deltas(final.data["text"]))
    service, graph = _make_service_graph(
        _stream_updates(
            {"responder": {"execution_trace": [handoff, final]}},
        )
    )
    events_task = asyncio.create_task(_collect_events(service.event_bus, 3 + len(chunks)))
    await asyncio.sleep(0)

    await _submit(service, graph)
    await _drain_tasks(service)
    events = await events_task

    assert [event.type for event in events] == [
        EventType.HANDOFF_REQUESTED,
        *([EventType.MESSAGE_DELTA] * len(chunks)),
        EventType.MESSAGE_FINAL,
        EventType.JOB_COMPLETED,
    ]


@pytest.mark.asyncio
async def test_multiple_turns_emit_only_their_own_events() -> None:
    texts = ("First turn.", "Second turn.")
    responses = iter(texts)

    async def stream_turns(*args, **kwargs):
        text = next(responses)
        yield (
            "updates",
            {
                "responder": {
                    "execution_trace": [
                        TraceEvent(
                            event_type=EventType.MESSAGE_FINAL.value,
                            data={"text": text},
                        )
                    ]
                }
            },
        )

    expected_count = sum(2 + len(list(_iter_text_deltas(text))) for text in texts)
    service, graph = _make_service_graph(stream_turns)
    events_task = asyncio.create_task(_collect_events(service.event_bus, expected_count))
    await asyncio.sleep(0)

    first_job = await _submit(service, graph, idempotency_key="turn-1")
    await _drain_tasks(service)
    second_job = await _submit(service, graph, idempotency_key="turn-2")
    await _drain_tasks(service)
    events = await events_task

    final_texts = [
        event.data.get("text") for event in events if event.type is EventType.MESSAGE_FINAL
    ]
    assert final_texts == ["First turn.", "Second turn."]
    first_event_count = 2 + len(list(_iter_text_deltas(texts[0])))
    assert all(event.job_id == first_job.job_id for event in events[:first_event_count])
    assert all(event.job_id == second_job.job_id for event in events[first_event_count:])


@pytest.mark.asyncio
async def test_graph_failure_emits_sanitized_error_event() -> None:
    service, graph = _make_service_graph(RuntimeError("sensitive exception detail"))
    events_task = asyncio.create_task(_collect_events(service.event_bus, 1))
    await asyncio.sleep(0)

    job = await _submit(service, graph)
    await _drain_tasks(service)
    (event,) = await events_task

    assert job.status is JobStatus.FAILED
    assert event.type is EventType.ERROR
    assert event.data == {
        "code": ERROR_INTERNAL,
        "retryable": False,
        "message": "Internal error",
    }
    assert "sensitive exception detail" not in repr(event.data)
    assert all(
        envelope.type is not EventType.JOB_COMPLETED
        for envelope in service.event_bus._history[("ws-1", "conv-1")]
    )


@pytest.mark.asyncio
async def test_malformed_reasoner_stream_emits_sanitized_error_and_fails_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = StubLLMProvider()

    async def malformed_stream(_request):
        yield LLMChunk(
            delta=(
                '{"confidence":0.95,"citations":[1],'
                '"answer":"This partial answer was sent before malformed JSON'
            )
        )
        yield LLMChunk(finish_reason="stop")

    monkeypatch.setattr(provider, "stream", malformed_stream)
    graph = build_graph(
        llm=provider,
        retriever=FakeRetriever(
            [
                RetrievedChunk(
                    chunk_id="chunk-1",
                    source_id="source-1",
                    content="Reference for malformed stream test.",
                    score=0.95,
                    metadata={"source_name": "Test reference"},
                )
            ]
        ),
    )
    service = MessageService(graph)

    async def collect_through_error() -> list[EventEnvelope]:
        events: list[EventEnvelope] = []
        subscription = service.event_bus.subscribe("ws-1", "conv-1")
        try:
            async for event in subscription:
                if event is None:
                    continue
                events.append(event)
                if event.type is EventType.ERROR:
                    return events
        finally:
            await subscription.aclose()
        return events

    events_task = asyncio.create_task(collect_through_error())
    await asyncio.sleep(0)
    job = await _submit(service, graph, content="How long does shipping take?")
    await _drain_tasks(service)
    events = await asyncio.wait_for(events_task, timeout=1)

    assert job.status is JobStatus.FAILED
    assert [event.type for event in events] == [
        EventType.RETRIEVAL_COMPLETED,
        EventType.MESSAGE_DELTA,
        EventType.ERROR,
    ]
    assert events[1].data == {"text": "This partial answer was sent before malformed JSON"}
    assert events[2].data == {
        "code": ERROR_INTERNAL,
        "retryable": False,
        "message": "Internal error",
    }
    assert all(event.type is not EventType.MESSAGE_FINAL for event in events)


@pytest.mark.asyncio
async def test_fenced_reasoner_output_emits_one_delta_matching_final(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = "Fenced policy answer."
    provider = StubLLMProvider()

    async def fenced_stream(_request):
        yield LLMChunk(
            delta=(f'```json\n{{"confidence":0.95,"citations":[1],"answer":"{answer}"}}\n```')
        )
        yield LLMChunk(finish_reason="stop")

    monkeypatch.setattr(provider, "stream", fenced_stream)
    graph = build_graph(
        llm=provider,
        retriever=FakeRetriever(
            [
                RetrievedChunk(
                    chunk_id="chunk-1",
                    source_id="source-1",
                    content="Reference for fenced answer test.",
                    score=0.95,
                    metadata={"source_name": "Test reference"},
                )
            ]
        ),
    )
    service = MessageService(graph)
    events_task = asyncio.create_task(_collect_events(service.event_bus, 4))
    await asyncio.sleep(0)

    job = await _submit(service, graph, content="How long does shipping take?")
    await _drain_tasks(service)
    events = await events_task

    assert job.status is JobStatus.DONE
    deltas = [event for event in events if event.type is EventType.MESSAGE_DELTA]
    finals = [event for event in events if event.type is EventType.MESSAGE_FINAL]
    assert len(deltas) == 1
    assert len(finals) == 1
    assert deltas[0].data["text"] == answer
    assert finals[0].data["text"] == answer


@pytest.mark.asyncio
async def test_job_is_running_when_message_final_is_published_then_allows_next_turn() -> None:
    final = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={"text": "Finished."},
    )
    allow_graph_to_finish = asyncio.Event()

    async def stream_then_pause(*_args, **_kwargs):
        yield ("updates", {"responder": {"execution_trace": [final]}})
        await allow_graph_to_finish.wait()

    service, graph = _make_service_graph(stream_then_pause)

    async def observe_final():
        subscription = service.event_bus.subscribe("ws-1", "conv-1")
        try:
            async for event in subscription:
                if event is not None and event.type is EventType.MESSAGE_FINAL:
                    job = await service.get_job(WorkspaceContext(workspace_id="ws-1"), event.job_id)
                    status_at_final = job.status if job is not None else None
                    allow_graph_to_finish.set()
                    return job, status_at_final
        finally:
            await subscription.aclose()
        raise AssertionError("message.final was not published.")

    observer = asyncio.create_task(observe_final())
    await asyncio.sleep(0)
    first_job = await _submit(service, graph)
    job_at_final, status_at_final = await asyncio.wait_for(observer, 1)
    assert job_at_final is not None
    assert job_at_final.job_id == first_job.job_id
    assert status_at_final is JobStatus.RUNNING
    await _drain_tasks(service)
    assert first_job.status is JobStatus.DONE

    next_job = await _submit(service, graph, idempotency_key="key-after-final")
    assert next_job.job_id != first_job.job_id
    await _drain_tasks(service)
    assert next_job.status is JobStatus.DONE


@pytest.mark.asyncio
async def test_event_bus_publish_failure_does_not_fail_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, graph = _make_service_graph()

    def fail_publish(**_kwargs):
        raise RuntimeError("private bus failure")

    monkeypatch.setattr(service.event_bus, "publish", fail_publish)

    job = await _submit(service, graph)
    await _drain_tasks(service)

    assert job.status is JobStatus.DONE


@pytest.mark.asyncio
async def test_malformed_execution_trace_is_skipped(caplog: pytest.LogCaptureFixture) -> None:
    service, graph = _make_service_graph(
        _stream_updates({"responder": {"execution_trace": [object()]}})
    )

    with caplog.at_level(logging.WARNING, logger="felops.services.message_service"):
        job = await _submit(service, graph)
        await _drain_tasks(service)

    assert job.status is JobStatus.DONE
    assert "Malformed execution trace entry; skipping." in caplog.text
    events = service.event_bus._history.get(("ws-1", "conv-1"), ())
    # No final was published, so this run must not announce job.completed.
    assert not any(event.type is EventType.JOB_COMPLETED for event in events)


@pytest.mark.asyncio
async def test_normal_turn_publishes_job_completed_once_after_final() -> None:
    final = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={"text": "Finished."},
    )
    service, graph = _make_service_graph(
        _stream_updates({"responder": {"execution_trace": [final]}})
    )
    events_task = asyncio.create_task(_collect_events(service.event_bus, 2))
    await asyncio.sleep(0)

    job = await _submit(service, graph, channel="whatsapp")
    await _drain_tasks(service)
    events = await events_task

    event_types = [event.type for event in events]
    assert job.status is JobStatus.DONE
    assert event_types == [EventType.MESSAGE_FINAL, EventType.JOB_COMPLETED]
    assert event_types.count(EventType.JOB_COMPLETED) == 1


@pytest.mark.parametrize(
    ("provided", "sub_agent_id", "expected"),
    [
        (True, "x", "x"),
        (True, " x ", "x"),
        (False, None, DEFAULT_SUB_AGENT_ID),
        (True, "", DEFAULT_SUB_AGENT_ID),
        (True, "  ", DEFAULT_SUB_AGENT_ID),
        (True, 7, DEFAULT_SUB_AGENT_ID),
    ],
)
@pytest.mark.asyncio
async def test_sub_agent_id_is_propagated_or_defaults(
    monkeypatch: pytest.MonkeyPatch,
    provided: bool,
    sub_agent_id: object,
    expected: str,
) -> None:
    final = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={"text": "x"},
    )
    service, graph = _make_service_graph(
        _stream_updates({"responder": {"execution_trace": [final]}})
    )
    original_run_graph = service._run_graph

    async def run_with_sub_agent(job, turn_input, thread_config):
        if provided:
            turn_input["sub_agent_id"] = sub_agent_id
        else:
            turn_input.pop("sub_agent_id", None)
        await original_run_graph(job, turn_input, thread_config)

    monkeypatch.setattr(service, "_run_graph", run_with_sub_agent)
    events_task = asyncio.create_task(_collect_events(service.event_bus, 3))
    await asyncio.sleep(0)

    await _submit(service, graph)
    await _drain_tasks(service)
    events = await events_task

    assert all(event.sub_agent_id == expected for event in events)


def _exception_with_retryable(retryable: bool) -> RuntimeError:
    exc = RuntimeError("provider detail")
    exc.retryable = retryable
    return exc


@pytest.mark.parametrize(
    ("exc", "expected_retryable"),
    [
        pytest.param(TimeoutError("timeout detail"), True, id="timeout"),
        pytest.param(ConnectionError("connection detail"), True, id="connection"),
        pytest.param(_exception_with_retryable(True), True, id="explicit-true"),
        pytest.param(_exception_with_retryable(False), False, id="explicit-false"),
        pytest.param(ValueError("validation detail"), False, id="value-error"),
        pytest.param(Exception("unknown detail"), False, id="unknown-exception"),
    ],
)
@pytest.mark.asyncio
async def test_error_event_retryability_is_conservative_and_sanitized(
    exc: Exception,
    expected_retryable: bool,
) -> None:
    service, graph = _make_service_graph(exc)
    events_task = asyncio.create_task(_collect_events(service.event_bus, 1))
    await asyncio.sleep(0)

    job = await _submit(service, graph)
    await _drain_tasks(service)
    (event,) = await events_task

    assert job.status is JobStatus.FAILED
    assert event.type is EventType.ERROR
    assert event.data["retryable"] is expected_retryable
    assert event.data["message"] == "Internal error"
    assert str(exc) not in repr(event.data)


@pytest.mark.asyncio
async def test_reply_longer_than_subscriber_queue_still_reaches_reader() -> None:
    text = "word " * 300
    final = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={"message_id": "message-1", "text": text, "citations": []},
    )
    bus = EventBus(max_subscriber_queue=8)
    graph = _make_graph(_stream_updates({"responder": {"execution_trace": [final]}}))
    service = MessageService(graph, event_bus=bus)
    received: list[EventEnvelope] = []

    async def _read() -> None:
        async for envelope in bus.subscribe("ws-1", "conv-1"):
            received.append(envelope)
            if envelope.type is EventType.MESSAGE_FINAL:
                return

    reader = asyncio.create_task(_read())
    await asyncio.sleep(0)
    await _submit(service, graph)
    await _drain_tasks(service)
    await asyncio.wait_for(reader, timeout=1)

    assert received[-1].type is EventType.MESSAGE_FINAL
    assert received[-1].data["text"] == text


@pytest.mark.asyncio
async def test_submit_recomputes_effective_tools_and_keeps_run_copy() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    registry = ToolRegistry.from_files(
        root / "fixtures" / "catalog" / "catalog.json",
        root / "config" / "subagents",
    )
    graph = build_graph(
        llm=StubLLMProvider(),
        retriever=FakeRetriever(),
    )
    service = MessageService(graph, tool_registry=registry)

    config_a = AgentConfig(
        name="Agent A",
        instructions=AgentInstructions(role="Help customers."),
        tools=[AgentToolConfig(tool_id="lookup_order", requires_approval=False)],
    )
    config_b = AgentConfig(
        name="Agent B",
        instructions=AgentInstructions(role="Help customers."),
        tools=[
            AgentToolConfig(tool_id="lookup_order", requires_approval=False),
            AgentToolConfig(tool_id="refund_order", requires_approval=True),
        ],
    )

    job_a = await _submit(
        service,
        graph,
        conversation_id="conv-a",
        idempotency_key="key-a",
        agent_config=config_a,
    )
    # Mutating the caller's AgentConfig after submit must not alter the run's copy.
    config_a.tools.append(AgentToolConfig(tool_id="create_case", requires_approval=False))

    job_b = await _submit(
        service,
        graph,
        conversation_id="conv-b",
        idempotency_key="key-b",
        agent_config=config_b,
    )
    await _drain_tasks(service)

    state_a = graph.get_state({"configurable": {"thread_id": make_thread_id("ws-1", "conv-a")}})
    state_b = graph.get_state({"configurable": {"thread_id": make_thread_id("ws-1", "conv-b")}})

    assert job_a.agent_config is not None
    assert [t.tool_id for t in job_a.agent_config.tools] == ["lookup_order"]
    assert job_b.agent_config == config_b
    assert [t.tool_id for t in state_a.values["agent_config"].tools] == ["lookup_order"]
    assert state_a.values["effective_tools"] == {"customer_support": ["lookup_order"]}
    assert state_b.values["agent_config"] == config_b
    assert state_b.values["effective_tools"] == {
        "customer_support": ["lookup_order", "refund_order"]
    }

    config_only_lookup = AgentConfig(
        name="Agent A",
        instructions=AgentInstructions(role="Help customers."),
        tools=[AgentToolConfig(tool_id="lookup_order", requires_approval=False)],
    )

    # Editing agent_config applies from the next message on the same conversation.
    await _submit(
        service,
        graph,
        conversation_id="conv-a",
        idempotency_key="key-a-2",
        agent_config=config_b,
    )
    await _drain_tasks(service)

    updated_a = graph.get_state({"configurable": {"thread_id": make_thread_id("ws-1", "conv-a")}})
    assert updated_a.values["agent_config"] == config_b
    assert updated_a.values["effective_tools"] == {
        "customer_support": ["lookup_order", "refund_order"]
    }

    # Removing a tool on a subsequent turn removes it from effective_tools immediately.
    await _submit(
        service,
        graph,
        conversation_id="conv-a",
        idempotency_key="key-a-3",
        agent_config=config_only_lookup,
    )
    await _drain_tasks(service)

    removed_a = graph.get_state({"configurable": {"thread_id": make_thread_id("ws-1", "conv-a")}})
    assert removed_a.values["agent_config"] == config_only_lookup
    assert removed_a.values["effective_tools"] == {"customer_support": ["lookup_order"]}


@pytest.mark.asyncio
async def test_same_message_with_two_configs_executes_then_blocks_tool_on_graph_v2() -> None:
    from pathlib import Path

    from felops.domain.tools import ToolCallRequest, ToolResult
    from felops.services.executor import Executor
    from felops.services.policy import PolicyEngine
    from tests.fakes.scripted_llm import ScriptedLLM, answer_step, tool_step

    class _RecordingConnector:
        def __init__(self) -> None:
            self.calls: list[ToolCallRequest] = []

        async def call(self, request: ToolCallRequest, ctx: WorkspaceContext) -> ToolResult:
            self.calls.append(request)
            return ToolResult(
                status="succeeded",
                data={"order_number": "#1042", "status": "shipped", "tracking_number": "TRK8812"},
                error=None,
            )

    root = Path(__file__).resolve().parents[3]
    registry = ToolRegistry.from_files(
        root / "fixtures" / "catalog" / "catalog.json",
        root / "config" / "subagents",
    )
    connector = _RecordingConnector()
    llm = ScriptedLLM(
        [
            tool_step("lookup_order", {"order_number": "#1042"}),
            answer_step("Order #1042 shipped via TRK8812."),
            answer_step("Order lookup is disabled for this agent."),
        ]
    )
    graph = build_graph(
        llm=llm,
        retriever=FakeRetriever(),
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=Executor(registry, connector),
    )
    service = MessageService(graph, tool_registry=registry)

    enabled_cfg = AgentConfig(
        name="Support",
        instructions=AgentInstructions(role="Help customers."),
        tools=[AgentToolConfig(tool_id="lookup_order", requires_approval=False)],
    )
    disabled_cfg = AgentConfig(
        name="Support",
        instructions=AgentInstructions(role="Help customers."),
        tools=[],
    )

    await _submit(
        service,
        graph,
        conversation_id="conv-enabled",
        idempotency_key="idem-enabled",
        content="Look up order #1042",
        agent_config=enabled_cfg,
    )
    await _drain_tasks(service)

    await _submit(
        service,
        graph,
        conversation_id="conv-disabled",
        idempotency_key="idem-disabled",
        content="Look up order #1042",
        agent_config=disabled_cfg,
    )
    await _drain_tasks(service)

    assert len(connector.calls) == 1
    assert connector.calls[0].tool_id == "lookup_order"
    assert [t.name for t in (llm.requests[0].tools or ())] == ["lookup_order"]
    assert not llm.requests[-1].tools

    enabled_state = graph.get_state(
        {"configurable": {"thread_id": make_thread_id("ws-1", "conv-enabled")}}
    )
    disabled_state = graph.get_state(
        {"configurable": {"thread_id": make_thread_id("ws-1", "conv-disabled")}}
    )
    assert enabled_state.values["effective_tools"] == {"customer_support": ["lookup_order"]}
    assert disabled_state.values["effective_tools"] == {"customer_support": []}


@pytest.mark.asyncio
async def test_duplicate_idempotency_key_ignores_changed_agent_config() -> None:
    graph = _make_graph()
    service = MessageService(graph)
    config_a = AgentConfig(
        name="Agent A",
        instructions=AgentInstructions(role="Help customers."),
        tools=[AgentToolConfig(tool_id="lookup_order", requires_approval=False)],
    )
    config_b = AgentConfig(
        name="Agent B",
        instructions=AgentInstructions(role="Different role."),
        tools=[AgentToolConfig(tool_id="refund_order", requires_approval=True)],
    )

    first = await _submit(service, graph, idempotency_key="same-key", agent_config=config_a)
    with pytest.raises(DuplicateIdempotencyKey) as exc_info:
        await _submit(service, graph, idempotency_key="same-key", agent_config=config_b)

    assert exc_info.value.existing_job is not None
    assert exc_info.value.existing_job.job_id == first.job_id
    await _drain_tasks(service)


@pytest.mark.asyncio
async def test_interrupt_sets_waiting_approval_locks_conversation_and_skips_job_completed() -> None:
    from langgraph.types import Interrupt

    holding_text = "Waiting for approval."
    approval_ev = TraceEvent(
        event_type=EventType.APPROVAL_REQUIRED.value,
        data={"approval_id": "apr_pause_1", "action": "send_invoice"},
    )
    holding_final = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={"message_id": "msg-hold-1", "text": holding_text, "citations": []},
    )
    service, graph = _make_service_graph(
        _stream_updates(
            {"approval_request": {"execution_trace": [approval_ev, holding_final]}},
            {"__interrupt__": (Interrupt(value={"approval_id": "apr_pause_1"}, id="int-1"),)},
        )
    )
    delta_count = len(list(_iter_text_deltas(holding_text)))
    events_task = asyncio.create_task(_collect_events(service.event_bus, 2 + delta_count))
    await asyncio.sleep(0)

    job = await _submit(service, graph, idempotency_key="k-pause")
    await _drain_tasks(service)
    events = await asyncio.wait_for(events_task, timeout=1)

    assert job.status is JobStatus.WAITING_APPROVAL
    assert job.approval_id == "apr_pause_1"
    assert job.finished_at is None
    assert job.error is None

    event_types = [e.type for e in events]
    assert event_types[0] is EventType.APPROVAL_REQUIRED
    assert EventType.MESSAGE_DELTA in event_types
    assert event_types[-1] is EventType.MESSAGE_FINAL
    assert EventType.JOB_COMPLETED not in event_types

    # Conversation remains locked while waiting for approval.
    with pytest.raises(ConversationBusy) as exc_info:
        await _submit(service, graph, idempotency_key="k-during-pause", content="Follow-up")
    assert exc_info.value.existing_job is not None
    assert exc_info.value.existing_job.job_id == job.job_id


@pytest.mark.asyncio
async def test_whatsapp_interrupt_suppresses_message_deltas_on_holding_reply() -> None:
    from langgraph.types import Interrupt

    approval_ev = TraceEvent(
        event_type=EventType.APPROVAL_REQUIRED.value,
        data={"approval_id": "apr_wa_1", "action": "send_invoice"},
    )
    holding_final = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={"message_id": "msg-wa-hold", "text": "Waiting for approval.", "citations": []},
    )
    service, graph = _make_service_graph(
        _stream_updates(
            {"approval_request": {"execution_trace": [approval_ev, holding_final]}},
            {"__interrupt__": (Interrupt(value={"approval_id": "apr_wa_1"}, id="int-wa"),)},
        )
    )
    events_task = asyncio.create_task(_collect_events(service.event_bus, 2))
    await asyncio.sleep(0)

    job = await _submit(service, graph, channel="whatsapp", idempotency_key="k-wa-pause")
    await _drain_tasks(service)
    events = await asyncio.wait_for(events_task, timeout=1)

    assert job.status is JobStatus.WAITING_APPROVAL
    assert job.approval_id == "apr_wa_1"
    assert [e.type for e in events] == [EventType.APPROVAL_REQUIRED, EventType.MESSAGE_FINAL]


@pytest.mark.asyncio
async def test_shutdown_preserves_waiting_approval_jobs_while_cancelling_running_jobs() -> None:
    from langgraph.types import Interrupt

    paused_service, paused_graph = _make_service_graph(
        _stream_updates(
            {"__interrupt__": (Interrupt(value={"approval_id": "apr_keep_1"}, id="int-keep"),)}
        )
    )
    paused_job = await _submit(
        paused_service, paused_graph, conversation_id="conv-paused", idempotency_key="k-keep"
    )
    await _drain_tasks(paused_service)
    assert paused_job.status is JobStatus.WAITING_APPROVAL

    gate = asyncio.Event()

    async def _forever(*_args, **_kwargs):
        await gate.wait()

    running_graph = _make_graph(_forever)
    # Also test mixed jobs in one MessageService instance.
    paused_service._graph = running_graph
    running_job = await _submit(
        paused_service, running_graph, conversation_id="conv-running", idempotency_key="k-run"
    )
    await asyncio.sleep(0)

    await paused_service.shutdown()

    assert paused_job.status is JobStatus.WAITING_APPROVAL
    assert paused_job.error is None
    assert paused_job.finished_at is None
    assert paused_job.approval_id == "apr_keep_1"
    stored_paused = await paused_service.get_job(
        WorkspaceContext(workspace_id="ws-1"), paused_job.job_id
    )
    assert stored_paused is not None
    assert stored_paused.status is JobStatus.WAITING_APPROVAL
    with pytest.raises(ConversationBusy) as busy_exc:
        await _submit(
            paused_service,
            paused_graph,
            conversation_id="conv-paused",
            idempotency_key="k-keep-after-shutdown",
        )
    assert busy_exc.value.existing_job is not None
    assert busy_exc.value.existing_job.job_id == paused_job.job_id

    assert running_job.status is JobStatus.FAILED
    assert running_job.error == ERROR_CANCELLED
    stored_running = await paused_service.get_job(
        WorkspaceContext(workspace_id="ws-1"), running_job.job_id
    )
    assert stored_running is not None
    assert stored_running.status is JobStatus.FAILED
    next_running_job = await _submit(
        paused_service,
        running_graph,
        conversation_id="conv-running",
        idempotency_key="k-run-after-shutdown",
    )
    assert next_running_job.job_id != running_job.job_id
    gate.set()
    await _drain_tasks(paused_service)


@pytest.mark.asyncio
async def test_real_graph_interrupt_inside_message_service_sets_waiting_approval() -> None:
    from pathlib import Path

    from felops.services.executor import Executor
    from felops.services.policy import PolicyEngine
    from tests.fakes.scripted_llm import ScriptedLLM, tool_step

    class _NoCallConnector:
        def __init__(self) -> None:
            self.called = False

        async def call(self, request, ctx):  # noqa: ANN001
            self.called = True
            raise AssertionError("Backend connector must not be called before approval")

    root = Path(__file__).resolve().parents[3]
    registry = ToolRegistry.from_files(
        root / "fixtures" / "catalog" / "catalog.json",
        root / "config" / "subagents",
    )
    connector = _NoCallConnector()
    llm = ScriptedLLM(
        [
            tool_step(
                "send_invoice",
                {
                    "invoice_number": "INV-2210",
                    "amount": 349.0,
                    "recipient_email": "sara.ali@example.com",
                    "order_number": "#1042",
                },
                call_id="call_svc_apr",
            )
        ]
    )
    graph = build_graph(
        llm=llm,
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=Executor(registry, connector),  # type: ignore[arg-type]
    )
    service = MessageService(graph, tool_registry=registry)
    cfg = AgentConfig(
        name="Support",
        instructions=AgentInstructions(role="Help customers."),
        tools=[AgentToolConfig(tool_id="send_invoice", requires_approval=True)],
    )

    job = await service.submit_message(
        _make_command(
            conversation_id="conv-real-int",
            idempotency_key="idem-real-int",
            content="Send invoice INV-2210 for 349 AED to sara.ali@example.com",
            agent_config=cfg,
        )
    )
    await _drain_tasks(service)

    assert not connector.called
    assert job.status is JobStatus.WAITING_APPROVAL
    assert job.approval_id is not None
    assert job.approval_id.startswith("apr_")
    assert job.finished_at is None
    events = list(service.event_bus._history[("ws-1", "conv-real-int")])
    types = [e.type for e in events]
    assert EventType.APPROVAL_REQUIRED in types
    assert EventType.MESSAGE_FINAL in types
    assert EventType.JOB_COMPLETED not in types
    approval_ev = next(e for e in events if e.type is EventType.APPROVAL_REQUIRED)
    assert approval_ev.data["approval_id"] == job.approval_id

    with pytest.raises(ConversationBusy):
        await service.submit_message(
            _make_command(
                conversation_id="conv-real-int",
                idempotency_key="idem-real-int-2",
                content="Hello again",
                agent_config=cfg,
            )
        )


@pytest.mark.asyncio
async def test_interrupt_followed_by_cancellation_preserves_waiting_approval() -> None:
    from langgraph.types import Interrupt

    interrupt_yielded = asyncio.Event()
    gate = asyncio.Event()

    async def _interrupt_then_wait(*_args, **_kwargs):
        interrupt = Interrupt(value={"approval_id": "apr_cancel_race"}, id="int-race")
        yield ("updates", {"__interrupt__": (interrupt,)})
        interrupt_yielded.set()
        await gate.wait()

    graph = _make_graph(_interrupt_then_wait)
    service = MessageService(graph)
    job = await _submit(
        service, graph, conversation_id="conv-cancel-race", idempotency_key="idem-cancel-race"
    )
    await asyncio.wait_for(interrupt_yielded.wait(), timeout=2.0)

    try:
        # Immediately upon observing __interrupt__, status and approval_id must be set
        # even before astream returns, and shutdown cancellation must not clobber them.
        assert job.status is JobStatus.WAITING_APPROVAL
        assert job.approval_id == "apr_cancel_race"

        await service.shutdown()

        assert job.status is JobStatus.WAITING_APPROVAL
        assert job.approval_id == "apr_cancel_race"
        assert job.error is None
        assert job.finished_at is None
        stored = await service.get_job(WorkspaceContext(workspace_id="ws-1"), job.job_id)
        assert stored is not None
        assert stored.status is JobStatus.WAITING_APPROVAL
        with pytest.raises(ConversationBusy) as exc_info:
            await _submit(
                service,
                graph,
                conversation_id="conv-cancel-race",
                idempotency_key="idem-cancel-race-busy",
            )
        assert exc_info.value.existing_job is not None
        assert exc_info.value.existing_job.job_id == job.job_id
    finally:
        gate.set()
        await _drain_tasks(service)


@pytest.mark.asyncio
async def test_non_approval_interrupt_does_not_lock_job_in_waiting_approval() -> None:
    from langgraph.types import Interrupt

    other_interrupt = Interrupt(value={"kind": "human_input"}, id="int-non-approval")
    service, graph = _make_service_graph(
        _stream_updates({"__interrupt__": (other_interrupt,)})
    )
    events_task = asyncio.create_task(
        _collect_events(service.event_bus, 1, conversation_id="conv-non-apr")
    )
    await asyncio.sleep(0)

    job = await _submit(
        service, graph, conversation_id="conv-non-apr", idempotency_key="idem-non-apr"
    )
    await _drain_tasks(service)
    (error_event,) = await asyncio.wait_for(events_task, timeout=1)

    assert job.status is JobStatus.FAILED
    assert job.error == ERROR_INTERNAL
    assert job.approval_id is None
    assert error_event.type is EventType.ERROR
    follow_up = await _submit(
        service, graph, conversation_id="conv-non-apr", idempotency_key="idem-non-apr-2"
    )
    assert follow_up.job_id != job.job_id
    await _drain_tasks(service)


@pytest.mark.asyncio
async def test_fresh_message_service_after_restart_blocks_new_turn_and_preserves_resume() -> None:
    from pathlib import Path

    from langgraph.types import Command

    from felops.domain.tools import ToolResult
    from felops.orchestrator.graph import make_thread_config
    from felops.services.executor import Executor
    from felops.services.policy import PolicyEngine
    from tests.fakes.scripted_llm import ScriptedLLM, answer_step, tool_step

    class _RecordingConnector:
        def __init__(self) -> None:
            self.calls: list[tuple[object, object]] = []

        async def call(self, request, ctx):  # noqa: ANN001
            self.calls.append((request, ctx))
            return ToolResult(status="succeeded", data={"invoice_id": "INV-2210", "status": "sent"})

    root = Path(__file__).resolve().parents[3]
    registry = ToolRegistry.from_files(
        root / "fixtures" / "catalog" / "catalog.json",
        root / "config" / "subagents",
    )
    connector = _RecordingConnector()
    llm = ScriptedLLM(
        [
            tool_step(
                "send_invoice",
                {
                    "invoice_number": "INV-2210",
                    "amount": 349.0,
                    "recipient_email": "sara.ali@example.com",
                    "order_number": "#1042",
                },
                call_id="call_restart_guard",
            ),
            answer_step("Invoice INV-2210 has been sent."),
        ]
    )
    graph = build_graph(
        llm=llm,
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=Executor(registry, connector),  # type: ignore[arg-type]
    )
    cfg = AgentConfig(
        name="Support",
        instructions=AgentInstructions(role="Help customers."),
        tools=[AgentToolConfig(tool_id="send_invoice", requires_approval=True)],
    )

    service1 = MessageService(graph, tool_registry=registry)
    job1 = await service1.submit_message(
        _make_command(
            conversation_id="conv-restart-guard",
            idempotency_key="idem-restart-1",
            content="Send invoice INV-2210",
            agent_config=cfg,
        )
    )
    await _drain_tasks(service1)
    assert job1.status is JobStatus.WAITING_APPROVAL
    assert job1.approval_id is not None
    assert connector.calls == []

    # Simulate process restart: new MessageService with empty repo on same checkpointer.
    service2 = MessageService(graph, tool_registry=registry)
    with pytest.raises(ConversationBusy) as exc_info:
        await service2.submit_message(
            _make_command(
                conversation_id="conv-restart-guard",
                idempotency_key="idem-restart-2",
                content="Another customer message after restart",
                agent_config=cfg,
            )
        )
    assert exc_info.value.existing_job is None
    assert exc_info.value.approval_id == job1.approval_id
    assert connector.calls == []

    # Checkpoint interrupt must still be intact so approval resume succeeds.
    thread_cfg = make_thread_config("ws-1", "conv-restart-guard")
    resumed = await graph.ainvoke(
        Command(resume={"decision": "approved", "approver_id": "usr_after_restart"}),
        config=thread_cfg,
    )
    assert len(connector.calls) == 1
    assert resumed["pending_approvals"][0].status.value == "approved"
    assert "INV-2210" in resumed["messages"][-1].content


@pytest.mark.asyncio
async def test_submit_message_fails_queued_job_if_task_creation_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = _make_graph()
    service = MessageService(graph)

    def _boom(coro, *args, **kwargs):
        coro.close()
        raise RuntimeError("cannot spawn task")

    monkeypatch.setattr(asyncio, "create_task", _boom)

    with pytest.raises(RuntimeError, match="cannot spawn task"):
        await _submit(service, graph, conversation_id="conv-task-fail", idempotency_key="k-fail")

    # Restore create_task and verify the conversation is no longer blocked by a stuck queued job.
    monkeypatch.undo()
    next_job = await _submit(
        service, graph, conversation_id="conv-task-fail", idempotency_key="k-ok"
    )
    assert next_job.status in {JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.DONE}
    await _drain_tasks(service)


@pytest.mark.asyncio
async def test_approval_required_is_published_only_after_waiting_approval_persists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langgraph.types import Interrupt

    from felops.services.jobs import InMemoryJobRepository

    timeline: list[tuple[str, str, str | None, str | None]] = []

    class _TrackingRepo(InMemoryJobRepository):
        async def transition(
            self,
            ctx: WorkspaceContext,
            job_id,
            to: JobStatus,
            *,
            error: str | None = None,
            approval_id: str | None = None,
        ) -> bool:
            ok = await super().transition(
                ctx, job_id, to, error=error, approval_id=approval_id
            )
            if ok:
                timeline.append(("transition", to.value, approval_id, None))
            return ok

    tracking_repo = _TrackingRepo()

    approval_ev = TraceEvent(
        event_type=EventType.APPROVAL_REQUIRED.value,
        data={"approval_id": "apr_order_1", "action": "send_invoice"},
    )
    holding_final = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={"message_id": "msg-order-1", "text": "Waiting for approval.", "citations": []},
    )
    graph = _make_graph(
        _stream_updates(
            {"approval_request": {"execution_trace": [approval_ev, holding_final]}},
            {"__interrupt__": (Interrupt(value={"approval_id": "apr_order_1"}, id="int-ord"),)},
        )
    )
    service = MessageService(graph, jobs=tracking_repo)
    orig_publish = service.event_bus.publish
    observed_at_publish: dict[str, object] = {}

    def _wrapped_publish(**kwargs):
        event_type = kwargs["event_type"]
        if event_type is EventType.APPROVAL_REQUIRED:
            stored = tracking_repo._jobs.get((kwargs["workspace_id"], kwargs["job_id"]))
            observed_at_publish["status"] = stored.status if stored is not None else None
            observed_at_publish["approval_id"] = stored.approval_id if stored is not None else None
            observed_at_publish["by_approval"] = next(
                (
                    j.job_id
                    for j in tracking_repo._jobs.values()
                    if j.approval_id == "apr_order_1"
                ),
                None,
            )
        timeline.append(
            (
                "publish",
                event_type.value,
                observed_at_publish.get("approval_id")  # type: ignore[arg-type]
                if event_type is EventType.APPROVAL_REQUIRED
                else None,
                None,
            )
        )
        return orig_publish(**kwargs)

    monkeypatch.setattr(service.event_bus, "publish", _wrapped_publish)
    job = await _submit(service, graph, channel="whatsapp", idempotency_key="k-b1-ok")
    await _drain_tasks(service)

    assert observed_at_publish["status"] is JobStatus.WAITING_APPROVAL
    assert observed_at_publish["approval_id"] == "apr_order_1"
    assert observed_at_publish["by_approval"] == job.job_id
    transition_idx = next(
        i for i, item in enumerate(timeline) if item[:2] == ("transition", "waiting_approval")
    )
    publish_idx = next(
        i for i, item in enumerate(timeline) if item[:2] == ("publish", "approval.required")
    )
    assert transition_idx < publish_idx


@pytest.mark.asyncio
async def test_failed_waiting_approval_transition_suppresses_approval_required_and_errors(
) -> None:
    from langgraph.types import Interrupt

    from felops.services.jobs import InMemoryJobRepository

    class _FailWaitingRepo(InMemoryJobRepository):
        async def transition(
            self,
            ctx: WorkspaceContext,
            job_id,
            to: JobStatus,
            *,
            error: str | None = None,
            approval_id: str | None = None,
        ) -> bool:
            if to is JobStatus.WAITING_APPROVAL:
                raise RuntimeError("db unavailable")
            return await super().transition(ctx, job_id, to, error=error, approval_id=approval_id)

    approval_ev = TraceEvent(
        event_type=EventType.APPROVAL_REQUIRED.value,
        data={"approval_id": "apr_fail_1", "action": "send_invoice"},
    )
    holding_final = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={"message_id": "msg-fail-1", "text": "Waiting for approval.", "citations": []},
    )
    graph = _make_graph(
        _stream_updates(
            {"approval_request": {"execution_trace": [approval_ev, holding_final]}},
            {"__interrupt__": (Interrupt(value={"approval_id": "apr_fail_1"}, id="int-fail"),)},
        )
    )
    service = MessageService(graph, jobs=_FailWaitingRepo())
    events_task = asyncio.create_task(_collect_events(service.event_bus, 1))
    await asyncio.sleep(0)

    job = await _submit(service, graph, idempotency_key="k-b1-fail")
    await _drain_tasks(service)
    (err_ev,) = await asyncio.wait_for(events_task, timeout=1)

    assert err_ev.type is EventType.ERROR
    assert job.status is JobStatus.FAILED
    history = service.event_bus._history.get(("ws-1", "conv-1"), ())
    assert not any(e.type is EventType.APPROVAL_REQUIRED for e in history)
    assert not any(e.type is EventType.MESSAGE_FINAL for e in history)


@pytest.mark.asyncio
async def test_waiting_approval_blocks_new_message_across_service_restart_via_shared_repo() -> None:
    from langgraph.types import Interrupt

    from felops.services.jobs import InMemoryJobRepository

    shared_repo = InMemoryJobRepository()
    graph1 = _make_graph(
        _stream_updates(
            {"__interrupt__": (Interrupt(value={"approval_id": "apr_repo_1"}, id="int-r1"),)}
        )
    )
    service1 = MessageService(graph1, jobs=shared_repo)
    job1 = await _submit(
        service1, graph1, conversation_id="conv-shared", idempotency_key="idem-shared-1"
    )
    await _drain_tasks(service1)
    assert job1.status is JobStatus.WAITING_APPROVAL
    await service1.shutdown()

    # Simulate restart with a new MessageService instance backed by the same JobRepository.
    graph2 = _make_graph()
    service2 = MessageService(graph2, jobs=shared_repo)
    with pytest.raises(DuplicateIdempotencyKey) as dup_exc:
        await _submit(
            service2, graph2, conversation_id="conv-shared", idempotency_key="idem-shared-1"
        )
    assert dup_exc.value.existing_job.job_id == job1.job_id

    with pytest.raises(ConversationBusy) as busy_exc:
        await _submit(
            service2, graph2, conversation_id="conv-shared", idempotency_key="idem-shared-2"
        )
    assert busy_exc.value.existing_job is not None
    assert busy_exc.value.existing_job.job_id == job1.job_id
    assert busy_exc.value.approval_id == "apr_repo_1"


@pytest.mark.asyncio
async def test_explicit_task_cancel_after_interrupt_preserves_waiting_approval() -> None:
    from langgraph.types import Interrupt

    paused_ready = asyncio.Event()
    gate = asyncio.Event()

    async def _interrupt_and_hang(*_args, **_kwargs):
        yield (
            "updates",
            {"__interrupt__": (Interrupt(value={"approval_id": "apr_task_cancel"}, id="int-tc"),)},
        )
        paused_ready.set()
        await gate.wait()

    graph = _make_graph(_interrupt_and_hang)
    service = MessageService(graph)
    job = await _submit(service, graph, conversation_id="conv-tc", idempotency_key="k-tc")
    await asyncio.wait_for(paused_ready.wait(), timeout=2.0)

    task = next(iter(service._tasks))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert job.status is JobStatus.WAITING_APPROVAL
    assert job.approval_id == "apr_task_cancel"
    assert job.finished_at is None
    stored = await service.get_job(WorkspaceContext(workspace_id="ws-1"), job.job_id)
    assert stored is not None
    assert stored.status is JobStatus.WAITING_APPROVAL
    assert stored.error is None


@pytest.mark.asyncio
async def test_db_error_during_failed_transition_still_publishes_error_event() -> None:
    from felops.services.jobs import InMemoryJobRepository

    class _FailOnFailedRepo(InMemoryJobRepository):
        async def transition(
            self,
            ctx: WorkspaceContext,
            job_id,
            to: JobStatus,
            *,
            error: str | None = None,
            approval_id: str | None = None,
        ) -> bool:
            if to is JobStatus.FAILED:
                raise RuntimeError("db offline")
            return await super().transition(ctx, job_id, to, error=error, approval_id=approval_id)

    graph = _make_graph(RuntimeError("graph boom"))
    service = MessageService(graph, jobs=_FailOnFailedRepo())
    events_task = asyncio.create_task(_collect_events(service.event_bus, 1))
    await asyncio.sleep(0)

    await _submit(service, graph, idempotency_key="k-err-db")
    await _drain_tasks(service)
    (event,) = await asyncio.wait_for(events_task, timeout=1)

    assert event.type is EventType.ERROR
    assert event.data["code"] == ERROR_INTERNAL


@pytest.mark.asyncio
async def test_db_error_during_task_spawn_cleanup_does_not_mask_original_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from felops.services.jobs import InMemoryJobRepository

    class _FailOnFailedRepo(InMemoryJobRepository):
        async def transition(
            self,
            ctx: WorkspaceContext,
            job_id,
            to: JobStatus,
            *,
            error: str | None = None,
            approval_id: str | None = None,
        ) -> bool:
            if to is JobStatus.FAILED:
                raise RuntimeError("db cleanup failed")
            return await super().transition(ctx, job_id, to, error=error, approval_id=approval_id)

    graph = _make_graph()
    service = MessageService(graph, jobs=_FailOnFailedRepo())

    def _boom(coro, *args, **kwargs):
        coro.close()
        raise RuntimeError("cannot spawn task")

    monkeypatch.setattr(asyncio, "create_task", _boom)
    with pytest.raises(RuntimeError, match="cannot spawn task"):
        await _submit(service, graph, conversation_id="conv-db-mask", idempotency_key="k-mask")


@pytest.mark.asyncio
async def test_failed_done_transition_suppresses_job_completed() -> None:
    from felops.services.jobs import InMemoryJobRepository

    class _DenyDoneRepo(InMemoryJobRepository):
        async def transition(
            self,
            ctx: WorkspaceContext,
            job_id,
            to: JobStatus,
            *,
            error: str | None = None,
            approval_id: str | None = None,
        ) -> bool:
            if to is JobStatus.DONE:
                return False
            return await super().transition(ctx, job_id, to, error=error, approval_id=approval_id)

    final = TraceEvent(event_type=EventType.MESSAGE_FINAL.value, data={"text": "Finished."})
    graph = _make_graph(_stream_updates({"responder": {"execution_trace": [final]}}))
    service = MessageService(graph, jobs=_DenyDoneRepo())
    events_task = asyncio.create_task(_collect_events(service.event_bus, 1))
    await asyncio.sleep(0)

    await _submit(service, graph, channel="whatsapp", idempotency_key="k-deny-done")
    await _drain_tasks(service)
    (final_ev,) = await asyncio.wait_for(events_task, timeout=1)

    assert final_ev.type is EventType.MESSAGE_FINAL
    history = service.event_bus._history.get(("ws-1", "conv-1"), ())
    assert not any(e.type is EventType.JOB_COMPLETED for e in history)


@pytest.mark.asyncio
async def test_emit_node_updates_skips_interrupt_key() -> None:
    service, graph = _make_service_graph()
    job = await _submit(service, graph, idempotency_key="k-skip-int")
    await _drain_tasks(service)

    bad_ev = TraceEvent(event_type=EventType.ERROR.value, data={"code": "should_skip"})
    final_ev = TraceEvent(event_type=EventType.MESSAGE_FINAL.value, data={"text": "Ok"})
    final_published = service._emit_node_updates(
        job,
        "whatsapp",
        {
            "__interrupt__": {"execution_trace": [bad_ev]},
            "responder": {"execution_trace": [final_ev]},
        },
        DEFAULT_SUB_AGENT_ID,
    )
    assert final_published is True
    history = service.event_bus._history.get(("ws-1", "conv-1"), ())
    types = [e.type for e in history]
    assert EventType.ERROR not in types
    assert EventType.MESSAGE_FINAL in types


@pytest.mark.asyncio
async def test_checkpointerless_compiled_graph_completes_without_aget_state_crash() -> None:
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph

    class _MiniState(TypedDict, total=False):
        execution_trace: list[TraceEvent]

    builder = StateGraph(_MiniState)

    def ok_node(_state: _MiniState) -> _MiniState:
        return {
            "execution_trace": [
                TraceEvent(event_type=EventType.MESSAGE_FINAL.value, data={"text": "No cp"})
            ]
        }

    builder.add_node("ok", ok_node)
    builder.add_edge(START, "ok")
    builder.add_edge("ok", END)
    graph = builder.compile(checkpointer=None)

    service = MessageService(graph)
    events_task = asyncio.create_task(_collect_events(service.event_bus, 2))
    await asyncio.sleep(0)

    job = await service.submit_message(_make_command(channel="whatsapp", idempotency_key="k-nocp"))
    await _drain_tasks(service)
    events = await asyncio.wait_for(events_task, timeout=1)

    assert job.status is JobStatus.DONE
    assert [e.type for e in events] == [EventType.MESSAGE_FINAL, EventType.JOB_COMPLETED]


# ---------------------------------------------------------------------------
# ConversationManager integration (Task 4.2)
# ---------------------------------------------------------------------------


class _RecordingWebhookSender:
    def __init__(self) -> None:
        self.events: list[EventEnvelope] = []

    async def send(self, envelope: EventEnvelope) -> bool:
        self.events.append(envelope)
        return True


class _RecordingLLM(StubLLMProvider):
    def __init__(self, answer: str = "Standard delivery costs AED 25.") -> None:
        super().__init__()
        self.answer = answer
        self.requests: list[object] = []

    async def complete(self, req):  # noqa: ANN001
        self.requests.append(req)
        return await super().complete(req)

    async def stream(self, req):  # noqa: ANN001
        import json

        self.requests.append(req)
        yield LLMChunk(
            delta=json.dumps(
                {
                    "answer": self.answer,
                    "confidence": 0.95,
                    "citations": [1],
                }
            )
        )
        yield LLMChunk(finish_reason="stop")


@pytest.mark.asyncio
async def test_human_control_silence_preserves_history_and_resume_restores_context() -> None:
    from langchain_core.messages import AIMessage

    from felops.domain.conversation import ConversationMode
    from felops.orchestrator.graph import make_thread_config
    from felops.services.conversation_manager import ConversationManager

    ctx = WorkspaceContext(workspace_id="ws-1")
    cm = ConversationManager()
    sender = _RecordingWebhookSender()
    retriever = FakeRetriever(
        [
            RetrievedChunk(
                chunk_id="c1",
                source_id="s1",
                content="Standard delivery costs AED 25.",
                score=0.95,
                metadata={"source_name": "Shipping"},
            )
        ]
    )
    llm = _RecordingLLM()
    tool_calls: list[str] = []

    class _CountingToolExecutor:
        async def execute(self, *args, **kwargs):  # noqa: ANN002, ANN003
            tool_calls.append("called")
            raise AssertionError("tool executor must not be called during human_control")

    graph = build_graph(
        llm=llm,
        retriever=retriever,
        tool_executor=_CountingToolExecutor(),  # type: ignore[arg-type]
        guardrails_block_predicate=lambda _text: True,
        conversation_manager=cm,
    )
    service = MessageService(graph, event_sender=sender, conversation_manager=cm)

    await cm.set_mode(ctx, "conv-hc", ConversationMode.HUMAN_CONTROL, actor="operator-1")
    job1 = await service.submit_message(
        _make_command(
            conversation_id="conv-hc",
            idempotency_key="hc-1",
            content="My order #1042 arrived damaged",
            sender=JobSender(id="cus-1", name="Sara"),
        )
    )
    await _drain_tasks(service)

    assert job1.status is JobStatus.DONE
    assert llm.requests == []
    assert retriever.calls == []
    assert tool_calls == []

    history = service.event_bus._history.get(("ws-1", "conv-hc"), ())
    assert not any(
        e.type in {EventType.MESSAGE_DELTA, EventType.MESSAGE_FINAL, EventType.HANDOFF_REQUESTED}
        for e in history
    )
    assert [e.type for e in sender.events] == [EventType.JOB_COMPLETED]
    assert sender.events[0].data == {"status": "done"}
    assert sender.events[0].job_id == job1.job_id

    thread_cfg = make_thread_config("ws-1", "conv-hc")
    snapshot = await graph.aget_state(thread_cfg)
    assert not any(isinstance(m, AIMessage) for m in snapshot.values["messages"])
    assert [m.content for m in snapshot.values["messages"] if isinstance(m, HumanMessage)] == [
        "My order #1042 arrived damaged"
    ]

    bound_thread = await cm.get_thread_for_job(ctx, job1.job_id)
    assert bound_thread is not None
    assert bound_thread.conversation_id == "conv-hc"
    assert bound_thread.last_job_id == job1.job_id

    # One-way MVP contract §8: human_control cannot return to active; thread stays silent.
    from felops.domain.conversation import InvalidModeTransitionError

    with pytest.raises(InvalidModeTransitionError):
        await cm.set_mode(ctx, "conv-hc", ConversationMode.ACTIVE, actor="operator-1")
    hc_thread = await cm.get_thread(ctx, "conv-hc")
    assert hc_thread is not None
    assert hc_thread.mode is ConversationMode.HUMAN_CONTROL

    # Transitioning human_control -> closed succeeds and stays silent.
    closed_thread = await cm.set_mode(ctx, "conv-hc", ConversationMode.CLOSED)
    assert closed_thread.mode is ConversationMode.CLOSED
    assert closed_thread.mode_updated_by is None
    job2 = await service.submit_message(
        _make_command(
            conversation_id="conv-hc",
            idempotency_key="hc-2",
            content="How much does standard delivery cost?",
        )
    )
    await _drain_tasks(service)

    assert job2.status is JobStatus.DONE
    assert llm.requests == []
    assert retriever.calls == []
    hc_snapshot = await graph.aget_state(thread_cfg)
    assert [
        m.content for m in hc_snapshot.values["messages"] if isinstance(m, HumanMessage)
    ] == [
        "My order #1042 arrived damaged",
        "How much does standard delivery cost?",
    ]
    assert not any(isinstance(m, AIMessage) for m in hc_snapshot.values["messages"])
    bound_after_close = await cm.get_thread_for_job(ctx, job2.job_id)
    assert bound_after_close is not None
    assert bound_after_close.conversation_id == "conv-hc"
    assert bound_after_close.last_job_id == job2.job_id


@pytest.mark.asyncio
async def test_handoff_requested_persists_assistance_before_sse_publish_and_respects_takeover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from felops.domain.conversation import ConversationMode
    from felops.services.conversation_manager import ConversationManager

    ctx = WorkspaceContext(workspace_id="ws-1")
    cm = ConversationManager()
    handoff_ev = TraceEvent(
        event_type=EventType.HANDOFF_REQUESTED.value,
        data={"reason": "assistance_requested"},
    )
    final_ev = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={"message_id": "msg-handoff-1", "text": "Connecting you.", "citations": []},
    )
    graph = _make_graph(
        _stream_updates({"responder": {"execution_trace": [handoff_ev, final_ev]}})
    )
    service = MessageService(graph, conversation_manager=cm)
    observed: dict[str, object] = {}
    orig_publish = service.event_bus.publish

    def _capture_publish(**kwargs):
        if kwargs["event_type"] is EventType.HANDOFF_REQUESTED:
            conv_id = kwargs["conversation_id"]
            thread = cm.repository._threads.get((kwargs["workspace_id"], conv_id))
            observed[conv_id] = thread.mode if thread is not None else None
        return orig_publish(**kwargs)

    monkeypatch.setattr(service.event_bus, "publish", _capture_publish)

    # Active -> assistance_requested strictly before SSE publish.
    await service.submit_message(
        _make_command(conversation_id="conv-ho-active", idempotency_key="ho-1")
    )
    await _drain_tasks(service)
    assert observed["conv-ho-active"] is ConversationMode.ASSISTANCE_REQUESTED

    # Never overwrite human_control or closed, and suppress handoff/reply on SSE.
    for conv_id, initial_mode, key in (
        ("conv-ho-hc", ConversationMode.HUMAN_CONTROL, "ho-2"),
        ("conv-ho-closed", ConversationMode.CLOSED, "ho-3"),
    ):
        await cm.set_mode(ctx, conv_id, initial_mode, actor="operator-1")
        await service.submit_message(
            _make_command(conversation_id=conv_id, idempotency_key=key)
        )
        await _drain_tasks(service)
        assert conv_id not in observed
        stored = await cm.get_thread(ctx, conv_id)
        assert stored is not None
        assert stored.mode is initial_mode
        history = service.event_bus._history.get(("ws-1", conv_id), ())
        assert not any(
            e.type in {EventType.HANDOFF_REQUESTED, EventType.MESSAGE_FINAL}
            for e in history
        )


@pytest.mark.asyncio
async def test_closed_mode_silences_and_reopens_cleanly() -> None:
    from langchain_core.messages import AIMessage

    from felops.domain.conversation import ConversationMode
    from felops.orchestrator.graph import make_thread_config
    from felops.services.conversation_manager import ConversationManager

    ctx = WorkspaceContext(workspace_id="ws-1")
    cm = ConversationManager()
    sender = _RecordingWebhookSender()
    llm = _RecordingLLM()
    retriever = FakeRetriever(
        [
            RetrievedChunk(
                chunk_id="c1",
                source_id="s1",
                content="Returns are accepted within 14 days.",
                score=0.95,
                metadata={"source_name": "Returns"},
            )
        ]
    )
    graph = build_graph(llm=llm, retriever=retriever, conversation_manager=cm)
    service = MessageService(graph, event_sender=sender, conversation_manager=cm)

    await cm.set_mode(ctx, "conv-closed", ConversationMode.CLOSED, actor="operator-1")
    job1 = await service.submit_message(
        _make_command(
            conversation_id="conv-closed",
            idempotency_key="closed-1",
            content="Is my return still valid?",
        )
    )
    await _drain_tasks(service)

    assert job1.status is JobStatus.DONE
    assert llm.requests == []
    assert retriever.calls == []
    assert [e.type for e in sender.events] == [EventType.JOB_COMPLETED]
    assert sender.events[0].data == {"status": "done"}
    history_closed = service.event_bus._history.get(("ws-1", "conv-closed"), ())
    assert not any(e.type is EventType.MESSAGE_FINAL for e in history_closed)
    bound_closed = await cm.get_thread_for_job(ctx, job1.job_id)
    assert bound_closed is not None
    assert bound_closed.conversation_id == "conv-closed"
    thread_cfg = make_thread_config("ws-1", "conv-closed")
    snapshot_closed = await graph.aget_state(thread_cfg)
    assert [
        m.content for m in snapshot_closed.values["messages"] if isinstance(m, HumanMessage)
    ] == ["Is my return still valid?"]
    assert not any(isinstance(m, AIMessage) for m in snapshot_closed.values["messages"])

    # One-way MVP contract §8: closed is terminal (cannot return to active or human_control).
    from felops.domain.conversation import InvalidModeTransitionError

    for target in (ConversationMode.ACTIVE, ConversationMode.HUMAN_CONTROL):
        with pytest.raises(InvalidModeTransitionError):
            await cm.set_mode(ctx, "conv-closed", target, actor="operator-1")
    still_closed = await cm.get_thread(ctx, "conv-closed")
    assert still_closed is not None
    assert still_closed.mode is ConversationMode.CLOSED

    # ASSISTANCE_REQUESTED can still dismiss back to ACTIVE before human takeover.
    await cm.request_assistance(ctx, "conv-dismiss", actor="system")
    dismissed = await cm.set_mode(ctx, "conv-dismiss", ConversationMode.ACTIVE)
    assert dismissed.mode is ConversationMode.ACTIVE
    assert dismissed.mode_updated_by is None
    job2 = await service.submit_message(
        _make_command(
            conversation_id="conv-dismiss",
            idempotency_key="closed-2",
            content="What is your return policy?",
        )
    )
    await _drain_tasks(service)

    assert job2.status is JobStatus.DONE
    assert len(llm.requests) == 1
    bound_dismissed = await cm.get_thread_for_job(ctx, job2.job_id)
    assert bound_dismissed is not None
    assert bound_dismissed.conversation_id == "conv-dismiss"
    assert bound_dismissed.last_job_id == job2.job_id
    snapshot_reopened = await graph.aget_state(make_thread_config("ws-1", "conv-dismiss"))
    assert [
        m.content for m in snapshot_reopened.values["messages"] if isinstance(m, HumanMessage)
    ] == ["What is your return policy?"]
    assert (
        len([m for m in snapshot_reopened.values["messages"] if isinstance(m, AIMessage)])
        == 1
    )


@pytest.mark.asyncio
async def test_duplicate_key_and_busy_do_not_overwrite_thread_job_binding() -> None:
    from felops.services.conversation_manager import ConversationManager

    ctx = WorkspaceContext(workspace_id="ws-1")
    cm = ConversationManager()
    gate = asyncio.Event()

    async def _slow(*_args, **_kwargs):
        await gate.wait()

    graph = _make_graph(_slow)
    service = MessageService(graph, conversation_manager=cm)

    job1 = await service.submit_message(
        _make_command(
            conversation_id="conv-idem",
            idempotency_key="idem-first",
            content="First message",
        )
    )
    with pytest.raises(ConversationBusy):
        await service.submit_message(
            _make_command(
                conversation_id="conv-idem",
                idempotency_key="idem-busy",
                content="Busy rejected message",
            )
        )
    with pytest.raises(DuplicateIdempotencyKey):
        await service.submit_message(
            _make_command(
                conversation_id="conv-idem",
                idempotency_key="idem-first",
                content="Duplicate key message",
            )
        )
    gate.set()
    await _drain_tasks(service)

    thread = await cm.get_thread(ctx, "conv-idem")
    assert thread is not None
    assert thread.last_job_id == job1.job_id
    bound = await cm.get_thread_for_job(ctx, job1.job_id)
    assert bound is not None
    assert bound.conversation_id == "conv-idem"


@pytest.mark.asyncio
async def test_approval_holding_reply_and_resume_job_binding_persist_in_conversation() -> None:
    from pathlib import Path

    from langchain_core.messages import AIMessage

    from felops.domain.tools import ToolResult
    from felops.orchestrator.graph import make_thread_config
    from felops.services.conversation_manager import ConversationManager
    from felops.services.executor import Executor
    from felops.services.message_service import ResumeApprovalCommand
    from felops.services.policy import PolicyEngine
    from tests.fakes.scripted_llm import ScriptedLLM, answer_step, tool_step

    class _OkConnector:
        async def call(self, _request, _ctx):  # noqa: ANN001
            return ToolResult(status="succeeded", data={"invoice_id": "INV-2210", "status": "sent"})

    root = Path(__file__).resolve().parents[3]
    registry = ToolRegistry.from_files(
        root / "fixtures" / "catalog" / "catalog.json",
        root / "config" / "subagents",
    )
    llm = ScriptedLLM(
        [
            tool_step(
                "send_invoice",
                {
                    "invoice_number": "INV-2210",
                    "amount": 349.0,
                    "recipient_email": "sara.ali@example.com",
                    "order_number": "#1042",
                },
                call_id="call_cm_apr",
            ),
            answer_step("Invoice INV-2210 has been sent."),
        ]
    )
    cm = ConversationManager()
    graph = build_graph(
        llm=llm,
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=Executor(registry, _OkConnector()),  # type: ignore[arg-type]
        conversation_manager=cm,
    )
    service = MessageService(graph, tool_registry=registry, conversation_manager=cm)
    cfg = AgentConfig(
        name="Support",
        instructions=AgentInstructions(role="Help customers."),
        tools=[AgentToolConfig(tool_id="send_invoice", requires_approval=True)],
    )
    ctx = WorkspaceContext(workspace_id="ws-1")

    job1 = await service.submit_message(
        _make_command(
            conversation_id="conv-cm-apr",
            idempotency_key="idem-cm-apr-1",
            content="Send invoice INV-2210",
            agent_config=cfg,
        )
    )
    await _drain_tasks(service)
    assert job1.status is JobStatus.WAITING_APPROVAL
    assert job1.approval_id is not None

    thread_after_pause = await cm.get_thread_for_job(ctx, job1.job_id)
    assert thread_after_pause is not None
    assert thread_after_pause.conversation_id == "conv-cm-apr"

    thread_cfg = make_thread_config("ws-1", "conv-cm-apr")
    snapshot_after_pause = await graph.aget_state(thread_cfg)
    assert [
        m.content for m in snapshot_after_pause.values["messages"] if isinstance(m, HumanMessage)
    ] == ["Send invoice INV-2210"]
    ai_after_pause = [
        m for m in snapshot_after_pause.values["messages"] if isinstance(m, AIMessage)
    ]
    assert len(ai_after_pause) >= 1
    assert "approval" in ai_after_pause[-1].content.lower()

    resume_job = await service.resume_approval(
        ResumeApprovalCommand(
            workspace=ctx,
            approval_id=job1.approval_id,
            decision="approved",
            approver_id="usr_mgr_1",
            agent_config=cfg,
        )
    )
    await _drain_tasks(service)
    assert resume_job.status is JobStatus.DONE

    thread_after_resume = await cm.get_thread_for_job(ctx, resume_job.job_id)
    assert thread_after_resume is not None
    assert thread_after_resume.conversation_id == "conv-cm-apr"
    assert thread_after_resume.last_job_id == resume_job.job_id

    snapshot_after_resume = await graph.aget_state(thread_cfg)
    ai_after_resume = [
        m for m in snapshot_after_resume.values["messages"] if isinstance(m, AIMessage)
    ]
    assert len(ai_after_resume) >= len(ai_after_pause) + 1
    assert "INV-2210" in ai_after_resume[-1].content


@pytest.mark.asyncio
async def test_run_graph_job_refreshes_live_mode_after_202_before_streaming() -> None:
    from felops.domain.conversation import ConversationMode
    from felops.services.conversation_manager import ConversationManager
    from felops.services.jobs import InMemoryJobRepository

    cm = ConversationManager()

    class _SwitchToTakeoverOnRunningRepo(InMemoryJobRepository):
        async def transition(
            self,
            ctx: WorkspaceContext,
            job_id,
            to: JobStatus,
            *,
            error: str | None = None,
            approval_id: str | None = None,
        ) -> bool:
            ok = await super().transition(
                ctx, job_id, to, error=error, approval_id=approval_id
            )
            if ok and to is JobStatus.RUNNING:
                await cm.set_mode(
                    ctx, "conv-race", ConversationMode.HUMAN_CONTROL, actor="op-race"
                )
            return ok

    llm = _RecordingLLM()
    retriever = FakeRetriever()
    graph = build_graph(llm=llm, retriever=retriever, conversation_manager=cm)
    service = MessageService(
        graph,
        jobs=_SwitchToTakeoverOnRunningRepo(),
        conversation_manager=cm,
    )
    job = await service.submit_message(
        _make_command(
            conversation_id="conv-race",
            idempotency_key="race-1",
            content="Where is my package?",
        )
    )
    await _drain_tasks(service)

    assert job.status is JobStatus.DONE
    assert llm.requests == []
    assert retriever.calls == []
    history = service.event_bus._history.get(("ws-1", "conv-race"), ())
    assert not any(e.type is EventType.MESSAGE_FINAL for e in history)


@pytest.mark.asyncio
async def test_conversation_manager_failures_in_run_graph_job_are_fail_soft(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from felops.services.conversation_manager import ConversationManager

    class _FailingCM(ConversationManager):
        def __init__(self) -> None:
            super().__init__()
            self.get_thread_calls = 0

        async def get_thread(self, ctx, conversation_id):  # noqa: ANN001
            self.get_thread_calls += 1
            raise RuntimeError("secret-get-thread-detail")

        async def request_assistance(  # noqa: ANN001
            self, ctx, conversation_id, *, actor="system", agent_id=None
        ):
            raise RuntimeError("secret-assistance-detail")

    handoff_ev = TraceEvent(
        event_type=EventType.HANDOFF_REQUESTED.value,
        data={"reason": "low_confidence"},
    )
    final_ev = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={"message_id": "msg-fs-1", "text": "Fallback reply.", "citations": []},
    )
    graph = _make_graph(
        _stream_updates({"responder": {"execution_trace": [handoff_ev, final_ev]}})
    )
    failing_cm = _FailingCM()
    service = MessageService(graph, conversation_manager=failing_cm)
    caplog.set_level(logging.WARNING)

    job = await service.submit_message(
        _make_command(
            conversation_id="conv-failsoft",
            idempotency_key="fs-1",
            channel="whatsapp",
        )
    )
    await _drain_tasks(service)

    assert failing_cm.get_thread_calls >= 2
    assert job.status is JobStatus.DONE
    history = service.event_bus._history.get(("ws-1", "conv-failsoft"), ())
    assert [e.type for e in history] == [
        EventType.HANDOFF_REQUESTED,
        EventType.MESSAGE_FINAL,
        EventType.JOB_COMPLETED,
    ]
    assert "RuntimeError" in caplog.text
    assert "secret-get-thread-detail" not in caplog.text
    assert "secret-assistance-detail" not in caplog.text


@pytest.mark.asyncio
async def test_submit_message_cancellation_during_conversation_bind_job_fails_job_and_unlocks() -> (
    None
):
    from felops.services.conversation_manager import ConversationManager
    from felops.services.message_service import ERROR_CANCELLED

    entered_bind = asyncio.Event()
    never_release = asyncio.Event()
    block_bind = True

    class _BlockingBindJobCM(ConversationManager):
        async def bind_job(  # noqa: ANN001
            self,
            ctx,
            conversation_id,
            job_id,
            *,
            agent_id=None,
        ):
            if block_bind:
                entered_bind.set()
                await never_release.wait()
            return await super().bind_job(
                ctx,
                conversation_id,
                job_id,
                agent_id=agent_id,
            )

    graph = _make_graph(_stream_updates({"responder": {"execution_trace": []}}))
    service = MessageService(graph, conversation_manager=_BlockingBindJobCM())

    submit_task = asyncio.create_task(
        service.submit_message(
            _make_command(conversation_id="conv-cancel-submit", idempotency_key="cs-1")
        )
    )
    await asyncio.wait_for(entered_bind.wait(), timeout=1)
    submit_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await submit_task

    created_jobs = list(service._jobs._jobs.values())
    assert len(created_jobs) == 1
    cancelled_job = created_jobs[0]
    assert cancelled_job.status is JobStatus.FAILED
    assert cancelled_job.error == ERROR_CANCELLED
    assert service._in_flight_jobs == {}
    assert service._tasks_by_job == {}

    block_bind = False
    next_job = await service.submit_message(
        _make_command(conversation_id="conv-cancel-submit", idempotency_key="cs-2")
    )
    await _drain_tasks(service)
    assert next_job.job_id != cancelled_job.job_id
    assert next_job.status is JobStatus.DONE


@pytest.mark.asyncio
async def test_submit_message_error_during_bind_job_fails_and_unlocks() -> None:
    from felops.services.conversation_manager import ConversationManager
    from felops.services.message_service import ERROR_INTERNAL

    fail_bind = True

    class _FailingBindJobCM(ConversationManager):
        async def bind_job(  # noqa: ANN001
            self,
            ctx,
            conversation_id,
            job_id,
            *,
            agent_id=None,
        ):
            if fail_bind:
                raise RuntimeError("bind failed")
            return await super().bind_job(
                ctx,
                conversation_id,
                job_id,
                agent_id=agent_id,
            )

    graph = _make_graph(_stream_updates({"responder": {"execution_trace": []}}))
    service = MessageService(graph, conversation_manager=_FailingBindJobCM())

    with pytest.raises(RuntimeError, match="bind failed"):
        await service.submit_message(
            _make_command(conversation_id="conv-error-submit", idempotency_key="es-1")
        )

    created_jobs = list(service._jobs._jobs.values())
    assert len(created_jobs) == 1
    failed_job = created_jobs[0]
    assert failed_job.status is JobStatus.FAILED
    assert failed_job.error == ERROR_INTERNAL
    assert service._in_flight_jobs == {}
    assert service._tasks_by_job == {}

    fail_bind = False
    next_job = await service.submit_message(
        _make_command(conversation_id="conv-error-submit", idempotency_key="es-2")
    )
    await _drain_tasks(service)
    assert next_job.job_id != failed_job.job_id
    assert next_job.status is JobStatus.DONE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "takeover_mode", [ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED]
)
async def test_in_flight_takeover_suppresses_reply_deltas_and_handoff(
    takeover_mode: ConversationMode,
) -> None:
    from langchain_core.messages import AIMessage

    from felops.orchestrator.graph import make_thread_config
    from felops.services.conversation_manager import ConversationManager

    ctx = WorkspaceContext(workspace_id="ws-1")
    cm = ConversationManager()
    sender = _RecordingWebhookSender()

    class _TakeoverDuringLLM(_RecordingLLM):
        async def stream(self, req):  # noqa: ANN001
            await cm.set_mode(ctx, "conv-inflight", takeover_mode, actor="op-midflight")
            async for chunk in super().stream(req):
                yield chunk

    retriever = FakeRetriever(
        [
            RetrievedChunk(
                chunk_id="c1",
                source_id="s1",
                content="Standard delivery costs AED 25.",
                score=0.95,
                metadata={"source_name": "Shipping"},
            )
        ]
    )
    graph = build_graph(
        llm=_TakeoverDuringLLM(),
        retriever=retriever,
        conversation_manager=cm,
    )
    service = MessageService(graph, event_sender=sender, conversation_manager=cm)

    job = await service.submit_message(
        _make_command(
            conversation_id="conv-inflight",
            idempotency_key=f"inflight-{takeover_mode.value}",
            content="How much does delivery cost?",
        )
    )
    await _drain_tasks(service)

    assert job.status is JobStatus.DONE
    assert [e.type for e in sender.events] == [EventType.JOB_COMPLETED]
    assert sender.events[0].data == {"status": "done"}
    history = service.event_bus._history.get(("ws-1", "conv-inflight"), ())
    assert not any(
        e.type
        in {
            EventType.MESSAGE_DELTA,
            EventType.MESSAGE_FINAL,
            EventType.HANDOFF_REQUESTED,
        }
        for e in history
    )
    snapshot = await graph.aget_state(make_thread_config("ws-1", "conv-inflight"))
    assert snapshot.values["conversation_mode"] == takeover_mode.value
    assert not any(isinstance(m, AIMessage) for m in snapshot.values["messages"])

    # Direct stream emitting custom dict delta, TraceEvent delta, handoff.requested,
    # and message.final after takeover must also be suppressed by run_graph_job().
    cm2 = ConversationManager()
    sender2 = _RecordingWebhookSender()
    conv2 = f"conv-stream-{takeover_mode.value}"

    async def _stream_after_takeover(*_args, **_kwargs):
        await cm2.set_mode(ctx, conv2, takeover_mode, actor="op-stream")
        yield ("custom", {"text": "dict delta "})
        yield (
            "custom",
            TraceEvent(
                event_type=EventType.MESSAGE_DELTA.value,
                data={"text": "trace delta "},
            ),
        )
        yield (
            "updates",
            {
                "responder": {
                    "execution_trace": [
                        TraceEvent(
                            event_type=EventType.HANDOFF_REQUESTED.value,
                            data={"reason": "assistance_requested"},
                        ),
                        TraceEvent(
                            event_type=EventType.MESSAGE_FINAL.value,
                            data={
                                "message_id": "msg-suppressed",
                                "text": "Should not leak",
                                "citations": [],
                            },
                        ),
                    ]
                }
            },
        )

    service2 = MessageService(
        _make_graph(_stream_after_takeover),
        event_sender=sender2,
        conversation_manager=cm2,
    )
    job2 = await service2.submit_message(
        _make_command(
            conversation_id=conv2,
            idempotency_key=f"stream-{takeover_mode.value}",
            content="Hello?",
        )
    )
    await _drain_tasks(service2)

    assert job2.status is JobStatus.DONE
    assert [e.type for e in sender2.events] == [EventType.JOB_COMPLETED]
    history2 = service2.event_bus._history.get(("ws-1", conv2), ())
    assert not any(
        e.type
        in {
            EventType.MESSAGE_DELTA,
            EventType.MESSAGE_FINAL,
            EventType.HANDOFF_REQUESTED,
        }
        for e in history2
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "takeover_mode", [ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED]
)
async def test_resume_approval_after_takeover_suppresses_reply_while_settling_approval(
    takeover_mode: ConversationMode,
) -> None:
    from pathlib import Path

    from langchain_core.messages import AIMessage

    from felops.domain.tools import ToolResult
    from felops.orchestrator.graph import make_thread_config
    from felops.services.conversation_manager import ConversationManager
    from felops.services.executor import Executor
    from felops.services.message_service import ResumeApprovalCommand
    from felops.services.policy import PolicyEngine
    from tests.fakes.scripted_llm import ScriptedLLM, answer_step, tool_step

    class _OkConnector:
        async def call(self, _request, _ctx):  # noqa: ANN001
            return ToolResult(
                status="succeeded",
                data={"invoice_id": "INV-2210", "status": "sent"},
            )

    root = Path(__file__).resolve().parents[3]
    registry = ToolRegistry.from_files(
        root / "fixtures" / "catalog" / "catalog.json",
        root / "config" / "subagents",
    )
    llm = ScriptedLLM(
        [
            tool_step(
                "send_invoice",
                {
                    "invoice_number": "INV-2210",
                    "amount": 349.0,
                    "recipient_email": "sara.ali@example.com",
                    "order_number": "#1042",
                },
                call_id="call_takeover_apr",
            ),
            answer_step("Invoice INV-2210 has been sent."),
        ]
    )
    cm = ConversationManager()
    sender = _RecordingWebhookSender()
    graph = build_graph(
        llm=llm,
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=Executor(registry, _OkConnector()),  # type: ignore[arg-type]
        conversation_manager=cm,
    )
    service = MessageService(
        graph,
        tool_registry=registry,
        event_sender=sender,
        conversation_manager=cm,
    )
    cfg = AgentConfig(
        name="Support",
        instructions=AgentInstructions(role="Help customers."),
        tools=[AgentToolConfig(tool_id="send_invoice", requires_approval=True)],
    )
    ctx = WorkspaceContext(workspace_id="ws-1")
    conv_id = f"conv-apr-takeover-{takeover_mode.value}"

    job1 = await service.submit_message(
        _make_command(
            conversation_id=conv_id,
            idempotency_key=f"apr-to-1-{takeover_mode.value}",
            content="Send invoice INV-2210",
            agent_config=cfg,
        )
    )
    await _drain_tasks(service)
    assert job1.status is JobStatus.WAITING_APPROVAL
    assert job1.approval_id is not None

    snapshot_before = await graph.aget_state(make_thread_config("ws-1", conv_id))
    ai_count_before = len(
        [m for m in snapshot_before.values["messages"] if isinstance(m, AIMessage)]
    )
    assert ai_count_before == 1

    await cm.set_mode(ctx, conv_id, takeover_mode, actor="op-takeover")
    sender.events.clear()

    resume_job = await service.resume_approval(
        ResumeApprovalCommand(
            workspace=ctx,
            approval_id=job1.approval_id,
            decision="approved",
            approver_id="usr_mgr_1",
            agent_config=cfg,
        )
    )
    await _drain_tasks(service)

    assert resume_job.status is JobStatus.DONE
    assert [e.type for e in sender.events] == [EventType.JOB_COMPLETED]
    assert sender.events[0].job_id == resume_job.job_id
    resume_events = [
        e
        for e in service.event_bus._history.get(("ws-1", conv_id), ())
        if e.job_id == resume_job.job_id
    ]
    assert any(e.type is EventType.APPROVAL_RESOLVED for e in resume_events)
    assert not any(
        e.type
        in {
            EventType.MESSAGE_DELTA,
            EventType.MESSAGE_FINAL,
            EventType.HANDOFF_REQUESTED,
        }
        for e in resume_events
    )
    snapshot_after = await graph.aget_state(make_thread_config("ws-1", conv_id))
    assert snapshot_after.values["conversation_mode"] == takeover_mode.value
    assert (
        len([m for m in snapshot_after.values["messages"] if isinstance(m, AIMessage)])
        == ai_count_before
    )


@pytest.mark.asyncio
async def test_resume_approval_abort_on_finalize_does_not_bind_conversation() -> None:
    from pathlib import Path

    from felops.domain.tools import ToolResult
    from felops.services.conversation_manager import ConversationManager
    from felops.services.executor import Executor
    from felops.services.jobs import InMemoryJobRepository
    from felops.services.message_service import ApprovalNotFound, ResumeApprovalCommand
    from felops.services.policy import PolicyEngine
    from tests.fakes.scripted_llm import ScriptedLLM, answer_step, tool_step

    class _DenyPauseFinalizeRepo(InMemoryJobRepository):
        deny_done_for: str | None = None

        async def transition(
            self,
            ctx: WorkspaceContext,
            job_id,
            to: JobStatus,
            *,
            error: str | None = None,
            approval_id: str | None = None,
        ) -> bool:
            if to is JobStatus.DONE and str(job_id) == self.deny_done_for:
                return False
            return await super().transition(
                ctx, job_id, to, error=error, approval_id=approval_id
            )

    class _OkConnector:
        async def call(self, _request, _ctx):  # noqa: ANN001
            return ToolResult(status="succeeded", data={"ok": True})

    root = Path(__file__).resolve().parents[3]
    registry = ToolRegistry.from_files(
        root / "fixtures" / "catalog" / "catalog.json",
        root / "config" / "subagents",
    )
    llm = ScriptedLLM(
        [
            tool_step(
                "send_invoice",
                {
                    "invoice_number": "INV-2210",
                    "amount": 349.0,
                    "recipient_email": "sara.ali@example.com",
                    "order_number": "#1042",
                },
                call_id="call_abort_bind",
            ),
            answer_step("Done."),
        ]
    )
    cm = ConversationManager()
    repo = _DenyPauseFinalizeRepo()
    graph = build_graph(
        llm=llm,
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=Executor(registry, _OkConnector()),  # type: ignore[arg-type]
        conversation_manager=cm,
    )
    service = MessageService(
        graph, tool_registry=registry, jobs=repo, conversation_manager=cm
    )
    cfg = AgentConfig(
        name="Support",
        instructions=AgentInstructions(role="Help customers."),
        tools=[AgentToolConfig(tool_id="send_invoice", requires_approval=True)],
    )
    ctx = WorkspaceContext(workspace_id="ws-1")

    job1 = await service.submit_message(
        _make_command(
            conversation_id="conv-abort-bind",
            idempotency_key="abort-bind-1",
            content="Send invoice INV-2210",
            agent_config=cfg,
        )
    )
    await _drain_tasks(service)
    assert job1.status is JobStatus.WAITING_APPROVAL
    assert job1.approval_id is not None

    repo.deny_done_for = job1.job_id
    with pytest.raises(ApprovalNotFound):
        await service.resume_approval(
            ResumeApprovalCommand(
                workspace=ctx,
                approval_id=job1.approval_id,
                decision="approved",
                approver_id="usr_mgr_1",
                agent_config=cfg,
            )
        )

    thread = await cm.get_thread(ctx, "conv-abort-bind")
    assert thread is not None
    assert thread.last_job_id == job1.job_id
    all_jobs = list(repo._jobs.values())
    aborted_resume = [j for j in all_jobs if j.job_id != job1.job_id]
    assert len(aborted_resume) == 1
    assert await cm.get_thread_for_job(ctx, aborted_resume[0].job_id) is None


@pytest.mark.asyncio
async def test_cancellation_mid_flush_buffered_does_not_duplicate_approval_required() -> (
    None
):
    from felops.services.conversation_manager import ConversationManager
    from felops.services.jobs import InMemoryJobRepository
    from felops.services.message_service import run_graph_job

    entered_flush_check = asyncio.Event()

    class _SlowSecondGetThreadCM(ConversationManager):
        def __init__(self) -> None:
            super().__init__()
            self._calls = 0

        async def get_thread(self, ctx, conversation_id):  # noqa: ANN001
            self._calls += 1
            if self._calls == 2:
                entered_flush_check.set()
                await asyncio.sleep(5)
            return await super().get_thread(ctx, conversation_id)

    approval_ev = TraceEvent(
        event_type=EventType.APPROVAL_REQUIRED.value,
        data={"approval_id": "apr-flush-1", "tool_id": "send_invoice"},
    )
    final_ev = TraceEvent(
        event_type=EventType.MESSAGE_FINAL.value,
        data={
            "message_id": "msg-hold-1",
            "text": "Waiting for approval.",
            "citations": [],
        },
    )

    async def _stream_interrupt(*_args, **_kwargs):
        yield ("updates", {"approval_request": {"execution_trace": [approval_ev, final_ev]}})
        yield ("updates", {"__interrupt__": [{"approval_id": "apr-flush-1"}]})

    repo = InMemoryJobRepository()
    ctx = WorkspaceContext(workspace_id="ws-1")
    job, _ = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-flush-cancel",
        agent_id="agent-1",
        request={},
        idempotency_key="fc-1",
    )
    bus = EventBus()
    sender = _RecordingWebhookSender()
    cm = _SlowSecondGetThreadCM()
    task = asyncio.create_task(
        run_graph_job(
            jobs=repo,
            graph=_make_graph(_stream_interrupt),
            ctx=ctx,
            job=job,
            graph_input={"channel": "widget"},
            config={"configurable": {"thread_id": "ws-1:conv-flush-cancel"}},
            event_bus=bus,
            channel="widget",
            event_sender=sender,
            conversation_manager=cm,
        )
    )
    await asyncio.wait_for(entered_flush_check.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    history = bus._history.get(("ws-1", "conv-flush-cancel"), ())
    approval_events = [e for e in history if e.type is EventType.APPROVAL_REQUIRED]
    assert len(approval_events) == 1
    approval_webhooks = [
        e for e in sender.events if e.type is EventType.APPROVAL_REQUIRED
    ]
    assert len(approval_webhooks) == 1
