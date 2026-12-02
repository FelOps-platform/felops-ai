"""Unit tests for felops.services.message_service.MessageService."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import HumanMessage

from felops.domain.agent import DEFAULT_AUDIENCE, DEFAULT_SUB_AGENT_ID
from felops.domain.job import JobSender, JobStatus
from felops.domain.state import AgentConfig, AgentInstructions
from felops.domain.workspace import WorkspaceContext, make_thread_id, workspace_ctx_var
from felops.services.message_service import (
    ERROR_CANCELLED,
    ERROR_INTERNAL,
    ConversationBusy,
    DuplicateIdempotencyKey,
    MessageService,
    SubmitMessageCommand,
)


def _make_graph(ainvoke_impl=None) -> MagicMock:
    graph = MagicMock()
    graph.ainvoke = AsyncMock(side_effect=ainvoke_impl)
    return graph


def _make_service_graph(ainvoke_impl=None) -> tuple[MessageService, MagicMock]:
    graph = _make_graph(ainvoke_impl)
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
    assert service.get_job(job.workspace_id, job.job_id) is job
    await _drain_tasks(service)


@pytest.mark.asyncio
async def test_get_job_is_workspace_scoped() -> None:
    service, graph = _make_service_graph()
    job = await _submit(service, graph, workspace=WorkspaceContext(workspace_id="ws-1"))
    assert service.get_job("ws-1", job.job_id) is job
    assert service.get_job("ws-2", job.job_id) is None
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
    assert exc_info.value.existing_job is first
    await _drain_tasks(service)
    assert graph.ainvoke.await_count == 1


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
    assert exc_info.value.existing_job is first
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
    assert graph.ainvoke.await_count == 1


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
        agent_config=cfg,
    )
    await _drain_tasks(service)
    turn_input = graph.ainvoke.call_args.args[0]
    assert turn_input["workspace_id"] == "ws-42"
    assert turn_input["agent_id"] == "agent-7"
    assert turn_input["sub_agent_id"] == DEFAULT_SUB_AGENT_ID
    assert turn_input["audience"] == DEFAULT_AUDIENCE
    assert turn_input["channel"] == "whatsapp"
    assert turn_input["conversation_id"] == "conv-99"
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
    turn_input = graph.ainvoke.call_args.args[0]
    assert set(turn_input) == {
        "workspace_id",
        "agent_id",
        "sub_agent_id",
        "audience",
        "channel",
        "conversation_id",
        "agent_config",
        "messages",
    }


@pytest.mark.asyncio
async def test_thread_config_uses_canonical_thread_id() -> None:
    service, graph = _make_service_graph()
    await _submit(
        service,
        graph,
        workspace=WorkspaceContext(workspace_id="ws-42"),
        conversation_id="conv-99",
        agent_id="agent-7",
        content="Hi",
    )
    await _drain_tasks(service)
    thread_cfg = graph.ainvoke.call_args.kwargs["config"]
    assert thread_cfg == {"configurable": {"thread_id": make_thread_id("ws-42", "conv-99")}}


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
    assert not service._active_jobs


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
    assert not service._active_jobs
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
