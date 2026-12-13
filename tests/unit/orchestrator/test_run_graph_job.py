"""Tests for run_graph_job with real LangGraph graphs and InMemorySaver."""

from __future__ import annotations

import asyncio
from typing import TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from felops.domain.job import JobStatus, JobType
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import make_thread_config
from felops.services.message_service import ERROR_INTERNAL, run_graph_job
from tests.fakes.jobs import InMemoryJobRepository


class _MiniState(TypedDict, total=False):
    text: str


@pytest.mark.asyncio
async def test_run_graph_job_normal_graph_transitions_to_done() -> None:
    builder = StateGraph(_MiniState)

    def ok_node(state: _MiniState) -> _MiniState:
        return {"text": "done"}

    builder.add_node("ok", ok_node)
    builder.add_edge(START, "ok")
    builder.add_edge("ok", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    jobs = InMemoryJobRepository()
    ctx = WorkspaceContext(workspace_id="ws-1")
    job, _ = await jobs.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )
    config = make_thread_config("ws-1", "conv-1")
    await run_graph_job(
        jobs=jobs,
        graph=graph,
        ctx=ctx,
        job=job,
        graph_input={"text": "hi"},
        config=config,
    )
    stored = await jobs.get(ctx, job.job_id)
    assert stored is not None
    assert stored.status is JobStatus.DONE


@pytest.mark.asyncio
async def test_run_graph_job_interrupt_transitions_to_waiting_approval() -> None:
    builder = StateGraph(_MiniState)

    def gate_node(state: _MiniState) -> _MiniState:
        interrupt({"approval_id": "apr_test"})
        return {"text": "resumed"}

    builder.add_node("gate", gate_node)
    builder.add_edge(START, "gate")
    builder.add_edge("gate", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    jobs = InMemoryJobRepository()
    ctx = WorkspaceContext(workspace_id="ws-1")
    job, _ = await jobs.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )
    config = make_thread_config("ws-1", "conv-1")
    await run_graph_job(
        jobs=jobs,
        graph=graph,
        ctx=ctx,
        job=job,
        graph_input={"text": "hi"},
        config=config,
    )
    stored = await jobs.get(ctx, job.job_id)
    assert stored is not None
    assert stored.status is JobStatus.WAITING_APPROVAL
    assert stored.approval_id == "apr_test"
    found = await jobs.find_by_approval_id(ctx, "apr_test")
    assert found is not None
    assert found.job_id == job.job_id


@pytest.mark.asyncio
async def test_run_graph_job_exception_transitions_to_failed() -> None:
    builder = StateGraph(_MiniState)

    def boom_node(state: _MiniState) -> _MiniState:
        raise RuntimeError("boom")

    builder.add_node("boom", boom_node)
    builder.add_edge(START, "boom")
    builder.add_edge("boom", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    jobs = InMemoryJobRepository()
    ctx = WorkspaceContext(workspace_id="ws-1")
    job, _ = await jobs.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )
    config = make_thread_config("ws-1", "conv-1")
    await run_graph_job(
        jobs=jobs,
        graph=graph,
        ctx=ctx,
        job=job,
        graph_input={"text": "hi"},
        config=config,
    )
    stored = await jobs.get(ctx, job.job_id)
    assert stored is not None
    assert stored.status is JobStatus.FAILED
    assert stored.error == ERROR_INTERNAL


@pytest.mark.asyncio
async def test_run_graph_job_interrupt_without_approval_id_transitions_to_failed() -> None:
    builder = StateGraph(_MiniState)

    def bad_gate_node(state: _MiniState) -> _MiniState:
        interrupt({"wrong_key": "missing"})
        return {"text": "resumed"}

    builder.add_node("gate", bad_gate_node)
    builder.add_edge(START, "gate")
    builder.add_edge("gate", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    jobs = InMemoryJobRepository()
    ctx = WorkspaceContext(workspace_id="ws-1")
    job, _ = await jobs.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )
    config = make_thread_config("ws-1", "conv-1")
    await run_graph_job(
        jobs=jobs,
        graph=graph,
        ctx=ctx,
        job=job,
        graph_input={"text": "hi"},
        config=config,
    )
    stored = await jobs.get(ctx, job.job_id)
    assert stored is not None
    assert stored.status is JobStatus.FAILED


@pytest.mark.asyncio
async def test_run_graph_job_node_pre_transitions_waiting_approval_before_interrupt() -> None:
    jobs = InMemoryJobRepository()
    ctx = WorkspaceContext(workspace_id="ws-1")
    job, _ = await jobs.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )

    builder = StateGraph(_MiniState)

    async def gate_node(state: _MiniState) -> _MiniState:
        assert (
            await jobs.transition(
                ctx, job.job_id, JobStatus.WAITING_APPROVAL, approval_id="apr_early"
            )
            is True
        )
        interrupt({"approval_id": "apr_early"})
        return {"text": "resumed"}

    builder.add_node("gate", gate_node)
    builder.add_edge(START, "gate")
    builder.add_edge("gate", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    config = make_thread_config("ws-1", "conv-1")
    await run_graph_job(
        jobs=jobs,
        graph=graph,
        ctx=ctx,
        job=job,
        graph_input={"text": "hi"},
        config=config,
    )
    stored = await jobs.get(ctx, job.job_id)
    assert stored is not None
    assert stored.status is JobStatus.WAITING_APPROVAL
    assert stored.approval_id == "apr_early"


@pytest.mark.asyncio
async def test_run_graph_job_skips_graph_when_running_transition_returns_false() -> None:
    ran = False
    builder = StateGraph(_MiniState)

    def ok_node(state: _MiniState) -> _MiniState:
        nonlocal ran
        ran = True
        return {"text": "done"}

    builder.add_node("ok", ok_node)
    builder.add_edge(START, "ok")
    builder.add_edge("ok", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    jobs = InMemoryJobRepository()
    ctx = WorkspaceContext(workspace_id="ws-1")
    job, _ = await jobs.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )
    await jobs.transition(ctx, job.job_id, JobStatus.FAILED, error="pre-failed")

    config = make_thread_config("ws-1", "conv-1")
    await run_graph_job(
        jobs=jobs,
        graph=graph,
        ctx=ctx,
        job=job,
        graph_input={"text": "hi"},
        config=config,
    )
    assert ran is False
    stored = await jobs.get(ctx, job.job_id)
    assert stored is not None
    assert stored.status is JobStatus.FAILED


@pytest.mark.asyncio
async def test_run_graph_job_marks_failed_when_running_transition_raises() -> None:
    class _FailRunningOnceRepo(InMemoryJobRepository):
        async def transition(self, ctx, job_id, to, *, error=None, approval_id=None) -> bool:
            if to is JobStatus.RUNNING:
                raise RuntimeError("db unavailable")
            return await super().transition(ctx, job_id, to, error=error, approval_id=approval_id)

    builder = StateGraph(_MiniState)
    builder.add_node("ok", lambda s: {"text": "done"})
    builder.add_edge(START, "ok")
    builder.add_edge("ok", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    jobs = _FailRunningOnceRepo()
    ctx = WorkspaceContext(workspace_id="ws-1")
    job, _ = await jobs.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )
    config = make_thread_config("ws-1", "conv-1")
    await run_graph_job(
        jobs=jobs,
        graph=graph,
        ctx=ctx,
        job=job,
        graph_input={"text": "hi"},
        config=config,
    )
    stored = await jobs.get(ctx, job.job_id)
    assert stored is not None
    assert stored.status is JobStatus.FAILED
    assert stored.error == ERROR_INTERNAL


@pytest.mark.asyncio
async def test_run_graph_job_cancellation_leaves_job_running() -> None:
    started = asyncio.Event()
    builder = StateGraph(_MiniState)

    async def slow_node(state: _MiniState) -> _MiniState:
        started.set()
        await asyncio.sleep(10)
        return {"text": "done"}

    builder.add_node("slow", slow_node)
    builder.add_edge(START, "slow")
    builder.add_edge("slow", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    jobs = InMemoryJobRepository()
    ctx = WorkspaceContext(workspace_id="ws-1")
    job, _ = await jobs.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )
    config = make_thread_config("ws-1", "conv-1")
    task = asyncio.create_task(
        run_graph_job(
            jobs=jobs,
            graph=graph,
            ctx=ctx,
            job=job,
            graph_input={"text": "hi"},
            config=config,
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    stored = await jobs.get(ctx, job.job_id)
    assert stored is not None
    assert stored.status is JobStatus.RUNNING
