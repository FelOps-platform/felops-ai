"""Unit tests for ConversationManager and InMemoryConversationRepository."""

from __future__ import annotations

import uuid
from collections.abc import Callable

import pytest

from felops.domain.agent import DEFAULT_SUB_AGENT_ID
from felops.domain.conversation import ConversationMode, InvalidSubAgentError, Thread
from felops.domain.workspace import WorkspaceContext
from felops.ports.conversations import ConversationManagerPort, ConversationRepository
from felops.services.conversation_manager import ConversationManager, InMemoryConversationRepository
from tests.fakes.conversation_contract import (
    assert_bind_job_and_get_thread_by_job,
    assert_concurrent_set_mode_race_safety,
    assert_ensure_thread_defaults_and_v1_pinning,
    assert_get_thread_returns_deep_copy,
    assert_set_mode_expected_modes_guard,
    assert_set_mode_transition_matrix,
    assert_workspace_isolation_for_shared_ids,
)


def _ctx() -> WorkspaceContext:
    return WorkspaceContext(workspace_id=f"ws-{uuid.uuid4().hex[:12]}")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "check",
    [
        assert_ensure_thread_defaults_and_v1_pinning,
        assert_get_thread_returns_deep_copy,
        assert_set_mode_transition_matrix,
        assert_set_mode_expected_modes_guard,
        assert_concurrent_set_mode_race_safety,
        assert_bind_job_and_get_thread_by_job,
        assert_workspace_isolation_for_shared_ids,
    ],
)
async def test_in_memory_repository_contract(check: Callable[..., object]) -> None:
    await check(InMemoryConversationRepository(), _ctx)


@pytest.mark.asyncio
async def test_repository_validation_missing_thread_and_lock_eviction() -> None:
    repo, ctx = InMemoryConversationRepository(), _ctx()
    assert isinstance(repo, ConversationRepository)
    for blank in ("", "   ", "\t\n"):
        for call in (
            repo.get_thread(ctx, blank),
            repo.ensure_thread(ctx, blank),
            repo.set_mode(ctx, "c", ConversationMode.ACTIVE, actor=blank),
            repo.set_mode(ctx, blank, ConversationMode.ACTIVE, actor="op"),
            repo.bind_job(ctx, blank, "j"),
            repo.bind_job(ctx, "c", blank),
            repo.bind_job(ctx, "c", "j", agent_id=blank),
        ):
            with pytest.raises(ValueError):
                await call
    for bad in ("other", " "):
        with pytest.raises(InvalidSubAgentError):
            await repo.ensure_thread(ctx, "c", active_sub_agent_id=bad)

    t, changed = await repo.set_mode(
        ctx, "conv-new", ConversationMode.HUMAN_CONTROL, actor="op", agent_id="a1"
    )
    assert changed is True and (t.mode, t.mode_updated_by, t.agent_id) == (
        ConversationMode.HUMAN_CONTROL,
        "op",
        "a1",
    )
    assert t.mode_updated_at is not None and t.updated_at >= t.created_at
    await repo.bind_job(ctx, "conv-new", "j1")
    await repo.bind_job(ctx, "conv-new", "j2")
    with pytest.raises(ValueError):
        await repo.bind_job(ctx, "conv-conflict", "j1")
    assert repo._locks == {} and repo._lock_refs == {}


@pytest.mark.asyncio
async def test_manager_lifecycle_guards_and_validation() -> None:
    ctx, calls = _ctx(), []

    class _RecordingRepo(InMemoryConversationRepository):
        async def set_mode(self, *args, **kwargs):  # type: ignore[override]
            calls.append(kwargs)
            return await super().set_mode(*args, **kwargs)

    default_mgr = ConversationManager()
    assert isinstance(default_mgr.repository, InMemoryConversationRepository)
    assert isinstance(default_mgr, ConversationManagerPort)
    repo = _RecordingRepo()
    mgr = ConversationManager(repo)
    assert mgr.repository is repo
    assert await mgr.get_thread(ctx, "conv-1") is None

    t = await mgr.get_or_create_thread(ctx, "  conv-1  ", agent_id="agent-1")
    assert isinstance(t, Thread) and (
        t.conversation_id,
        t.agent_id,
        t.active_sub_agent_id,
        t.mode,
    ) == (
        "conv-1",
        "agent-1",
        DEFAULT_SUB_AGENT_ID,
        ConversationMode.ACTIVE,
    )
    t.mode = ConversationMode.HUMAN_CONTROL
    assert (await mgr.get_thread(ctx, "conv-1")).mode is ConversationMode.ACTIVE  # type: ignore[union-attr]

    asr, ok = await mgr.request_assistance(ctx, "conv-1")
    assert ok is True and (asr.mode, asr.mode_updated_by) == (
        ConversationMode.ASSISTANCE_REQUESTED,
        "system",
    )
    assert calls[-1]["expected_modes"] == frozenset({ConversationMode.ACTIVE})

    m_asr, m_ok = await mgr.request_assistance(ctx, "conv-missing", actor="worker", agent_id="a1")
    assert m_ok is True and (m_asr.mode, m_asr.mode_updated_by, m_asr.agent_id) == (
        ConversationMode.ASSISTANCE_REQUESTED,
        "worker",
        "a1",
    )

    no_actor = await mgr.set_mode(ctx, "conv-no-actor", ConversationMode.HUMAN_CONTROL)
    assert no_actor.mode is ConversationMode.HUMAN_CONTROL and no_actor.mode_updated_by is None

    for locked in (ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED):
        conv = f"conv-lock-{locked.value}"
        await mgr.set_mode(ctx, conv, locked, actor="operator", agent_id="a1")
        kept, changed = await mgr.request_assistance(ctx, conv, actor="ai")
        assert changed is False and (kept.mode, kept.mode_updated_by) == (locked, "operator")

    b1 = await mgr.bind_job(ctx, "conv-bind", "job-1", agent_id="agent-1")
    assert (
        b1.last_job_id == "job-1"
        and (await mgr.get_thread_for_job(ctx, "job-1")).conversation_id == "conv-bind"
    )  # type: ignore[union-attr]
    assert (await mgr.bind_job(ctx, "conv-bind", "job-1", agent_id="agent-2")).agent_id == "agent-1"
    assert (await mgr.bind_job(ctx, "conv-bind", "job-2")).last_job_id == "job-2"
    assert await mgr.get_thread_for_job(ctx, "job-unknown") is None

    for blank in ("", "   ", "\t\n"):
        for call in (
            mgr.get_thread(ctx, blank),
            mgr.get_or_create_thread(ctx, blank),
            mgr.get_or_create_thread(ctx, "c", agent_id=blank),
            mgr.set_mode(ctx, blank, ConversationMode.ACTIVE, actor="op"),
            mgr.set_mode(ctx, "c", ConversationMode.ACTIVE, actor=blank),
            mgr.set_mode(ctx, "c", ConversationMode.ACTIVE, actor="op", agent_id=blank),
            mgr.request_assistance(ctx, blank),
            mgr.request_assistance(ctx, "c", actor=blank),
            mgr.bind_job(ctx, blank, "j"),
            mgr.bind_job(ctx, "c", blank),
            mgr.bind_job(ctx, "c", "j", agent_id=blank),
            mgr.get_thread_for_job(ctx, blank),
        ):
            with pytest.raises(ValueError):
                await call
    assert _ctx().workspace_id != _ctx().workspace_id
