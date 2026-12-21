"""Reusable ConversationRepository contract assertions shared by unit and live suites."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest

from felops.domain.agent import DEFAULT_SUB_AGENT_ID
from felops.domain.conversation import (
    ALLOWED_MODE_TRANSITIONS,
    ConversationMode,
    InvalidModeTransitionError,
    InvalidSubAgentError,
)
from felops.domain.workspace import WorkspaceContext
from felops.ports.conversations import ConversationRepository


async def assert_ensure_thread_defaults_and_v1_pinning(
    repo: ConversationRepository, ctx_factory: Callable[[], WorkspaceContext]
) -> None:
    ctx = ctx_factory()
    t = await repo.ensure_thread(ctx, "conv-ensure")
    assert (t.workspace_id, t.conversation_id, t.thread_id) == (
        ctx.workspace_id,
        "conv-ensure",
        f"{ctx.workspace_id}:conv-ensure",
    )
    assert (t.mode, t.active_sub_agent_id, t.audience) == (
        ConversationMode.ACTIVE,
        DEFAULT_SUB_AGENT_ID,
        "external",
    )
    assert (t.agent_id, t.last_job_id, t.mode_updated_by, t.mode_updated_at) == (
        None,
        None,
        None,
        None,
    )
    assert t.created_at is not None and t.updated_at is not None and t.updated_at >= t.created_at

    filled = await repo.ensure_thread(ctx, "conv-ensure", agent_id="agent-1")
    assert (filled.agent_id, filled.created_at, filled.mode) == (
        "agent-1",
        t.created_at,
        ConversationMode.ACTIVE,
    )
    assert (await repo.ensure_thread(ctx, "conv-ensure", agent_id="agent-2")).agent_id == "agent-1"
    with pytest.raises(InvalidSubAgentError):
        await repo.ensure_thread(ctx, "conv-ensure-v1", active_sub_agent_id="other")
    with pytest.raises(ValueError):
        await repo.ensure_thread(ctx, "   ")

    # ensure_thread must never overwrite mode or its audit metadata.
    await repo.set_mode(ctx, "conv-ensure", ConversationMode.HUMAN_CONTROL, actor="operator")
    before = await repo.get_thread(ctx, "conv-ensure")
    kept = await repo.ensure_thread(ctx, "conv-ensure", agent_id="agent-3")
    assert before is not None and (
        kept.mode,
        kept.mode_updated_by,
        kept.mode_updated_at,
        kept.agent_id,
    ) == (
        ConversationMode.HUMAN_CONTROL,
        "operator",
        before.mode_updated_at,
        "agent-1",
    )


async def assert_get_thread_returns_deep_copy(
    repo: ConversationRepository, ctx_factory: Callable[[], WorkspaceContext]
) -> None:
    ctx = ctx_factory()
    (await repo.ensure_thread(ctx, "conv-copy")).mode = ConversationMode.HUMAN_CONTROL
    stored = await repo.get_thread(ctx, "conv-copy")
    assert stored is not None and stored.mode is ConversationMode.ACTIVE
    assert await repo.get_thread(ctx, "conv-unknown") is None


async def assert_set_mode_transition_matrix(
    repo: ConversationRepository, ctx_factory: Callable[[], WorkspaceContext]
) -> None:
    ctx = ctx_factory()
    for current in ConversationMode:
        for target in ConversationMode:
            conv = f"conv-{current.value}-{target.value}"
            await repo.ensure_thread(ctx, conv)
            setup_t, setup_ok = await repo.set_mode(ctx, conv, current, actor="setup")
            assert setup_ok is True and setup_t.mode is current
            if target in ALLOWED_MODE_TRANSITIONS[current]:
                t, ok = await repo.set_mode(ctx, conv, target, actor="operator")
                assert (
                    ok is True
                    and t.mode is target
                    and t.mode_updated_by == "operator"
                    and t.mode_updated_at is not None
                )
                stored = await repo.get_thread(ctx, conv)
                assert stored is not None and stored.mode is target
            else:
                with pytest.raises(InvalidModeTransitionError) as exc:
                    await repo.set_mode(ctx, conv, target, actor="operator")
                assert (exc.value.current, exc.value.target) == (current, target)
                stored = await repo.get_thread(ctx, conv)
                assert stored is not None and (stored.mode, stored.mode_updated_by) == (
                    current,
                    "setup",
                )

    # Optional actor (Backend {mode}-only caller): None succeeds; blank rejects.
    opt, changed = await repo.set_mode(ctx, "conv-optional-actor", ConversationMode.HUMAN_CONTROL)
    assert changed is True and opt.mode is ConversationMode.HUMAN_CONTROL
    assert opt.mode_updated_by is None and opt.mode_updated_at is not None
    stored_opt = await repo.get_thread(ctx, "conv-optional-actor")
    assert stored_opt is not None and stored_opt.mode_updated_by is None
    with pytest.raises(ValueError):
        await repo.set_mode(ctx, "conv-optional-actor", ConversationMode.CLOSED, actor="   ")


async def assert_set_mode_expected_modes_guard(
    repo: ConversationRepository, ctx_factory: Callable[[], WorkspaceContext]
) -> None:
    ctx, expected_active = ctx_factory(), frozenset({ConversationMode.ACTIVE})
    for locked in (ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED):
        conv = f"conv-guard-{locked.value}"
        await repo.ensure_thread(ctx, conv)
        await repo.set_mode(ctx, conv, locked, actor="operator")
        t, changed = await repo.set_mode(
            ctx,
            conv,
            ConversationMode.ASSISTANCE_REQUESTED,
            actor="ai",
            expected_modes=expected_active,
        )
        assert changed is False and t.mode is locked
        stored = await repo.get_thread(ctx, conv)
        assert stored is not None and (stored.mode, stored.mode_updated_by) == (locked, "operator")

    created, ok = await repo.set_mode(
        ctx,
        "conv-guard-missing-allowed",
        ConversationMode.ASSISTANCE_REQUESTED,
        actor="ai",
        expected_modes=expected_active,
    )
    assert (
        ok is True
        and created.mode is ConversationMode.ASSISTANCE_REQUESTED
        and created.mode_updated_by == "ai"
    )
    assert created.updated_at >= created.created_at
    guarded, g_ok = await repo.set_mode(
        ctx,
        "conv-guard-missing-blocked",
        ConversationMode.ASSISTANCE_REQUESTED,
        actor="ai",
        expected_modes=frozenset({ConversationMode.HUMAN_CONTROL}),
    )
    assert (
        g_ok is False
        and guarded.mode is ConversationMode.ACTIVE
        and guarded.updated_at >= guarded.created_at
    )
    missed, m_ok = await repo.set_mode(
        ctx,
        "conv-guard-missing-blocked",
        ConversationMode.HUMAN_CONTROL,
        actor="operator",
        expected_modes=frozenset({ConversationMode.CLOSED}),
    )
    assert m_ok is False and missed.mode is ConversationMode.ACTIVE


async def assert_concurrent_set_mode_race_safety(
    repo: ConversationRepository, ctx_factory: Callable[[], WorkspaceContext]
) -> None:
    ctx = ctx_factory()
    await repo.ensure_thread(ctx, "conv-mode-race")
    (ht, h_ok), (at, a_ok) = await asyncio.gather(
        repo.set_mode(ctx, "conv-mode-race", ConversationMode.HUMAN_CONTROL, actor="operator"),
        repo.set_mode(
            ctx,
            "conv-mode-race",
            ConversationMode.ASSISTANCE_REQUESTED,
            actor="ai",
            expected_modes=frozenset({ConversationMode.ACTIVE}),
        ),
    )
    assert h_ok is True and ht.mode is ConversationMode.HUMAN_CONTROL
    assert at.mode is (
        ConversationMode.ASSISTANCE_REQUESTED if a_ok else ConversationMode.HUMAN_CONTROL
    )
    stored = await repo.get_thread(ctx, "conv-mode-race")
    assert stored is not None and stored.mode is ConversationMode.HUMAN_CONTROL


async def assert_bind_job_and_get_thread_by_job(
    repo: ConversationRepository, ctx_factory: Callable[[], WorkspaceContext]
) -> None:
    a, b = ctx_factory(), ctx_factory()
    assert (await repo.bind_job(a, "conv-jobs", "job-1")).last_job_id == "job-1"
    found = await repo.get_thread_by_job(a, "job-1")
    assert found is not None and (found.conversation_id, found.workspace_id) == (
        "conv-jobs",
        a.workspace_id,
    )
    assert (await repo.bind_job(a, "conv-jobs", "job-1")).last_job_id == "job-1"
    with pytest.raises(ValueError):
        await repo.bind_job(a, "conv-jobs-other", "job-1")
    assert await repo.get_thread(a, "conv-jobs-other") is None
    assert await repo.get_thread_by_job(a, "job-unknown") is None
    assert await repo.get_thread_by_job(a, "   ") is None
    assert await repo.get_thread_by_job(b, "job-1") is None
    with pytest.raises(ValueError):
        await repo.bind_job(a, "conv-jobs", "   ")
    assert (await repo.bind_job(a, "conv-jobs", "job-2")).last_job_id == "job-2"
    assert (await repo.get_thread_by_job(a, "job-2")) is not None
    await repo.bind_job(b, "conv-jobs", "job-1")
    found_b = await repo.get_thread_by_job(b, "job-1")
    assert found_b is not None and (found_b.workspace_id, found_b.conversation_id) == (
        b.workspace_id,
        "conv-jobs",
    )


async def assert_workspace_isolation_for_shared_ids(
    repo: ConversationRepository, ctx_factory: Callable[[], WorkspaceContext]
) -> None:
    a, b = ctx_factory(), ctx_factory()
    ta = await repo.ensure_thread(a, "shared-conv", agent_id="agent-a")
    tb = await repo.ensure_thread(b, "shared-conv", agent_id="agent-b")
    assert (ta.workspace_id, ta.agent_id) == (a.workspace_id, "agent-a")
    assert (tb.workspace_id, tb.agent_id) == (b.workspace_id, "agent-b")
    await repo.set_mode(a, "shared-conv", ConversationMode.HUMAN_CONTROL, actor="operator-a")
    sb = await repo.get_thread(b, "shared-conv")
    assert sb is not None and sb.mode is ConversationMode.ACTIVE and sb.mode_updated_by is None
    await repo.bind_job(a, "shared-conv", "shared-job")
    assert await repo.get_thread_by_job(b, "shared-job") is None
    await repo.bind_job(b, "shared-conv", "shared-job")
    fa, fb = (
        await repo.get_thread_by_job(a, "shared-job"),
        await repo.get_thread_by_job(b, "shared-job"),
    )
    assert fa is not None and fa.workspace_id == a.workspace_id
    assert fb is not None and fb.workspace_id == b.workspace_id
