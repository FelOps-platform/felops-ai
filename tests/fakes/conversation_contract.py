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
    MessageRole,
    ThreadMessage,
)
from felops.domain.workspace import WorkspaceContext
from felops.ports.conversations import ConversationRepository


async def assert_ensure_thread_defaults_and_v1_pinning(
    repo: ConversationRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
    thread = await repo.ensure_thread(ctx, "conv-ensure")
    assert thread.workspace_id == ctx.workspace_id
    assert thread.conversation_id == "conv-ensure"
    assert thread.thread_id == f"{ctx.workspace_id}:conv-ensure"
    assert thread.mode is ConversationMode.ACTIVE
    assert thread.active_sub_agent_id == DEFAULT_SUB_AGENT_ID
    assert thread.audience == "external"
    assert thread.agent_id is None
    assert thread.message_count == 0
    assert thread.last_job_id is None
    assert thread.mode_updated_by is None
    assert thread.mode_updated_at is None
    assert thread.created_at is not None
    assert thread.updated_at is not None
    assert thread.updated_at >= thread.created_at

    created_at = thread.created_at
    filled = await repo.ensure_thread(ctx, "conv-ensure", agent_id="agent-1")
    assert filled.agent_id == "agent-1"
    assert filled.created_at == created_at
    assert filled.mode is ConversationMode.ACTIVE

    kept = await repo.ensure_thread(ctx, "conv-ensure", agent_id="agent-2")
    assert kept.agent_id == "agent-1"

    with pytest.raises(InvalidSubAgentError):
        await repo.ensure_thread(ctx, "conv-ensure-v1", active_sub_agent_id="other")
    with pytest.raises(ValueError):
        await repo.ensure_thread(ctx, "   ")

    # ensure_thread must never overwrite mode or its audit metadata.
    await repo.set_mode(
        ctx, "conv-ensure", ConversationMode.HUMAN_CONTROL, actor="operator"
    )
    before = await repo.get_thread(ctx, "conv-ensure")
    assert before is not None
    unchanged = await repo.ensure_thread(ctx, "conv-ensure", agent_id="agent-3")
    assert unchanged.mode is ConversationMode.HUMAN_CONTROL
    assert unchanged.mode_updated_by == "operator"
    assert unchanged.mode_updated_at == before.mode_updated_at
    assert unchanged.agent_id == "agent-1"


async def assert_get_thread_returns_deep_copy(
    repo: ConversationRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
    returned = await repo.ensure_thread(ctx, "conv-copy")
    returned.mode = ConversationMode.HUMAN_CONTROL
    returned.message_count = 42
    stored = await repo.get_thread(ctx, "conv-copy")
    assert stored is not None
    assert stored.mode is ConversationMode.ACTIVE
    assert stored.message_count == 0
    assert await repo.get_thread(ctx, "conv-unknown") is None


async def assert_set_mode_transition_matrix(
    repo: ConversationRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
    for current in ConversationMode:
        for target in ConversationMode:
            conversation_id = f"conv-{current.value}-{target.value}"
            await repo.ensure_thread(ctx, conversation_id)
            setup_thread, setup_changed = await repo.set_mode(
                ctx, conversation_id, current, actor="setup"
            )
            assert setup_changed is True
            assert setup_thread.mode is current

            allowed = target in ALLOWED_MODE_TRANSITIONS[current]
            if allowed:
                thread, changed = await repo.set_mode(
                    ctx, conversation_id, target, actor="operator"
                )
                assert changed is True
                assert thread.mode is target
                assert thread.mode_updated_by == "operator"
                assert thread.mode_updated_at is not None
                stored = await repo.get_thread(ctx, conversation_id)
                assert stored is not None
                assert stored.mode is target
            else:
                with pytest.raises(InvalidModeTransitionError) as exc_info:
                    await repo.set_mode(
                        ctx, conversation_id, target, actor="operator"
                    )
                assert exc_info.value.current is current
                assert exc_info.value.target is target
                stored = await repo.get_thread(ctx, conversation_id)
                assert stored is not None
                assert stored.mode is current
                assert stored.mode_updated_by == "setup"


async def assert_set_mode_forbids_regression_to_assistance_requested(
    repo: ConversationRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
    for current in (ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED):
        conversation_id = f"conv-no-regress-{current.value}"
        await repo.ensure_thread(ctx, conversation_id)
        await repo.set_mode(ctx, conversation_id, current, actor="operator")
        with pytest.raises(InvalidModeTransitionError) as exc_info:
            await repo.set_mode(
                ctx,
                conversation_id,
                ConversationMode.ASSISTANCE_REQUESTED,
                actor="ai",
            )
        assert exc_info.value.current is current
        assert exc_info.value.target is ConversationMode.ASSISTANCE_REQUESTED
        stored = await repo.get_thread(ctx, conversation_id)
        assert stored is not None
        assert stored.mode is current


async def assert_set_mode_expected_modes_guard(
    repo: ConversationRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
    expected_active = frozenset({ConversationMode.ACTIVE})

    for locked_mode in (ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED):
        conversation_id = f"conv-guard-{locked_mode.value}"
        await repo.ensure_thread(ctx, conversation_id)
        await repo.set_mode(ctx, conversation_id, locked_mode, actor="operator")
        thread, changed = await repo.set_mode(
            ctx,
            conversation_id,
            ConversationMode.ASSISTANCE_REQUESTED,
            actor="ai",
            expected_modes=expected_active,
        )
        assert changed is False
        assert thread.mode is locked_mode
        stored = await repo.get_thread(ctx, conversation_id)
        assert stored is not None
        assert stored.mode is locked_mode
        assert stored.mode_updated_by == "operator"

    # Missing thread + expected ACTIVE -> create directly in target mode.
    created, created_changed = await repo.set_mode(
        ctx,
        "conv-guard-missing-allowed",
        ConversationMode.ASSISTANCE_REQUESTED,
        actor="ai",
        expected_modes=expected_active,
    )
    assert created_changed is True
    assert created.mode is ConversationMode.ASSISTANCE_REQUESTED
    assert created.mode_updated_by == "ai"
    assert created.updated_at >= created.created_at
    stored_created = await repo.get_thread(ctx, "conv-guard-missing-allowed")
    assert stored_created is not None
    assert stored_created.mode is ConversationMode.ASSISTANCE_REQUESTED

    # Missing thread + expected modes without ACTIVE -> persist ACTIVE, unchanged.
    guarded, guarded_changed = await repo.set_mode(
        ctx,
        "conv-guard-missing-blocked",
        ConversationMode.ASSISTANCE_REQUESTED,
        actor="ai",
        expected_modes=frozenset({ConversationMode.HUMAN_CONTROL}),
    )
    assert guarded_changed is False
    assert guarded.mode is ConversationMode.ACTIVE
    assert guarded.updated_at >= guarded.created_at
    stored_guarded = await repo.get_thread(ctx, "conv-guard-missing-blocked")
    assert stored_guarded is not None
    assert stored_guarded.mode is ConversationMode.ACTIVE

    # Existing ACTIVE thread fails a non-matching expected guard without mutating.
    not_matched, not_matched_changed = await repo.set_mode(
        ctx,
        "conv-guard-missing-blocked",
        ConversationMode.HUMAN_CONTROL,
        actor="operator",
        expected_modes=frozenset({ConversationMode.CLOSED}),
    )
    assert not_matched_changed is False
    assert not_matched.mode is ConversationMode.ACTIVE


async def assert_append_message_seq_idempotency_and_limit(
    repo: ConversationRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
    first = await repo.append_message(
        ctx,
        "conv-messages",
        role=MessageRole.USER,
        content="  hello  ",
        message_id="m-1",
        sender_id="cus_1",
        sender_name="Sara",
        channel="web",
        locale="ar",
    )
    assert first.message_id == "m-1"
    assert first.workspace_id == ctx.workspace_id
    assert first.conversation_id == "conv-messages"
    assert first.seq == 1
    assert first.role is MessageRole.USER
    assert first.content == "  hello  "
    assert first.sender_id == "cus_1"
    assert first.sender_name == "Sara"
    assert first.channel == "web"
    assert first.locale == "ar"

    second = await repo.append_message(
        ctx,
        "conv-messages",
        role=MessageRole.ASSISTANT,
        content="hi",
        message_id="m-2",
    )
    assert second.seq == 2

    duplicate = await repo.append_message(
        ctx,
        "conv-messages",
        role=MessageRole.ASSISTANT,
        content="changed",
        message_id="m-2",
    )
    assert duplicate.message_id == "m-2"
    assert duplicate.content == "hi"
    assert duplicate.seq == 2

    third = await repo.append_message(
        ctx,
        "conv-messages",
        role=MessageRole.SYSTEM,
        content="note",
    )
    assert third.seq == 3
    assert third.message_id

    thread = await repo.get_thread(ctx, "conv-messages")
    assert thread is not None
    assert thread.message_count == 3

    messages = await repo.list_messages(ctx, "conv-messages")
    assert [m.seq for m in messages] == [1, 2, 3]
    assert [m.message_id for m in messages] == ["m-1", "m-2", third.message_id]
    assert isinstance(messages[0], ThreadMessage)

    latest = await repo.list_messages(ctx, "conv-messages", limit=2)
    assert [m.seq for m in latest] == [2, 3]
    assert await repo.list_messages(ctx, "conv-messages", limit=0) == []
    assert await repo.list_messages(ctx, "conv-messages", limit=-5) == []
    assert await repo.list_messages(ctx, "conv-unknown") == []

    with pytest.raises(ValueError):
        await repo.append_message(
            ctx, "conv-messages", role=MessageRole.USER, content="x", message_id="   "
        )
    with pytest.raises(ValueError):
        await repo.append_message(
            ctx, "   ", role=MessageRole.USER, content="x"
        )


async def assert_concurrent_append_message_unique_sequences(
    repo: ConversationRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
    results = await asyncio.gather(
        *[
            repo.append_message(
                ctx,
                "conv-append-race",
                role=MessageRole.USER,
                content=f"message-{index}",
            )
            for index in range(10)
        ]
    )
    assert sorted(message.seq for message in results) == list(range(1, 11))
    assert len({message.message_id for message in results}) == 10
    thread = await repo.get_thread(ctx, "conv-append-race")
    assert thread is not None
    assert thread.message_count == 10
    listed = await repo.list_messages(ctx, "conv-append-race")
    assert [message.seq for message in listed] == list(range(1, 11))


async def assert_concurrent_set_mode_race_safety(
    repo: ConversationRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
    await repo.ensure_thread(ctx, "conv-mode-race")
    human_result, assistance_result = await asyncio.gather(
        repo.set_mode(
            ctx, "conv-mode-race", ConversationMode.HUMAN_CONTROL, actor="operator"
        ),
        repo.set_mode(
            ctx,
            "conv-mode-race",
            ConversationMode.ASSISTANCE_REQUESTED,
            actor="ai",
            expected_modes=frozenset({ConversationMode.ACTIVE}),
        ),
    )
    human_thread, human_changed = human_result
    assistance_thread, assistance_changed = assistance_result
    assert human_changed is True
    assert human_thread.mode is ConversationMode.HUMAN_CONTROL
    if assistance_changed:
        assert assistance_thread.mode is ConversationMode.ASSISTANCE_REQUESTED
    else:
        assert assistance_thread.mode is ConversationMode.HUMAN_CONTROL
    stored = await repo.get_thread(ctx, "conv-mode-race")
    assert stored is not None
    assert stored.mode is ConversationMode.HUMAN_CONTROL


async def assert_bind_job_and_get_thread_by_job(
    repo: ConversationRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx_a, ctx_b = ctx_factory(), ctx_factory()
    thread = await repo.bind_job(ctx_a, "conv-jobs", "job-1")
    assert thread.last_job_id == "job-1"

    found = await repo.get_thread_by_job(ctx_a, "job-1")
    assert found is not None
    assert found.conversation_id == "conv-jobs"
    assert found.workspace_id == ctx_a.workspace_id

    rebound = await repo.bind_job(ctx_a, "conv-jobs", "job-1")
    assert rebound.last_job_id == "job-1"

    with pytest.raises(ValueError):
        await repo.bind_job(ctx_a, "conv-jobs-other", "job-1")
    assert await repo.get_thread(ctx_a, "conv-jobs-other") is None

    assert await repo.get_thread_by_job(ctx_a, "job-unknown") is None
    assert await repo.get_thread_by_job(ctx_a, "   ") is None
    assert await repo.get_thread_by_job(ctx_b, "job-1") is None
    with pytest.raises(ValueError):
        await repo.bind_job(ctx_a, "conv-jobs", "   ")

    # append_message with job_id binds the job as well.
    message = await repo.append_message(
        ctx_a,
        "conv-jobs",
        role=MessageRole.USER,
        content="hello",
        job_id="job-2",
    )
    assert message.job_id == "job-2"
    updated = await repo.get_thread(ctx_a, "conv-jobs")
    assert updated is not None
    assert updated.last_job_id == "job-2"
    found_after_append = await repo.get_thread_by_job(ctx_a, "job-2")
    assert found_after_append is not None
    assert found_after_append.conversation_id == "conv-jobs"

    # Same job_id may bind independently in another workspace.
    await repo.bind_job(ctx_b, "conv-jobs", "job-1")
    found_b = await repo.get_thread_by_job(ctx_b, "job-1")
    assert found_b is not None
    assert found_b.workspace_id == ctx_b.workspace_id
    assert found_b.conversation_id == "conv-jobs"

    # A job already bound to one conversation cannot be re-bound to another.
    with pytest.raises(ValueError):
        await repo.append_message(
            ctx_a,
            "conv-jobs-other",
            role=MessageRole.USER,
            content="conflict",
            job_id="job-1",
        )


async def assert_workspace_isolation_for_shared_ids(
    repo: ConversationRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx_a, ctx_b = ctx_factory(), ctx_factory()
    thread_a = await repo.ensure_thread(ctx_a, "shared-conv", agent_id="agent-a")
    thread_b = await repo.ensure_thread(ctx_b, "shared-conv", agent_id="agent-b")
    assert thread_a.workspace_id == ctx_a.workspace_id
    assert thread_b.workspace_id == ctx_b.workspace_id
    assert thread_a.agent_id == "agent-a"
    assert thread_b.agent_id == "agent-b"

    await repo.set_mode(
        ctx_a, "shared-conv", ConversationMode.HUMAN_CONTROL, actor="operator-a"
    )
    stored_b = await repo.get_thread(ctx_b, "shared-conv")
    assert stored_b is not None
    assert stored_b.mode is ConversationMode.ACTIVE
    assert stored_b.mode_updated_by is None

    await repo.append_message(
        ctx_a,
        "shared-conv",
        role=MessageRole.USER,
        content="only in workspace A",
        message_id="shared-message",
        job_id="shared-job",
    )
    assert await repo.list_messages(ctx_b, "shared-conv") == []
    assert await repo.get_thread_by_job(ctx_b, "shared-job") is None

    # The same message_id and job_id remain independent per workspace.
    await repo.append_message(
        ctx_b,
        "shared-conv",
        role=MessageRole.USER,
        content="only in workspace B",
        message_id="shared-message",
        job_id="shared-job",
    )
    messages_a = await repo.list_messages(ctx_a, "shared-conv")
    messages_b = await repo.list_messages(ctx_b, "shared-conv")
    assert len(messages_a) == 1 and messages_a[0].content == "only in workspace A"
    assert len(messages_b) == 1 and messages_b[0].content == "only in workspace B"
    assert messages_a[0].seq == 1 and messages_b[0].seq == 1

    found_a = await repo.get_thread_by_job(ctx_a, "shared-job")
    found_b = await repo.get_thread_by_job(ctx_b, "shared-job")
    assert found_a is not None and found_a.workspace_id == ctx_a.workspace_id
    assert found_b is not None and found_b.workspace_id == ctx_b.workspace_id


async def assert_append_message_validates_inputs_without_orphan_thread(
    repo: ConversationRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
    invalid_cases = (
        {"role": "bad", "content": "hi", "channel": "web", "locale": "en"},
        {"role": MessageRole.USER, "content": None, "channel": "web", "locale": "en"},
        {"role": MessageRole.USER, "content": "hi", "channel": 123, "locale": "en"},
        {"role": MessageRole.USER, "content": "hi", "channel": "web", "locale": None},
    )
    for idx, kwargs in enumerate(invalid_cases):
        conv_id = f"conv-invalid-{idx}"
        with pytest.raises(ValueError):
            await repo.append_message(ctx, conv_id, **kwargs)  # type: ignore[arg-type]
        assert await repo.get_thread(ctx, conv_id) is None

    existing = await repo.append_message(
        ctx,
        "conv-invalid-existing",
        role=MessageRole.USER,
        content="original",
        message_id="m-existing",
    )
    assert existing.content == "original"

    existing_invalid_cases = (
        {"role": "bad", "content": "changed", "channel": "web", "locale": "en"},
        {"role": MessageRole.USER, "content": None, "channel": "web", "locale": "en"},
        {"role": MessageRole.USER, "content": "changed", "channel": 123, "locale": "en"},
        {"role": MessageRole.USER, "content": "changed", "channel": "web", "locale": 123},
    )
    for kwargs in existing_invalid_cases:
        with pytest.raises(ValueError):
            await repo.append_message(
                ctx,
                "conv-invalid-existing",
                message_id="m-existing",
                **kwargs,  # type: ignore[arg-type]
            )
