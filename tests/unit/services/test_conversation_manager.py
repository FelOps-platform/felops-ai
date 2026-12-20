"""Unit tests for ConversationManager and InMemoryConversationRepository."""

from __future__ import annotations

import uuid
from collections.abc import Callable

import pytest

from felops.domain.agent import DEFAULT_SUB_AGENT_ID
from felops.domain.conversation import (
    ConversationMode,
    InvalidSubAgentError,
    MessageRole,
    Thread,
)
from felops.domain.workspace import WorkspaceContext
from felops.ports.conversations import ConversationManagerPort, ConversationRepository
from felops.services.conversation_manager import (
    ConversationManager,
    InMemoryConversationRepository,
)
from tests.fakes.conversation_contract import (
    assert_append_message_seq_idempotency_and_limit,
    assert_append_message_validates_inputs_without_orphan_thread,
    assert_bind_job_and_get_thread_by_job,
    assert_concurrent_append_message_unique_sequences,
    assert_concurrent_set_mode_race_safety,
    assert_ensure_thread_defaults_and_v1_pinning,
    assert_get_thread_returns_deep_copy,
    assert_set_mode_expected_modes_guard,
    assert_set_mode_forbids_regression_to_assistance_requested,
    assert_set_mode_transition_matrix,
    assert_workspace_isolation_for_shared_ids,
)


def _ctx() -> WorkspaceContext:
    return WorkspaceContext(workspace_id=f"ws-{uuid.uuid4().hex[:12]}")


@pytest.fixture
def repo() -> ConversationRepository:
    return InMemoryConversationRepository()


@pytest.fixture
def manager() -> ConversationManager:
    return ConversationManager()


@pytest.fixture
def ctx() -> WorkspaceContext:
    return _ctx()


# InMemoryConversationRepository contract parity


@pytest.mark.asyncio
async def test_ensure_thread_defaults_and_v1_pinning(
    repo: ConversationRepository,
) -> None:
    await assert_ensure_thread_defaults_and_v1_pinning(repo, _ctx)


@pytest.mark.asyncio
async def test_get_thread_returns_deep_copy(repo: ConversationRepository) -> None:
    await assert_get_thread_returns_deep_copy(repo, _ctx)


@pytest.mark.asyncio
async def test_set_mode_transition_matrix(repo: ConversationRepository) -> None:
    await assert_set_mode_transition_matrix(repo, _ctx)


@pytest.mark.asyncio
async def test_set_mode_forbids_regression_to_assistance_requested(
    repo: ConversationRepository,
) -> None:
    await assert_set_mode_forbids_regression_to_assistance_requested(repo, _ctx)


@pytest.mark.asyncio
async def test_set_mode_expected_modes_guard(repo: ConversationRepository) -> None:
    await assert_set_mode_expected_modes_guard(repo, _ctx)


@pytest.mark.asyncio
async def test_append_message_seq_idempotency_and_limit(
    repo: ConversationRepository,
) -> None:
    await assert_append_message_seq_idempotency_and_limit(repo, _ctx)


@pytest.mark.asyncio
async def test_append_message_validates_inputs_without_orphan_thread(
    repo: ConversationRepository,
) -> None:
    await assert_append_message_validates_inputs_without_orphan_thread(repo, _ctx)


@pytest.mark.asyncio
async def test_concurrent_append_message_unique_sequences(
    repo: ConversationRepository,
) -> None:
    await assert_concurrent_append_message_unique_sequences(repo, _ctx)


@pytest.mark.asyncio
async def test_concurrent_set_mode_race_safety(repo: ConversationRepository) -> None:
    await assert_concurrent_set_mode_race_safety(repo, _ctx)


@pytest.mark.asyncio
async def test_bind_job_and_get_thread_by_job(repo: ConversationRepository) -> None:
    await assert_bind_job_and_get_thread_by_job(repo, _ctx)


@pytest.mark.asyncio
async def test_workspace_isolation_for_shared_ids(
    repo: ConversationRepository,
) -> None:
    await assert_workspace_isolation_for_shared_ids(repo, _ctx)


# Repository-level validation


def test_repository_satisfies_protocol() -> None:
    repo = InMemoryConversationRepository()
    assert isinstance(repo, ConversationRepository)


@pytest.mark.asyncio
async def test_repository_rejects_blank_ids_actor_and_bad_sub_agent(
    repo: InMemoryConversationRepository, ctx: WorkspaceContext
) -> None:
    for blank in ("", "   ", "\t\n"):
        with pytest.raises(ValueError):
            await repo.get_thread(ctx, blank)
        with pytest.raises(ValueError):
            await repo.ensure_thread(ctx, blank)
        with pytest.raises(ValueError):
            await repo.set_mode(ctx, "conv-1", ConversationMode.ACTIVE, actor=blank)
        with pytest.raises(ValueError):
            await repo.set_mode(ctx, blank, ConversationMode.ACTIVE, actor="operator")
        with pytest.raises(ValueError):
            await repo.append_message(
                ctx, "conv-1", role=MessageRole.USER, content="x", job_id=blank
            )
        with pytest.raises(ValueError):
            await repo.append_message(
                ctx, "conv-1", role=MessageRole.USER, content="x", agent_id=blank
            )
        with pytest.raises(ValueError):
            await repo.list_messages(ctx, blank)
        with pytest.raises(ValueError):
            await repo.bind_job(ctx, "conv-1", blank)

    with pytest.raises(InvalidSubAgentError):
        await repo.ensure_thread(ctx, "conv-1", active_sub_agent_id="other")
    with pytest.raises(InvalidSubAgentError):
        await repo.ensure_thread(ctx, "conv-1", active_sub_agent_id=" ")


@pytest.mark.asyncio
async def test_missing_thread_set_mode_creates_target_mode(
    repo: InMemoryConversationRepository, ctx: WorkspaceContext
) -> None:
    thread, changed = await repo.set_mode(
        ctx,
        "conv-new",
        ConversationMode.HUMAN_CONTROL,
        actor="operator",
        agent_id="agent-1",
    )
    assert changed is True
    assert thread.mode is ConversationMode.HUMAN_CONTROL
    assert thread.mode_updated_by == "operator"
    assert thread.mode_updated_at is not None
    assert thread.agent_id == "agent-1"
    assert thread.updated_at >= thread.created_at
    stored = await repo.get_thread(ctx, "conv-new")
    assert stored is not None
    assert stored.mode is ConversationMode.HUMAN_CONTROL


# ConversationManager


def test_manager_defaults_to_in_memory_repository(manager: ConversationManager) -> None:
    assert isinstance(manager.repository, InMemoryConversationRepository)
    assert isinstance(manager, ConversationManagerPort)


def test_manager_accepts_custom_repository() -> None:
    repo = InMemoryConversationRepository()
    manager = ConversationManager(repo)
    assert manager.repository is repo


@pytest.mark.asyncio
async def test_manager_get_or_create_thread_and_set_mode(
    manager: ConversationManager, ctx: WorkspaceContext
) -> None:
    assert await manager.get_thread(ctx, "conv-1") is None
    thread = await manager.get_or_create_thread(ctx, "  conv-1  ", agent_id="agent-1")
    assert isinstance(thread, Thread)
    assert thread.conversation_id == "conv-1"
    assert thread.agent_id == "agent-1"
    assert thread.active_sub_agent_id == DEFAULT_SUB_AGENT_ID
    assert thread.mode is ConversationMode.ACTIVE

    updated = await manager.set_mode(
        ctx, "conv-1", ConversationMode.HUMAN_CONTROL, actor="operator"
    )
    assert updated.mode is ConversationMode.HUMAN_CONTROL
    assert updated.mode_updated_by == "operator"
    stored = await manager.get_thread(ctx, "conv-1")
    assert stored is not None
    assert stored.mode is ConversationMode.HUMAN_CONTROL


@pytest.mark.asyncio
async def test_manager_request_assistance_from_active(
    manager: ConversationManager, ctx: WorkspaceContext
) -> None:
    await manager.get_or_create_thread(ctx, "conv-1")
    thread, changed = await manager.request_assistance(ctx, "conv-1")
    assert changed is True
    assert thread.mode is ConversationMode.ASSISTANCE_REQUESTED
    assert thread.mode_updated_by == "system"

    stored = await manager.get_thread(ctx, "conv-1")
    assert stored is not None
    assert stored.mode is ConversationMode.ASSISTANCE_REQUESTED


@pytest.mark.asyncio
async def test_manager_request_assistance_on_missing_thread_creates_requested(
    manager: ConversationManager, ctx: WorkspaceContext
) -> None:
    thread, changed = await manager.request_assistance(
        ctx, "conv-missing", actor="worker", agent_id="agent-1"
    )
    assert changed is True
    assert thread.mode is ConversationMode.ASSISTANCE_REQUESTED
    assert thread.mode_updated_by == "worker"
    assert thread.agent_id == "agent-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "locked_mode", [ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED]
)
async def test_manager_request_assistance_never_overwrites_takeover_or_closed(
    manager: ConversationManager,
    ctx: WorkspaceContext,
    locked_mode: ConversationMode,
) -> None:
    await manager.get_or_create_thread(ctx, "conv-1")
    await manager.set_mode(ctx, "conv-1", locked_mode, actor="operator")
    thread, changed = await manager.request_assistance(ctx, "conv-1", actor="ai")
    assert changed is False
    assert thread.mode is locked_mode
    assert thread.mode_updated_by == "operator"
    stored = await manager.get_thread(ctx, "conv-1")
    assert stored is not None
    assert stored.mode is locked_mode


@pytest.mark.asyncio
async def test_manager_append_list_and_job_binding(
    manager: ConversationManager, ctx: WorkspaceContext
) -> None:
    thread = await manager.bind_job(ctx, "conv-1", "job-1")
    assert thread.last_job_id == "job-1"
    found = await manager.get_thread_for_job(ctx, "job-1")
    assert found is not None
    assert found.conversation_id == "conv-1"

    message = await manager.append(
        ctx,
        "conv-1",
        role=MessageRole.USER,
        content="hello",
        message_id="m-1",
        job_id="job-1",
    )
    assert message.seq == 1
    assert message.message_id == "m-1"
    assert message.job_id == "job-1"

    duplicate = await manager.append(
        ctx,
        "conv-1",
        role=MessageRole.USER,
        content="different",
        message_id="m-1",
    )
    assert duplicate.content == "hello"
    assert duplicate.seq == 1

    messages = await manager.list_messages(ctx, "conv-1")
    assert [item.seq for item in messages] == [1]
    assert await manager.list_messages(ctx, "conv-1", limit=0) == []
    assert await manager.get_thread_for_job(ctx, "job-unknown") is None


@pytest.mark.asyncio
async def test_manager_returns_isolated_thread_copies(
    manager: ConversationManager, ctx: WorkspaceContext
) -> None:
    thread = await manager.get_or_create_thread(ctx, "conv-copy")
    thread.mode = ConversationMode.HUMAN_CONTROL
    thread.message_count = 99
    thread.agent_id = "tampered"
    stored = await manager.get_thread(ctx, "conv-copy")
    assert stored is not None
    assert stored.mode is ConversationMode.ACTIVE
    assert stored.message_count == 0
    assert stored.agent_id is None


@pytest.mark.asyncio
async def test_manager_rejects_blank_inputs(
    manager: ConversationManager, ctx: WorkspaceContext
) -> None:
    for blank in ("", "   ", "\t\n"):
        with pytest.raises(ValueError):
            await manager.get_thread(ctx, blank)
        with pytest.raises(ValueError):
            await manager.get_or_create_thread(ctx, blank)
        with pytest.raises(ValueError):
            await manager.get_or_create_thread(ctx, "conv-1", agent_id=blank)
        with pytest.raises(ValueError):
            await manager.set_mode(ctx, blank, ConversationMode.ACTIVE, actor="operator")
        with pytest.raises(ValueError):
            await manager.set_mode(
                ctx, "conv-1", ConversationMode.ACTIVE, actor=blank
            )
        with pytest.raises(ValueError):
            await manager.set_mode(
                ctx,
                "conv-1",
                ConversationMode.ACTIVE,
                actor="operator",
                agent_id=blank,
            )
        with pytest.raises(ValueError):
            await manager.request_assistance(ctx, blank)
        with pytest.raises(ValueError):
            await manager.request_assistance(ctx, "conv-1", actor=blank)
        with pytest.raises(ValueError):
            await manager.append(ctx, blank, role=MessageRole.USER, content="x")
        with pytest.raises(ValueError):
            await manager.append(
                ctx, "conv-1", role=MessageRole.USER, content="x", message_id=blank
            )
        with pytest.raises(ValueError):
            await manager.append(
                ctx, "conv-1", role=MessageRole.USER, content="x", job_id=blank
            )
        with pytest.raises(ValueError):
            await manager.list_messages(ctx, blank)
        with pytest.raises(ValueError):
            await manager.bind_job(ctx, blank, "job-1")
        with pytest.raises(ValueError):
            await manager.bind_job(ctx, "conv-1", blank)
        with pytest.raises(ValueError):
            await manager.get_thread_for_job(ctx, blank)


@pytest.mark.asyncio
async def test_manager_forwards_expected_mode_guards_and_validation(
    ctx: WorkspaceContext,
) -> None:
    calls: list[tuple[object, ...]] = []

    class _RecordingRepo(InMemoryConversationRepository):
        async def set_mode(self, *args, **kwargs):  # type: ignore[override]
            calls.append((args, kwargs))
            return await super().set_mode(*args, **kwargs)

    manager = ConversationManager(_RecordingRepo())
    thread = await manager.set_mode(
        ctx, "conv-1", ConversationMode.CLOSED, actor="operator", agent_id="agent-1"
    )
    assert thread.mode is ConversationMode.CLOSED
    assert calls[-1][1]["actor"] == "operator"
    assert calls[-1][1]["agent_id"] == "agent-1"

    asserted, changed = await manager.request_assistance(ctx, "conv-1")
    assert changed is False
    assert asserted.mode is ConversationMode.CLOSED
    _, kwargs = calls[-1]
    assert kwargs["expected_modes"] == frozenset({ConversationMode.ACTIVE})
    assert kwargs["actor"] == "system"


def test_contract_ctx_factory_returns_distinct_workspaces() -> None:
    factory: Callable[[], WorkspaceContext] = _ctx
    assert factory().workspace_id != factory().workspace_id


@pytest.mark.asyncio
async def test_in_memory_repository_evicts_idle_locks(
    ctx: WorkspaceContext,
) -> None:
    repo = InMemoryConversationRepository()
    await repo.ensure_thread(ctx, "conv-lock")
    await repo.set_mode(ctx, "conv-lock", ConversationMode.HUMAN_CONTROL, actor="op")
    await repo.append_message(
        ctx, "conv-lock", role=MessageRole.USER, content="hi", job_id="job-lock"
    )
    await repo.bind_job(ctx, "conv-lock", "job-lock-2")
    with pytest.raises(ValueError):
        await repo.bind_job(ctx, "conv-conflict", "job-lock")
    with pytest.raises(ValueError):
        await repo.append_message(ctx, "conv-invalid", role="bad", content="hi")  # type: ignore[arg-type]

    assert repo._locks == {}
    assert repo._lock_refs == {}
