"""Conversation Manager service and in-memory repository.

``InMemoryConversationRepository`` is the reference implementation of
:class:`felops.ports.conversations.ConversationRepository` for tests and
Postgres-free runs.  ``ConversationManager`` enforces input validation and
race-safe assistance requests on top of any repository implementation.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from felops.domain.agent import DEFAULT_SUB_AGENT_ID
from felops.domain.conversation import (
    ConversationMode,
    InvalidModeTransitionError,
    InvalidSubAgentError,
    MessageRole,
    Thread,
    ThreadMessage,
    validate_mode_transition,
)
from felops.domain.workspace import WorkspaceContext
from felops.ports.conversations import ConversationRepository


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _clean_required(value: str, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a non-blank string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field} must not be blank")
    return cleaned


def _clean_optional(value: str | None, field: str) -> str | None:
    if value is None:
        return None
    return _clean_required(value, field)


def _clean_active_sub_agent(value: str) -> str:
    if not isinstance(value, str):
        raise InvalidSubAgentError(str(value))
    cleaned = value.strip()
    if cleaned != DEFAULT_SUB_AGENT_ID:
        raise InvalidSubAgentError(value)
    return cleaned


class InMemoryConversationRepository:
    """Workspace-scoped in-memory implementation of ``ConversationRepository``."""

    def __init__(self) -> None:
        self._threads: dict[tuple[str, str], Thread] = {}
        self._messages: dict[tuple[str, str], list[ThreadMessage]] = {}
        self._message_index: dict[tuple[str, str], dict[str, ThreadMessage]] = {}
        self._job_bindings: dict[tuple[str, str], str] = {}
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._lock_refs: dict[tuple[str, str], int] = {}

    @asynccontextmanager
    async def _acquire_lock(self, key: tuple[str, str]) -> AsyncIterator[None]:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        self._lock_refs[key] = self._lock_refs.get(key, 0) + 1
        try:
            async with lock:
                yield
        finally:
            remaining = self._lock_refs.get(key, 1) - 1
            if remaining <= 0:
                self._lock_refs.pop(key, None)
                if self._locks.get(key) is lock:
                    self._locks.pop(key, None)
            else:
                self._lock_refs[key] = remaining

    @staticmethod
    def _copy(thread: Thread) -> Thread:
        return thread.model_copy(deep=True)

    def _ensure_thread_unlocked(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        *,
        agent_id: str | None = None,
        active_sub_agent_id: str = DEFAULT_SUB_AGENT_ID,
    ) -> Thread:
        key = (ctx.workspace_id, conversation_id)
        existing = self._threads.get(key)
        if existing is not None:
            if existing.agent_id is None and agent_id is not None:
                existing = existing.model_copy(
                    update={"agent_id": agent_id, "updated_at": _now()}
                )
                self._threads[key] = existing
            return existing

        now = _now()
        thread = Thread(
            workspace_id=ctx.workspace_id,
            conversation_id=conversation_id,
            agent_id=agent_id,
            active_sub_agent_id=active_sub_agent_id,
            created_at=now,
            updated_at=now,
        )
        self._threads[key] = thread
        self._messages.setdefault(key, [])
        self._message_index.setdefault(key, {})
        return thread

    def _bind_job_unlocked(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        job_id: str,
    ) -> None:
        binding_key = (ctx.workspace_id, job_id)
        bound = self._job_bindings.get(binding_key)
        if bound is not None and bound != conversation_id:
            raise ValueError(
                f"job_id {job_id!r} is already bound to conversation {bound!r}"
            )
        self._job_bindings[binding_key] = conversation_id

    async def get_thread(
        self, ctx: WorkspaceContext, conversation_id: str
    ) -> Thread | None:
        clean_conv = _clean_required(conversation_id, "conversation_id")
        thread = self._threads.get((ctx.workspace_id, clean_conv))
        return self._copy(thread) if thread is not None else None

    async def ensure_thread(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        *,
        agent_id: str | None = None,
        active_sub_agent_id: str = DEFAULT_SUB_AGENT_ID,
    ) -> Thread:
        clean_conv = _clean_required(conversation_id, "conversation_id")
        clean_agent = _clean_optional(agent_id, "agent_id")
        clean_sub = _clean_active_sub_agent(active_sub_agent_id)
        key = (ctx.workspace_id, clean_conv)
        async with self._acquire_lock(key):
            thread = self._ensure_thread_unlocked(
                ctx,
                clean_conv,
                agent_id=clean_agent,
                active_sub_agent_id=clean_sub,
            )
            return self._copy(thread)

    async def set_mode(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        mode: ConversationMode,
        *,
        actor: str,
        expected_modes: frozenset[ConversationMode] | None = None,
        agent_id: str | None = None,
    ) -> tuple[Thread, bool]:
        clean_conv = _clean_required(conversation_id, "conversation_id")
        clean_actor = _clean_required(actor, "actor")
        clean_agent = _clean_optional(agent_id, "agent_id")
        target = ConversationMode(mode)
        expected = (
            None
            if expected_modes is None
            else frozenset(ConversationMode(item) for item in expected_modes)
        )
        key = (ctx.workspace_id, clean_conv)

        async with self._acquire_lock(key):
            thread = self._threads.get(key)
            if thread is None:
                if expected is not None and ConversationMode.ACTIVE not in expected:
                    thread = self._ensure_thread_unlocked(
                        ctx, clean_conv, agent_id=clean_agent
                    )
                    return self._copy(thread), False
                # ACTIVE can transition to all four modes, so target is always valid here.
                now = _now()
                thread = Thread(
                    workspace_id=ctx.workspace_id,
                    conversation_id=clean_conv,
                    agent_id=clean_agent,
                    mode=target,
                    mode_updated_by=clean_actor,
                    mode_updated_at=now,
                    created_at=now,
                    updated_at=now,
                )
                self._threads[key] = thread
                self._messages.setdefault(key, [])
                self._message_index.setdefault(key, {})
                return self._copy(thread), True

            if expected is not None and thread.mode not in expected:
                return self._copy(thread), False
            if not validate_mode_transition(thread.mode, target):
                raise InvalidModeTransitionError(thread.mode, target)

            now = _now()
            updates = {
                "mode": target,
                "mode_updated_by": clean_actor,
                "mode_updated_at": now,
                "updated_at": now,
            }
            if thread.agent_id is None and clean_agent is not None:
                updates["agent_id"] = clean_agent
            thread = thread.model_copy(update=updates)
            self._threads[key] = thread
            return self._copy(thread), True

    async def append_message(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        *,
        role: MessageRole,
        content: str,
        message_id: str | None = None,
        sender_id: str | None = None,
        sender_name: str | None = None,
        job_id: str | None = None,
        channel: str = "",
        locale: str = "en",
        agent_id: str | None = None,
    ) -> ThreadMessage:
        clean_conv = _clean_required(conversation_id, "conversation_id")
        clean_agent = _clean_optional(agent_id, "agent_id")
        clean_job = _clean_optional(job_id, "job_id")
        clean_message_id = _clean_optional(message_id, "message_id")
        resolved_message_id = clean_message_id or str(uuid.uuid4())
        resolved_role = MessageRole(role)
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        if not isinstance(channel, str):
            raise ValueError("channel must be a string")
        if not isinstance(locale, str):
            raise ValueError("locale must be a string")
        key = (ctx.workspace_id, clean_conv)

        async with self._acquire_lock(key):
            if clean_job is not None:
                bound = self._job_bindings.get((ctx.workspace_id, clean_job))
                if bound is not None and bound != clean_conv:
                    raise ValueError(
                        f"job_id {clean_job!r} is already bound to conversation "
                        f"{bound!r}"
                    )
            thread = self._ensure_thread_unlocked(
                ctx, clean_conv, agent_id=clean_agent
            )
            index = self._message_index.setdefault(key, {})
            existing = index.get(resolved_message_id)
            if existing is not None:
                return existing.model_copy(deep=True)

            seq = thread.message_count + 1
            now = _now()
            message = ThreadMessage(
                message_id=resolved_message_id,
                workspace_id=ctx.workspace_id,
                conversation_id=clean_conv,
                seq=seq,
                role=resolved_role,
                content=content,
                sender_id=sender_id,
                sender_name=sender_name,
                job_id=clean_job,
                channel=channel,
                locale=locale,
                created_at=now,
            )
            updates = {"message_count": seq, "updated_at": now}
            if clean_job is not None:
                self._bind_job_unlocked(ctx, clean_conv, clean_job)
                updates["last_job_id"] = clean_job
            thread = thread.model_copy(update=updates)
            self._threads[key] = thread
            self._messages.setdefault(key, []).append(message)
            index[resolved_message_id] = message
            return message.model_copy(deep=True)

    async def list_messages(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        *,
        limit: int | None = None,
    ) -> list[ThreadMessage]:
        clean_conv = _clean_required(conversation_id, "conversation_id")
        if limit is not None and limit <= 0:
            return []
        key = (ctx.workspace_id, clean_conv)
        if key not in self._threads:
            return []
        messages = sorted(self._messages.get(key, []), key=lambda item: item.seq)
        if limit is not None:
            messages = messages[-limit:]
        return [message.model_copy(deep=True) for message in messages]

    async def bind_job(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        job_id: str,
        *,
        agent_id: str | None = None,
    ) -> Thread:
        clean_conv = _clean_required(conversation_id, "conversation_id")
        clean_job = _clean_required(job_id, "job_id")
        clean_agent = _clean_optional(agent_id, "agent_id")
        key = (ctx.workspace_id, clean_conv)

        async with self._acquire_lock(key):
            bound = self._job_bindings.get((ctx.workspace_id, clean_job))
            if bound is not None and bound != clean_conv:
                raise ValueError(
                    f"job_id {clean_job!r} is already bound to conversation {bound!r}"
                )
            thread = self._ensure_thread_unlocked(
                ctx, clean_conv, agent_id=clean_agent
            )
            self._bind_job_unlocked(ctx, clean_conv, clean_job)
            thread = thread.model_copy(
                update={"last_job_id": clean_job, "updated_at": _now()}
            )
            self._threads[key] = thread
            return self._copy(thread)

    async def get_thread_by_job(
        self, ctx: WorkspaceContext, job_id: str
    ) -> Thread | None:
        if not isinstance(job_id, str):
            return None
        clean_job = job_id.strip()
        if not clean_job:
            return None
        conversation_id = self._job_bindings.get((ctx.workspace_id, clean_job))
        if conversation_id is None:
            return None
        thread = self._threads.get((ctx.workspace_id, conversation_id))
        return self._copy(thread) if thread is not None else None


class ConversationManager:
    """Service-level façade over a :class:`ConversationRepository`."""

    def __init__(self, repo: ConversationRepository | None = None) -> None:
        self._repo: ConversationRepository = (
            repo if repo is not None else InMemoryConversationRepository()
        )

    @property
    def repository(self) -> ConversationRepository:
        """Return the underlying repository (useful for DI diagnostics/tests)."""
        return self._repo

    async def get_thread(
        self, ctx: WorkspaceContext, conversation_id: str
    ) -> Thread | None:
        clean_conv = _clean_required(conversation_id, "conversation_id")
        return await self._repo.get_thread(ctx, clean_conv)

    async def get_or_create_thread(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        *,
        agent_id: str | None = None,
    ) -> Thread:
        clean_conv = _clean_required(conversation_id, "conversation_id")
        clean_agent = _clean_optional(agent_id, "agent_id")
        return await self._repo.ensure_thread(ctx, clean_conv, agent_id=clean_agent)

    async def set_mode(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        mode: ConversationMode,
        *,
        actor: str,
        agent_id: str | None = None,
    ) -> Thread:
        clean_conv = _clean_required(conversation_id, "conversation_id")
        clean_actor = _clean_required(actor, "actor")
        clean_agent = _clean_optional(agent_id, "agent_id")
        thread, _ = await self._repo.set_mode(
            ctx,
            clean_conv,
            mode,
            actor=clean_actor,
            agent_id=clean_agent,
        )
        return thread

    async def request_assistance(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        *,
        actor: str = "system",
        agent_id: str | None = None,
    ) -> tuple[Thread, bool]:
        clean_conv = _clean_required(conversation_id, "conversation_id")
        clean_actor = _clean_required(actor, "actor")
        clean_agent = _clean_optional(agent_id, "agent_id")
        return await self._repo.set_mode(
            ctx,
            clean_conv,
            ConversationMode.ASSISTANCE_REQUESTED,
            actor=clean_actor,
            expected_modes=frozenset({ConversationMode.ACTIVE}),
            agent_id=clean_agent,
        )

    async def append(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        *,
        role: MessageRole,
        content: str,
        message_id: str | None = None,
        sender_id: str | None = None,
        sender_name: str | None = None,
        job_id: str | None = None,
        channel: str = "",
        locale: str = "en",
        agent_id: str | None = None,
    ) -> ThreadMessage:
        clean_conv = _clean_required(conversation_id, "conversation_id")
        clean_agent = _clean_optional(agent_id, "agent_id")
        clean_job = _clean_optional(job_id, "job_id")
        clean_message_id = _clean_optional(message_id, "message_id")
        return await self._repo.append_message(
            ctx,
            clean_conv,
            role=role,
            content=content,
            message_id=clean_message_id,
            sender_id=sender_id,
            sender_name=sender_name,
            job_id=clean_job,
            channel=channel,
            locale=locale,
            agent_id=clean_agent,
        )

    async def list_messages(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        *,
        limit: int | None = None,
    ) -> list[ThreadMessage]:
        clean_conv = _clean_required(conversation_id, "conversation_id")
        return await self._repo.list_messages(ctx, clean_conv, limit=limit)

    async def bind_job(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        job_id: str,
        *,
        agent_id: str | None = None,
    ) -> Thread:
        clean_conv = _clean_required(conversation_id, "conversation_id")
        clean_job = _clean_required(job_id, "job_id")
        clean_agent = _clean_optional(agent_id, "agent_id")
        return await self._repo.bind_job(
            ctx, clean_conv, clean_job, agent_id=clean_agent
        )

    async def get_thread_for_job(
        self, ctx: WorkspaceContext, job_id: str
    ) -> Thread | None:
        clean_job = _clean_required(job_id, "job_id")
        return await self._repo.get_thread_by_job(ctx, clean_job)
