"""Repository and service ports for durable conversation threads (§4.2).

Both protocols are workspace-scoped: every method requires a
:class:`~felops.domain.workspace.WorkspaceContext`, and implementations must
never let a thread, message sequence, or job binding leak across workspaces.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from felops.domain.agent import DEFAULT_SUB_AGENT_ID
from felops.domain.conversation import (
    ConversationMode,
    MessageRole,
    Thread,
    ThreadMessage,
)
from felops.domain.workspace import WorkspaceContext


@runtime_checkable
class ConversationRepository(Protocol):
    """Workspace-scoped persistence port for conversation threads."""

    async def get_thread(
        self, ctx: WorkspaceContext, conversation_id: str
    ) -> Thread | None:
        """Return the thread for ``conversation_id`` in ``ctx.workspace_id``."""

    async def ensure_thread(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        *,
        agent_id: str | None = None,
        active_sub_agent_id: str = DEFAULT_SUB_AGENT_ID,
    ) -> Thread:
        """Return the existing thread, creating an ``active`` one when missing.

        ``agent_id`` fills a thread only when it is currently ``None``; an
        existing mode and its ``mode_updated_*`` metadata are never overwritten.
        Raises :class:`~felops.domain.conversation.InvalidSubAgentError` for a
        non-default ``active_sub_agent_id`` in V1.
        """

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
        """Atomically transition the thread to ``mode``.

        Returns ``(thread, changed)``.  When ``expected_modes`` is supplied and
        the current mode is not in it, the thread is returned unchanged with
        ``changed=False``.  Disallowed transitions raise
        :class:`~felops.domain.conversation.InvalidModeTransitionError`.

        A missing thread is created in ``mode`` when ``expected_modes`` is
        ``None`` or contains ``ACTIVE``; otherwise a default ``ACTIVE`` thread
        is created and returned with ``changed=False``.
        """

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
        """Append a message with the next 1-based ``seq`` and return it.

        Reusing an existing ``message_id`` returns the stored message without
        bumping ``seq`` or ``message_count``.  Supplying ``job_id`` also binds
        the job to this conversation when it is not bound elsewhere.
        """

    async def list_messages(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        *,
        limit: int | None = None,
    ) -> list[ThreadMessage]:
        """Return messages in ascending ``seq`` order, optionally the latest ``limit``."""

    async def bind_job(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        job_id: str,
        *,
        agent_id: str | None = None,
    ) -> Thread:
        """Bind ``job_id`` to the conversation and return the updated thread.

        Re-binding the same pair is idempotent.  Binding a job that already
        belongs to another conversation in the workspace raises ``ValueError``.
        """

    async def get_thread_by_job(
        self, ctx: WorkspaceContext, job_id: str
    ) -> Thread | None:
        """Return the thread bound to ``job_id`` in ``ctx.workspace_id``, if any."""


@runtime_checkable
class ConversationManagerPort(Protocol):
    """Service port for conversation thread management."""

    async def get_thread(
        self, ctx: WorkspaceContext, conversation_id: str
    ) -> Thread | None:
        """Return the thread for ``conversation_id`` in ``ctx.workspace_id``."""

    async def get_or_create_thread(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        *,
        agent_id: str | None = None,
    ) -> Thread:
        """Return the existing thread or create an ``active`` one."""

    async def set_mode(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        mode: ConversationMode,
        *,
        actor: str,
        agent_id: str | None = None,
    ) -> Thread:
        """Transition the thread to ``mode`` and return it."""

    async def request_assistance(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        *,
        actor: str = "system",
        agent_id: str | None = None,
    ) -> tuple[Thread, bool]:
        """Move ``active`` to ``assistance_requested`` without overwriting takeover."""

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
        """Append a message and return it."""

    async def list_messages(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        *,
        limit: int | None = None,
    ) -> list[ThreadMessage]:
        """Return messages in ascending ``seq`` order, optionally the latest ``limit``."""

    async def bind_job(
        self,
        ctx: WorkspaceContext,
        conversation_id: str,
        job_id: str,
        *,
        agent_id: str | None = None,
    ) -> Thread:
        """Bind ``job_id`` to the conversation and return the updated thread."""

    async def get_thread_for_job(
        self, ctx: WorkspaceContext, job_id: str
    ) -> Thread | None:
        """Return the thread bound to ``job_id`` in ``ctx.workspace_id``, if any."""
