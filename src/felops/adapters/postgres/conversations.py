"""Postgres-backed ConversationRepository adapter (Task 4.2)."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Any

from psycopg.rows import dict_row

from felops.adapters.postgres.pool import PostgresPool
from felops.domain.agent import DEFAULT_AUDIENCE, DEFAULT_SUB_AGENT_ID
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

_ADVISORY_LOCK = "SELECT pg_advisory_xact_lock(hashtextextended(%(lock_key)s, 42))"

_THREAD_COL_NAMES = (
    "workspace_id",
    "conversation_id",
    "agent_id",
    "active_sub_agent_id",
    "audience",
    "mode",
    "mode_updated_by",
    "mode_updated_at",
    "last_job_id",
    "message_count",
    "created_at",
    "updated_at",
)
_THREAD_COLS = ", ".join(_THREAD_COL_NAMES)
_JOINED_THREAD_COLS = ", ".join(f"c.{col}" for col in _THREAD_COL_NAMES)

_MSG_COLS = (
    "workspace_id, conversation_id, seq, message_id, role, content, "
    "sender_id, sender_name, job_id, channel, locale, created_at"
)

_SELECT_THREAD = f"""
SELECT {_THREAD_COLS}
  FROM conversations
 WHERE workspace_id = %(ws)s AND conversation_id = %(conv)s
"""

_INSERT_DEFAULT_THREAD = f"""
INSERT INTO conversations ({_THREAD_COLS})
VALUES (
    %(ws)s, %(conv)s, %(agent_id)s, %(active_sub_agent_id)s, %(audience)s,
    'active', NULL, NULL, NULL, 0, now(), now()
)
ON CONFLICT (workspace_id, conversation_id) DO NOTHING
RETURNING {_THREAD_COLS}
"""

_FILL_AGENT_ID = f"""
UPDATE conversations
   SET agent_id = %(agent_id)s,
       updated_at = now()
 WHERE workspace_id = %(ws)s
   AND conversation_id = %(conv)s
   AND agent_id IS NULL
RETURNING {_THREAD_COLS}
"""

_INSERT_THREAD_WITH_MODE = f"""
INSERT INTO conversations ({_THREAD_COLS})
VALUES (
    %(ws)s, %(conv)s, %(agent_id)s, %(active_sub_agent_id)s, %(audience)s,
    %(mode)s, %(actor)s, now(), NULL, 0, now(), now()
)
RETURNING {_THREAD_COLS}
"""

_UPDATE_THREAD_MODE = f"""
UPDATE conversations
   SET mode = %(mode)s,
       mode_updated_by = %(actor)s,
       mode_updated_at = now(),
       updated_at = now(),
       agent_id = COALESCE(agent_id, %(agent_id)s)
 WHERE workspace_id = %(ws)s AND conversation_id = %(conv)s
RETURNING {_THREAD_COLS}
"""

_SELECT_JOB_BINDING = """
SELECT conversation_id
  FROM conversation_jobs
 WHERE workspace_id = %(ws)s AND job_id = %(job_id)s
"""

_UPSERT_JOB_BINDING = """
INSERT INTO conversation_jobs (workspace_id, job_id, conversation_id, created_at)
VALUES (%(ws)s, %(job_id)s, %(conv)s, now())
ON CONFLICT (workspace_id, job_id) DO NOTHING
"""

_UPDATE_LAST_JOB = f"""
UPDATE conversations
   SET last_job_id = %(job_id)s,
       updated_at = now()
 WHERE workspace_id = %(ws)s AND conversation_id = %(conv)s
RETURNING {_THREAD_COLS}
"""

_SELECT_THREAD_BY_JOB = f"""
SELECT {_JOINED_THREAD_COLS}
  FROM conversation_jobs j
  JOIN conversations c
    ON c.workspace_id = j.workspace_id
   AND c.conversation_id = j.conversation_id
 WHERE j.workspace_id = %(ws)s AND j.job_id = %(job_id)s
"""

_SELECT_MESSAGE_BY_ID = f"""
SELECT {_MSG_COLS}
  FROM conversation_messages
 WHERE workspace_id = %(ws)s
   AND conversation_id = %(conv)s
   AND message_id = %(message_id)s
"""

_BUMP_MESSAGE_COUNT = """
UPDATE conversations
   SET message_count = message_count + 1,
       last_job_id = COALESCE(%(job_id)s, last_job_id),
       updated_at = now()
 WHERE workspace_id = %(ws)s AND conversation_id = %(conv)s
RETURNING message_count
"""

_INSERT_MESSAGE = f"""
INSERT INTO conversation_messages ({_MSG_COLS})
VALUES (
    %(ws)s, %(conv)s, %(seq)s, %(message_id)s, %(role)s, %(content)s,
    %(sender_id)s, %(sender_name)s, %(job_id)s, %(channel)s, %(locale)s, now()
)
RETURNING {_MSG_COLS}
"""

_LIST_MESSAGES = f"""
SELECT {_MSG_COLS}
  FROM conversation_messages
 WHERE workspace_id = %(ws)s AND conversation_id = %(conv)s
 ORDER BY seq ASC
"""

_LIST_RECENT_MESSAGES = f"""
SELECT {_MSG_COLS}
  FROM (
        SELECT {_MSG_COLS}
          FROM conversation_messages
         WHERE workspace_id = %(ws)s AND conversation_id = %(conv)s
         ORDER BY seq DESC
         LIMIT %(limit)s
       ) AS recent
 ORDER BY seq ASC
"""


def _lock_key(workspace_id: str, conversation_id: str) -> str:
    # Distinct "conv:" prefix prevents advisory-lock collisions with jobs.py.
    return f"conv:{workspace_id}:{conversation_id}"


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


def _row_to_thread(row: Mapping[str, Any]) -> Thread:
    return Thread(
        workspace_id=row["workspace_id"],
        conversation_id=row["conversation_id"],
        agent_id=row["agent_id"],
        active_sub_agent_id=row["active_sub_agent_id"],
        audience=row["audience"],
        mode=ConversationMode(row["mode"]),
        mode_updated_by=row["mode_updated_by"],
        mode_updated_at=row["mode_updated_at"],
        last_job_id=row["last_job_id"],
        message_count=row["message_count"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_message(row: Mapping[str, Any]) -> ThreadMessage:
    return ThreadMessage(
        message_id=row["message_id"],
        workspace_id=row["workspace_id"],
        conversation_id=row["conversation_id"],
        seq=row["seq"],
        role=MessageRole(row["role"]),
        content=row["content"],
        sender_id=row["sender_id"],
        sender_name=row["sender_name"],
        job_id=row["job_id"],
        channel=row["channel"],
        locale=row["locale"],
        created_at=row["created_at"],
    )


async def _ensure_thread_in_tx(
    cur: Any,
    workspace_id: str,
    conversation_id: str,
    *,
    agent_id: str | None = None,
    active_sub_agent_id: str = DEFAULT_SUB_AGENT_ID,
) -> Mapping[str, Any]:
    await cur.execute(
        _INSERT_DEFAULT_THREAD,
        {
            "ws": workspace_id,
            "conv": conversation_id,
            "agent_id": agent_id,
            "active_sub_agent_id": active_sub_agent_id,
            "audience": DEFAULT_AUDIENCE,
        },
    )
    inserted = await cur.fetchone()
    if inserted is not None:
        return inserted

    if agent_id is not None:
        await cur.execute(
            _FILL_AGENT_ID,
            {
                "ws": workspace_id,
                "conv": conversation_id,
                "agent_id": agent_id,
            },
        )
        updated = await cur.fetchone()
        if updated is not None:
            return updated

    await cur.execute(_SELECT_THREAD, {"ws": workspace_id, "conv": conversation_id})
    existing = await cur.fetchone()
    if existing is None:
        raise RuntimeError(
            f"Conversation thread {workspace_id}:{conversation_id} missing after ensure"
        )
    return existing


async def _check_job_conflict_in_tx(
    cur: Any,
    workspace_id: str,
    conversation_id: str,
    job_id: str,
) -> None:
    await cur.execute(
        _SELECT_JOB_BINDING,
        {"ws": workspace_id, "job_id": job_id},
    )
    row = await cur.fetchone()
    if row is not None and row["conversation_id"] != conversation_id:
        raise ValueError(
            f"job_id {job_id!r} is already bound to conversation {row['conversation_id']!r}"
        )


async def _upsert_and_verify_job_binding_in_tx(
    cur: Any,
    workspace_id: str,
    conversation_id: str,
    job_id: str,
) -> None:
    await cur.execute(
        _UPSERT_JOB_BINDING,
        {"ws": workspace_id, "job_id": job_id, "conv": conversation_id},
    )
    await cur.execute(
        _SELECT_JOB_BINDING,
        {"ws": workspace_id, "job_id": job_id},
    )
    row = await cur.fetchone()
    if row is None:
        raise RuntimeError(f"job_id {job_id!r} binding missing after upsert")
    if row["conversation_id"] != conversation_id:
        # Raising inside the transaction rolls back any thread/message writes atomically.
        raise ValueError(
            f"job_id {job_id!r} is already bound to conversation {row['conversation_id']!r}"
        )


class PostgresConversationRepository:
    """Postgres implementation of :class:`felops.ports.conversations.ConversationRepository`."""

    def __init__(self, pool: PostgresPool) -> None:
        self._pool = pool

    async def get_thread(
        self, ctx: WorkspaceContext, conversation_id: str
    ) -> Thread | None:
        clean_conv = _clean_required(conversation_id, "conversation_id")
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(_SELECT_THREAD, {"ws": ctx.workspace_id, "conv": clean_conv})
            row = await cur.fetchone()
        return _row_to_thread(row) if row is not None else None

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
        async with self._pool.transaction() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                _ADVISORY_LOCK,
                {"lock_key": _lock_key(ctx.workspace_id, clean_conv)},
            )
            row = await _ensure_thread_in_tx(
                cur,
                ctx.workspace_id,
                clean_conv,
                agent_id=clean_agent,
                active_sub_agent_id=clean_sub,
            )
        return _row_to_thread(row)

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
        async with self._pool.transaction() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                _ADVISORY_LOCK,
                {"lock_key": _lock_key(ctx.workspace_id, clean_conv)},
            )
            await cur.execute(_SELECT_THREAD, {"ws": ctx.workspace_id, "conv": clean_conv})
            row = await cur.fetchone()
            if row is None:
                if expected is not None and ConversationMode.ACTIVE not in expected:
                    inserted = await _ensure_thread_in_tx(
                        cur,
                        ctx.workspace_id,
                        clean_conv,
                        agent_id=clean_agent,
                    )
                    return _row_to_thread(inserted), False
                # ACTIVE can transition to all four modes, so target is always valid here.
                await cur.execute(
                    _INSERT_THREAD_WITH_MODE,
                    {
                        "ws": ctx.workspace_id,
                        "conv": clean_conv,
                        "agent_id": clean_agent,
                        "active_sub_agent_id": DEFAULT_SUB_AGENT_ID,
                        "audience": DEFAULT_AUDIENCE,
                        "mode": target.value,
                        "actor": clean_actor,
                    },
                )
                inserted = await cur.fetchone()
                if inserted is None:
                    raise RuntimeError(
                        f"Conversation thread {ctx.workspace_id}:{clean_conv} "
                        "insert returned no row"
                    )
                return _row_to_thread(inserted), True

            current = _row_to_thread(row)
            if expected is not None and current.mode not in expected:
                return current, False
            if not validate_mode_transition(current.mode, target):
                raise InvalidModeTransitionError(current.mode, target)

            await cur.execute(
                _UPDATE_THREAD_MODE,
                {
                    "ws": ctx.workspace_id,
                    "conv": clean_conv,
                    "mode": target.value,
                    "actor": clean_actor,
                    "agent_id": clean_agent,
                },
            )
            updated = await cur.fetchone()
            if updated is None:
                raise RuntimeError(
                    f"Conversation thread {ctx.workspace_id}:{clean_conv} update returned no row"
                )
            return _row_to_thread(updated), True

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

        async with self._pool.transaction() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                _ADVISORY_LOCK,
                {"lock_key": _lock_key(ctx.workspace_id, clean_conv)},
            )
            if clean_job is not None:
                # Reject conflicting job bindings before creating any thread row.
                await _check_job_conflict_in_tx(
                    cur, ctx.workspace_id, clean_conv, clean_job
                )
            await _ensure_thread_in_tx(
                cur,
                ctx.workspace_id,
                clean_conv,
                agent_id=clean_agent,
            )
            await cur.execute(
                _SELECT_MESSAGE_BY_ID,
                {
                    "ws": ctx.workspace_id,
                    "conv": clean_conv,
                    "message_id": resolved_message_id,
                },
            )
            existing = await cur.fetchone()
            if existing is not None:
                return _row_to_message(existing)

            await cur.execute(
                _BUMP_MESSAGE_COUNT,
                {
                    "ws": ctx.workspace_id,
                    "conv": clean_conv,
                    "job_id": clean_job,
                },
            )
            count_row = await cur.fetchone()
            if count_row is None:
                raise RuntimeError(
                    f"Conversation thread {ctx.workspace_id}:{clean_conv} missing during append"
                )
            seq = int(count_row["message_count"])

            await cur.execute(
                _INSERT_MESSAGE,
                {
                    "ws": ctx.workspace_id,
                    "conv": clean_conv,
                    "seq": seq,
                    "message_id": resolved_message_id,
                    "role": resolved_role.value,
                    "content": content,
                    "sender_id": sender_id,
                    "sender_name": sender_name,
                    "job_id": clean_job,
                    "channel": channel,
                    "locale": locale,
                },
            )
            inserted_msg = await cur.fetchone()
            if inserted_msg is None:
                raise RuntimeError(
                    f"Message {resolved_message_id!r} insert returned no row"
                )

            if clean_job is not None:
                await _upsert_and_verify_job_binding_in_tx(
                    cur, ctx.workspace_id, clean_conv, clean_job
                )
        return _row_to_message(inserted_msg)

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
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            if limit is None:
                await cur.execute(
                    _LIST_MESSAGES,
                    {"ws": ctx.workspace_id, "conv": clean_conv},
                )
            else:
                await cur.execute(
                    _LIST_RECENT_MESSAGES,
                    {"ws": ctx.workspace_id, "conv": clean_conv, "limit": limit},
                )
            rows = await cur.fetchall()
        return [_row_to_message(row) for row in rows]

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
        async with self._pool.transaction() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                _ADVISORY_LOCK,
                {"lock_key": _lock_key(ctx.workspace_id, clean_conv)},
            )
            # Reject conflicting job bindings before creating any thread row.
            await _check_job_conflict_in_tx(
                cur, ctx.workspace_id, clean_conv, clean_job
            )
            await _ensure_thread_in_tx(
                cur,
                ctx.workspace_id,
                clean_conv,
                agent_id=clean_agent,
            )
            await _upsert_and_verify_job_binding_in_tx(
                cur, ctx.workspace_id, clean_conv, clean_job
            )
            await cur.execute(
                _UPDATE_LAST_JOB,
                {
                    "ws": ctx.workspace_id,
                    "conv": clean_conv,
                    "job_id": clean_job,
                },
            )
            updated = await cur.fetchone()
            if updated is None:
                raise RuntimeError(
                    f"Conversation thread {ctx.workspace_id}:{clean_conv} missing during bind_job"
                )
        return _row_to_thread(updated)

    async def get_thread_by_job(
        self, ctx: WorkspaceContext, job_id: str
    ) -> Thread | None:
        if not isinstance(job_id, str):
            return None
        clean_job = job_id.strip()
        if not clean_job:
            return None
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                _SELECT_THREAD_BY_JOB,
                {"ws": ctx.workspace_id, "job_id": clean_job},
            )
            row = await cur.fetchone()
        return _row_to_thread(row) if row is not None else None
