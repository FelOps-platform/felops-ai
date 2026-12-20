"""Offline unit tests for 0005_conversations.sql and PostgresConversationRepository."""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import pytest

from felops.adapters.postgres import discover_migrations
from felops.adapters.postgres.conversations import PostgresConversationRepository
from felops.domain.agent import DEFAULT_AUDIENCE, DEFAULT_SUB_AGENT_ID
from felops.domain.conversation import (
    ConversationMode,
    InvalidModeTransitionError,
    InvalidSubAgentError,
    MessageRole,
)
from felops.domain.workspace import WorkspaceContext


class _FakeCursor:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn
        self.rowcount = 0
        self._one: dict[str, Any] | None = None
        self._many: list[dict[str, Any]] = []

    async def __aenter__(self) -> _FakeCursor:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, query: str, params: dict[str, Any] | None = None) -> None:
        self._conn.calls.append((query, params, self._conn.in_tx))
        self.rowcount, self._one, self._many = self._conn.dispatch(query, params or {})

    async def fetchone(self) -> dict[str, Any] | None:
        return self._one

    async def fetchall(self) -> list[dict[str, Any]]:
        return list(self._many)


class _FakeConn:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.in_tx = False
        self.calls: list[tuple[str, dict[str, Any] | None, bool]] = []
        self.commits = 0
        self.rollbacks = 0

    def cursor(self, row_factory: Any = None) -> _FakeCursor:
        return _FakeCursor(self)

    def dispatch(
        self, query: str, params: dict[str, Any]
    ) -> tuple[int, dict[str, Any] | None, list[dict[str, Any]]]:
        return self._handler(query, params)


class _FakePool:
    def __init__(self, handler) -> None:
        self.conn = _FakeConn(handler)

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[_FakeConn]:
        yield self.conn

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[_FakeConn]:
        self.conn.in_tx = True
        try:
            yield self.conn
        except BaseException:
            self.conn.rollbacks += 1
            raise
        else:
            self.conn.commits += 1
        finally:
            self.conn.in_tx = False


def _thread_row(**overrides: Any) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    row: dict[str, Any] = {
        "workspace_id": "ws-1",
        "conversation_id": "conv-1",
        "agent_id": None,
        "active_sub_agent_id": DEFAULT_SUB_AGENT_ID,
        "audience": DEFAULT_AUDIENCE,
        "mode": ConversationMode.ACTIVE.value,
        "mode_updated_by": None,
        "mode_updated_at": None,
        "last_job_id": None,
        "message_count": 0,
        "created_at": now,
        "updated_at": now,
    }
    row.update(overrides)
    return row


def _msg_row(**overrides: Any) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    row: dict[str, Any] = {
        "workspace_id": "ws-1",
        "conversation_id": "conv-1",
        "seq": 1,
        "message_id": "m-1",
        "role": MessageRole.USER.value,
        "content": "hello",
        "sender_id": None,
        "sender_name": None,
        "job_id": None,
        "channel": "",
        "locale": "en",
        "created_at": now,
    }
    row.update(overrides)
    return row


def test_discover_migrations_includes_0005_conversations_ddl() -> None:
    migrations = discover_migrations()
    names = [(m.version, m.name) for m in migrations]
    assert (4, "knowledge_sources") in names
    assert (5, "conversations") in names
    idx_4 = names.index((4, "knowledge_sources"))
    idx_5 = names.index((5, "conversations"))
    assert idx_5 == idx_4 + 1

    conv_migration = migrations[idx_5]
    assert re.fullmatch(r"[0-9a-f]{64}", conv_migration.checksum)
    sql = " ".join(conv_migration.sql.split())
    assert sql

    for table in ("conversations", "conversation_messages", "conversation_jobs"):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in sql
    assert "CREATE INDEX IF NOT EXISTS conversation_jobs_thread_idx" in sql
    assert "ON conversation_jobs (workspace_id, conversation_id, created_at)" in sql

    assert sql.count("position(':' in workspace_id) = 0") == 3
    assert "PRIMARY KEY (workspace_id, conversation_id)" in sql
    assert "PRIMARY KEY (workspace_id, conversation_id, seq)" in sql
    assert "UNIQUE (workspace_id, conversation_id, message_id)" in sql
    assert "PRIMARY KEY (workspace_id, job_id)" in sql
    assert sql.count("REFERENCES conversations (workspace_id, conversation_id)") == 2
    assert sql.count("ON DELETE CASCADE") == 2
    assert "CHECK (mode IN ('active', 'assistance_requested', 'human_control', 'closed'))" in sql
    assert "CHECK (audience IN ('external', 'internal'))" in sql
    assert "CHECK (role IN ('user', 'assistant', 'system'))" in sql
    assert "CHECK (seq >= 1)" in sql
    assert "CHECK (message_count >= 0)" in sql


def test_postgres_package_lazy_export_and_protocol_conformance() -> None:
    script = """
import sys
import felops.adapters.postgres as pg
from felops.ports.conversations import ConversationRepository

assert "psycopg" not in sys.modules
assert "felops.adapters.postgres.conversations" not in sys.modules
assert "PostgresConversationRepository" in pg.__all__
assert "PostgresConversationRepository" in dir(pg)

cls = pg.PostgresConversationRepository
assert "felops.adapters.postgres.conversations" in sys.modules
assert isinstance(cls(object()), ConversationRepository)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


@pytest.mark.asyncio
async def test_advisory_lock_uses_distinct_conv_prefix_across_mutations() -> None:
    upsert_seen = False

    def handler(query: str, params: dict[str, Any]):
        nonlocal upsert_seen
        if "pg_advisory_xact_lock" in query:
            return 1, None, []
        if "INSERT INTO conversations" in query:
            return 1, _thread_row(), []
        if "SELECT conversation_id" in query:
            if upsert_seen:
                return 1, {"conversation_id": "conv-1"}, []
            return 0, None, []
        if "SELECT workspace_id, conversation_id, agent_id" in query:
            return 1, _thread_row(), []
        if "UPDATE conversations" in query and "mode = %(mode)s" in query:
            return 1, _thread_row(mode="human_control", mode_updated_by="op"), []
        if "SELECT workspace_id, conversation_id, seq" in query:
            return 0, None, []
        if "message_count = message_count + 1" in query:
            return 1, {"message_count": 1}, []
        if "INSERT INTO conversation_messages" in query:
            return 1, _msg_row(), []
        if "INSERT INTO conversation_jobs" in query:
            upsert_seen = True
            return 1, None, []
        if "SET last_job_id = %(job_id)s" in query:
            return 1, _thread_row(last_job_id="job-1"), []
        raise AssertionError(f"Unexpected SQL: {query}")

    pool = _FakePool(handler)
    repo = PostgresConversationRepository(pool)  # type: ignore[arg-type]
    ctx = WorkspaceContext(workspace_id="ws-1")

    await repo.ensure_thread(ctx, "conv-1")
    await repo.set_mode(ctx, "conv-1", ConversationMode.HUMAN_CONTROL, actor="op")
    await repo.append_message(ctx, "conv-1", role=MessageRole.USER, content="hi")
    await repo.bind_job(ctx, "conv-1", "job-1")

    lock_calls = [
        (q, p, in_tx) for q, p, in_tx in pool.conn.calls if "pg_advisory_xact_lock" in q
    ]
    assert len(lock_calls) == 4
    assert all("hashtextextended(%(lock_key)s, 42)" in q for q, _, _ in lock_calls)
    assert all(p == {"lock_key": "conv:ws-1:conv-1"} for _, p, _ in lock_calls)
    assert all(in_tx is True for _, _, in_tx in lock_calls)
    assert pool.conn.commits == 4
    assert pool.conn.rollbacks == 0


@pytest.mark.asyncio
async def test_input_validation_fails_before_touching_database() -> None:
    pool = _FakePool(lambda q, _p: (_ for _ in ()).throw(AssertionError(f"DB hit: {q}")))
    repo = PostgresConversationRepository(pool)  # type: ignore[arg-type]
    ctx = WorkspaceContext(workspace_id="ws-1")

    for bad_str in ("", "   ", 123):
        with pytest.raises(ValueError):
            await repo.get_thread(ctx, bad_str)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await repo.ensure_thread(ctx, bad_str)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await repo.list_messages(ctx, bad_str)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await repo.set_mode(ctx, bad_str, ConversationMode.ACTIVE, actor="op")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await repo.set_mode(ctx, "conv-1", ConversationMode.ACTIVE, actor=bad_str)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await repo.bind_job(ctx, bad_str, "job-1")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await repo.bind_job(ctx, "conv-1", bad_str)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await repo.append_message(ctx, bad_str, role=MessageRole.USER, content="hi")  # type: ignore[arg-type]

    for bad_opt in ("", "   ", 42):
        with pytest.raises(ValueError):
            await repo.ensure_thread(ctx, "conv-1", agent_id=bad_opt)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await repo.set_mode(
                ctx, "conv-1", ConversationMode.ACTIVE, actor="op", agent_id=bad_opt  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            await repo.bind_job(ctx, "conv-1", "job-1", agent_id=bad_opt)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await repo.append_message(
                ctx, "conv-1", role=MessageRole.USER, content="hi", agent_id=bad_opt  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            await repo.append_message(
                ctx, "conv-1", role=MessageRole.USER, content="hi", job_id=bad_opt  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            await repo.append_message(
                ctx, "conv-1", role=MessageRole.USER, content="hi", message_id=bad_opt  # type: ignore[arg-type]
            )

    with pytest.raises(InvalidSubAgentError):
        await repo.ensure_thread(ctx, "conv-1", active_sub_agent_id="sales")
    with pytest.raises(InvalidSubAgentError):
        await repo.ensure_thread(ctx, "conv-1", active_sub_agent_id=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await repo.set_mode(ctx, "conv-1", "invalid", actor="op")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await repo.set_mode(
            ctx,
            "conv-1",
            ConversationMode.ACTIVE,
            actor="op",
            expected_modes=frozenset({"bad"}),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        await repo.append_message(ctx, "conv-1", role="tool", content="hi")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await repo.append_message(ctx, "conv-1", role=MessageRole.USER, content=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await repo.append_message(ctx, "conv-1", role=MessageRole.USER, content="hi", channel=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await repo.append_message(ctx, "conv-1", role=MessageRole.USER, content="hi", locale=None)  # type: ignore[arg-type]

    assert pool.conn.calls == []


@pytest.mark.asyncio
async def test_get_thread_by_job_short_circuits_and_joins_workspace_scoped() -> None:
    def handler(query: str, params: dict[str, Any]):
        assert "FROM conversation_jobs j" in query
        assert "JOIN conversations c" in query
        assert "c.workspace_id = j.workspace_id" in query
        assert "c.conversation_id = j.conversation_id" in query
        assert "j.workspace_id = %(ws)s" in query
        assert params == {"ws": "ws-1", "job_id": "job-42"}
        return 1, _thread_row(conversation_id="conv-42", last_job_id="job-42"), []

    pool = _FakePool(handler)
    repo = PostgresConversationRepository(pool)  # type: ignore[arg-type]
    ctx = WorkspaceContext(workspace_id="ws-1")

    assert await repo.get_thread_by_job(ctx, "") is None
    assert await repo.get_thread_by_job(ctx, "   ") is None
    assert await repo.get_thread_by_job(ctx, None) is None  # type: ignore[arg-type]
    assert await repo.get_thread_by_job(ctx, 999) is None  # type: ignore[arg-type]
    assert pool.conn.calls == []

    found = await repo.get_thread_by_job(ctx, "  job-42  ")
    assert found is not None
    assert found.conversation_id == "conv-42"
    assert found.last_job_id == "job-42"
    assert len(pool.conn.calls) == 1


@pytest.mark.asyncio
async def test_list_messages_limit_behavior_and_ordering() -> None:
    def handler(query: str, params: dict[str, Any]):
        if "LIMIT %(limit)s" in query:
            assert "ORDER BY seq DESC" in query
            assert "ORDER BY seq ASC" in query
            assert query.index("ORDER BY seq DESC") < query.index("ORDER BY seq ASC")
            assert params == {"ws": "ws-1", "conv": "conv-1", "limit": 2}
            return 2, None, [_msg_row(seq=2, message_id="m-2"), _msg_row(seq=3, message_id="m-3")]
        assert "ORDER BY seq ASC" in query
        assert "LIMIT" not in query
        assert params == {"ws": "ws-1", "conv": "conv-1"}
        return (
            3,
            None,
            [
                _msg_row(seq=1, message_id="m-1"),
                _msg_row(seq=2, message_id="m-2"),
                _msg_row(seq=3, message_id="m-3"),
            ],
        )

    pool = _FakePool(handler)
    repo = PostgresConversationRepository(pool)  # type: ignore[arg-type]
    ctx = WorkspaceContext(workspace_id="ws-1")

    assert await repo.list_messages(ctx, "conv-1", limit=0) == []
    assert await repo.list_messages(ctx, "conv-1", limit=-5) == []
    assert pool.conn.calls == []

    all_msgs = await repo.list_messages(ctx, "conv-1")
    assert [m.seq for m in all_msgs] == [1, 2, 3]

    recent = await repo.list_messages(ctx, "conv-1", limit=2)
    assert [m.seq for m in recent] == [2, 3]


@pytest.mark.asyncio
async def test_ensure_thread_fills_agent_id_only_when_null_and_preserves_mode() -> None:
    state: dict[str, Any] | None = None

    def handler(query: str, params: dict[str, Any]):
        nonlocal state
        if "pg_advisory_xact_lock" in query:
            return 1, None, []
        if "INSERT INTO conversations" in query:
            if state is None:
                state = _thread_row(
                    workspace_id=params["ws"],
                    conversation_id=params["conv"],
                    agent_id=params["agent_id"],
                )
                return 1, dict(state), []
            return 0, None, []
        if "AND agent_id IS NULL" in query:
            assert state is not None
            if state["agent_id"] is None:
                state["agent_id"] = params["agent_id"]
                return 1, dict(state), []
            return 0, None, []
        if "SELECT workspace_id, conversation_id, agent_id" in query:
            assert state is not None
            return 1, dict(state), []
        raise AssertionError(f"Unexpected SQL: {query}")

    pool = _FakePool(handler)
    repo = PostgresConversationRepository(pool)  # type: ignore[arg-type]
    ctx = WorkspaceContext(workspace_id="ws-1")

    created = await repo.ensure_thread(ctx, "conv-1")
    assert created.agent_id is None
    assert created.mode is ConversationMode.ACTIVE

    filled = await repo.ensure_thread(ctx, "conv-1", agent_id="agent-1")
    assert filled.agent_id == "agent-1"

    assert state is not None
    state["mode"] = ConversationMode.HUMAN_CONTROL.value
    state["mode_updated_by"] = "op"
    kept = await repo.ensure_thread(ctx, "conv-1", agent_id="agent-2")
    assert kept.agent_id == "agent-1"
    assert kept.mode is ConversationMode.HUMAN_CONTROL
    assert kept.mode_updated_by == "op"


@pytest.mark.asyncio
async def test_bind_job_and_append_message_reject_conflicts_before_thread_insert() -> None:
    def conflict_handler(query: str, params: dict[str, Any]):
        if "pg_advisory_xact_lock" in query:
            return 1, None, []
        if "SELECT conversation_id" in query and "FROM conversation_jobs" in query:
            return 1, {"conversation_id": "conv-other"}, []
        raise AssertionError(f"Must not write thread/message on pre-check conflict: {query}")

    pool = _FakePool(conflict_handler)
    repo = PostgresConversationRepository(pool)  # type: ignore[arg-type]
    ctx = WorkspaceContext(workspace_id="ws-1")

    with pytest.raises(ValueError, match="conv-other"):
        await repo.bind_job(ctx, "conv-new", "job-1")
    with pytest.raises(ValueError, match="conv-other"):
        await repo.append_message(
            ctx,
            "conv-new",
            role=MessageRole.USER,
            content="hi",
            job_id="job-1",
        )
    assert pool.conn.rollbacks == 2
    assert not any("INSERT INTO conversations" in q for q, _, _ in pool.conn.calls)


@pytest.mark.asyncio
async def test_bind_job_and_append_message_rollback_on_concurrent_binding_conflict() -> None:
    # Simulates a race where the pre-check sees no row, then another conversation wins
    # INSERT INTO conversation_jobs so ON CONFLICT DO NOTHING leaves the other row in place.
    def make_race_handler():
        upsert_seen = False

        def handler(query: str, params: dict[str, Any]):
            nonlocal upsert_seen
            if "pg_advisory_xact_lock" in query:
                return 1, None, []
            if "SELECT conversation_id" in query and "FROM conversation_jobs" in query:
                if not upsert_seen:
                    return 0, None, []
                return 1, {"conversation_id": "conv-winner"}, []
            if "INSERT INTO conversations" in query:
                return 1, _thread_row(conversation_id=params["conv"]), []
            if "SELECT workspace_id, conversation_id, seq" in query:
                return 0, None, []
            if "message_count = message_count + 1" in query:
                return 1, {"message_count": 1}, []
            if "INSERT INTO conversation_messages" in query:
                return 1, _msg_row(conversation_id=params["conv"], job_id=params["job_id"]), []
            if "INSERT INTO conversation_jobs" in query:
                assert "ON CONFLICT (workspace_id, job_id) DO NOTHING" in query
                upsert_seen = True
                return 0, None, []
            raise AssertionError(f"Unexpected SQL: {query}")

        return handler

    ctx = WorkspaceContext(workspace_id="ws-1")

    bind_pool = _FakePool(make_race_handler())
    bind_repo = PostgresConversationRepository(bind_pool)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="conv-winner"):
        await bind_repo.bind_job(ctx, "conv-loser", "job-race")
    assert bind_pool.conn.rollbacks == 1
    assert bind_pool.conn.commits == 0

    append_pool = _FakePool(make_race_handler())
    append_repo = PostgresConversationRepository(append_pool)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="conv-winner"):
        await append_repo.append_message(
            ctx,
            "conv-loser",
            role=MessageRole.USER,
            content="hi",
            job_id="job-race",
        )
    assert append_pool.conn.rollbacks == 1
    assert append_pool.conn.commits == 0


@pytest.mark.asyncio
async def test_set_mode_missing_and_existing_branch_matrix() -> None:
    ctx = WorkspaceContext(workspace_id="ws-1")

    # Missing + expected_modes=None -> insert directly in target mode.
    def missing_open_handler(query: str, params: dict[str, Any]):
        if "pg_advisory_xact_lock" in query:
            return 1, None, []
        if "SELECT workspace_id, conversation_id, agent_id" in query:
            return 0, None, []
        if "INSERT INTO conversations" in query:
            assert params["mode"] == ConversationMode.HUMAN_CONTROL.value
            assert params["actor"] == "op"
            return (
                1,
                _thread_row(
                    mode=params["mode"],
                    mode_updated_by=params["actor"],
                    mode_updated_at=datetime.now(timezone.utc),
                ),
                [],
            )
        raise AssertionError(f"Unexpected SQL: {query}")

    pool1 = _FakePool(missing_open_handler)
    t1, c1 = await PostgresConversationRepository(pool1).set_mode(  # type: ignore[arg-type]
        ctx, "conv-1", ConversationMode.HUMAN_CONTROL, actor="op"
    )
    assert c1 is True and t1.mode is ConversationMode.HUMAN_CONTROL

    # Missing + expected_modes={ACTIVE} -> insert directly in target mode.
    def missing_active_expected_handler(query: str, params: dict[str, Any]):
        if "pg_advisory_xact_lock" in query:
            return 1, None, []
        if "SELECT workspace_id, conversation_id, agent_id" in query:
            return 0, None, []
        if "INSERT INTO conversations" in query:
            assert params["mode"] == ConversationMode.ASSISTANCE_REQUESTED.value
            return (
                1,
                _thread_row(
                    mode=params["mode"],
                    mode_updated_by=params["actor"],
                    mode_updated_at=datetime.now(timezone.utc),
                ),
                [],
            )
        raise AssertionError(f"Unexpected SQL: {query}")

    pool2 = _FakePool(missing_active_expected_handler)
    t2, c2 = await PostgresConversationRepository(pool2).set_mode(  # type: ignore[arg-type]
        ctx,
        "conv-1",
        ConversationMode.ASSISTANCE_REQUESTED,
        actor="ai",
        expected_modes=frozenset({ConversationMode.ACTIVE}),
    )
    assert c2 is True and t2.mode is ConversationMode.ASSISTANCE_REQUESTED

    # Missing + expected_modes={HUMAN_CONTROL} -> insert default ACTIVE, changed=False.
    def missing_blocked_handler(query: str, params: dict[str, Any]):
        if "pg_advisory_xact_lock" in query:
            return 1, None, []
        if "SELECT workspace_id, conversation_id, agent_id" in query:
            return 0, None, []
        if "INSERT INTO conversations" in query:
            assert "ON CONFLICT (workspace_id, conversation_id) DO NOTHING" in query
            assert "'active'" in query
            return 1, _thread_row(mode="active", mode_updated_by=None, mode_updated_at=None), []
        raise AssertionError(f"Unexpected SQL: {query}")

    pool3 = _FakePool(missing_blocked_handler)
    t3, c3 = await PostgresConversationRepository(pool3).set_mode(  # type: ignore[arg-type]
        ctx,
        "conv-1",
        ConversationMode.ASSISTANCE_REQUESTED,
        actor="ai",
        expected_modes=frozenset({ConversationMode.HUMAN_CONTROL}),
    )
    assert c3 is False and t3.mode is ConversationMode.ACTIVE and t3.mode_updated_by is None

    # Existing thread guard miss -> returns unchanged without UPDATE.
    def existing_guard_miss_handler(query: str, params: dict[str, Any]):
        if "pg_advisory_xact_lock" in query:
            return 1, None, []
        if "SELECT workspace_id, conversation_id, agent_id" in query:
            return 1, _thread_row(mode="human_control", mode_updated_by="op"), []
        raise AssertionError(f"Must not UPDATE on guard miss: {query}")

    pool4 = _FakePool(existing_guard_miss_handler)
    t4, c4 = await PostgresConversationRepository(pool4).set_mode(  # type: ignore[arg-type]
        ctx,
        "conv-1",
        ConversationMode.ASSISTANCE_REQUESTED,
        actor="ai",
        expected_modes=frozenset({ConversationMode.ACTIVE}),
    )
    assert c4 is False and t4.mode is ConversationMode.HUMAN_CONTROL

    # Disallowed transition from HUMAN_CONTROL and CLOSED -> raises without UPDATE.
    for locked_mode in (ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED):
        def disallow_handler(query: str, params: dict[str, Any], m=locked_mode):
            if "pg_advisory_xact_lock" in query:
                return 1, None, []
            if "SELECT workspace_id, conversation_id, agent_id" in query:
                return 1, _thread_row(mode=m.value, mode_updated_by="op"), []
            raise AssertionError(f"Must not UPDATE on invalid transition: {query}")

        pool_bad = _FakePool(disallow_handler)
        with pytest.raises(InvalidModeTransitionError) as exc_info:
            await PostgresConversationRepository(pool_bad).set_mode(  # type: ignore[arg-type]
                ctx,
                "conv-1",
                ConversationMode.ASSISTANCE_REQUESTED,
                actor="ai",
            )
        assert exc_info.value.current is locked_mode
        assert exc_info.value.target is ConversationMode.ASSISTANCE_REQUESTED
        assert pool_bad.conn.rollbacks == 1

    # Allowed transition updates mode and fills agent_id with COALESCE.
    def allowed_handler(query: str, params: dict[str, Any]):
        if "pg_advisory_xact_lock" in query:
            return 1, None, []
        if "SELECT workspace_id, conversation_id, agent_id" in query:
            return 1, _thread_row(mode="active", agent_id=None), []
        if "UPDATE conversations" in query:
            assert "agent_id = COALESCE(agent_id, %(agent_id)s)" in query
            assert params["agent_id"] == "agent-9"
            assert params["mode"] == "human_control"
            assert params["actor"] == "op"
            return (
                1,
                _thread_row(
                    mode="human_control",
                    agent_id="agent-9",
                    mode_updated_by="op",
                    mode_updated_at=datetime.now(timezone.utc),
                ),
                [],
            )
        raise AssertionError(f"Unexpected SQL: {query}")

    pool5 = _FakePool(allowed_handler)
    t5, c5 = await PostgresConversationRepository(pool5).set_mode(  # type: ignore[arg-type]
        ctx,
        "conv-1",
        ConversationMode.HUMAN_CONTROL,
        actor="op",
        agent_id="agent-9",
    )
    assert c5 is True and t5.mode is ConversationMode.HUMAN_CONTROL and t5.agent_id == "agent-9"


@pytest.mark.asyncio
async def test_append_message_idempotency_and_content_preservation() -> None:
    ctx = WorkspaceContext(workspace_id="ws-1")

    def duplicate_handler(query: str, params: dict[str, Any]):
        if "pg_advisory_xact_lock" in query:
            return 1, None, []
        if "INSERT INTO conversations" in query:
            return 0, None, []
        if "SELECT workspace_id, conversation_id, agent_id" in query:
            return 1, _thread_row(message_count=2), []
        if "SELECT workspace_id, conversation_id, seq" in query:
            assert params["message_id"] == "m-dup"
            return 1, _msg_row(seq=2, message_id="m-dup", content="  original  "), []
        raise AssertionError(f"Must not bump count or insert on duplicate message_id: {query}")

    dup_pool = _FakePool(duplicate_handler)
    dup_msg = await PostgresConversationRepository(dup_pool).append_message(  # type: ignore[arg-type]
        ctx,
        "conv-1",
        role=MessageRole.USER,
        content="changed",
        message_id="m-dup",
    )
    assert dup_msg.message_id == "m-dup"
    assert dup_msg.seq == 2
    assert dup_msg.content == "  original  "

    def new_msg_handler(query: str, params: dict[str, Any]):
        if "pg_advisory_xact_lock" in query:
            return 1, None, []
        if "SELECT conversation_id" in query and "FROM conversation_jobs" in query:
            if any("INSERT INTO conversation_jobs" in q for q, _, _ in new_pool.conn.calls):
                return 1, {"conversation_id": "conv-1"}, []
            return 0, None, []
        if "INSERT INTO conversations" in query:
            return 1, _thread_row(message_count=0), []
        if "SELECT workspace_id, conversation_id, seq" in query:
            return 0, None, []
        if "message_count = message_count + 1" in query:
            assert params["job_id"] == "job-7"
            return 1, {"message_count": 1}, []
        if "INSERT INTO conversation_messages" in query:
            assert params["content"] == "  keep   spaces\n"
            assert params["seq"] == 1
            assert params["job_id"] == "job-7"
            return 1, _msg_row(**params, created_at=datetime.now(timezone.utc)), []
        if "INSERT INTO conversation_jobs" in query:
            assert params == {"ws": "ws-1", "job_id": "job-7", "conv": "conv-1"}
            return 1, None, []
        raise AssertionError(f"Unexpected SQL: {query}")

    new_pool = _FakePool(new_msg_handler)
    saved = await PostgresConversationRepository(new_pool).append_message(  # type: ignore[arg-type]
        ctx,
        "conv-1",
        role=MessageRole.USER,
        content="  keep   spaces\n",
        message_id="m-new",
        sender_id="cus_1",
        sender_name="Sara",
        job_id="job-7",
        channel="web",
        locale="ar",
    )
    assert saved.seq == 1
    assert saved.content == "  keep   spaces\n"
    assert saved.job_id == "job-7"
    assert saved.sender_id == "cus_1"
    assert saved.sender_name == "Sara"
    assert saved.channel == "web"
    assert saved.locale == "ar"
