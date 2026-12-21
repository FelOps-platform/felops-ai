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
)
from felops.domain.workspace import WorkspaceContext


class _FakeConn:
    def __init__(self, handler) -> None:
        self._handler, self.in_tx, self.calls, self.commits, self.rollbacks = (
            handler,
            False,
            [],
            0,
            0,
        )
        self.rowcount, self._one = 0, None

    def cursor(self, row_factory: Any = None) -> _FakeConn:
        return self

    async def __aenter__(self) -> _FakeConn:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, query: str, params: dict[str, Any] | None = None) -> None:
        self.calls.append((query, params, self.in_tx))
        self.rowcount, self._one, _ = self._handler(query, params or {})

    async def fetchone(self) -> dict[str, Any] | None:
        return self._one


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


def _row(**overrides: Any) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    return {
        "workspace_id": "ws-1",
        "conversation_id": "conv-1",
        "agent_id": None,
        "active_sub_agent_id": DEFAULT_SUB_AGENT_ID,
        "audience": DEFAULT_AUDIENCE,
        "mode": ConversationMode.ACTIVE.value,
        "mode_updated_by": None,
        "mode_updated_at": None,
        "last_job_id": None,
        "created_at": now,
        "updated_at": now,
        **overrides,
    }


def test_discover_migrations_0005_ddl_and_lazy_export() -> None:
    migrations = discover_migrations()
    names = [(m.version, m.name) for m in migrations]
    idx_5 = names.index((5, "conversations"))
    assert idx_5 == names.index((4, "knowledge_sources")) + 1
    m5 = migrations[idx_5]
    assert re.fullmatch(r"[0-9a-f]{64}", m5.checksum)
    sql = " ".join(m5.sql.split())
    assert "conversation_messages" not in sql and "message_count" not in sql
    for needle in (
        "CREATE TABLE IF NOT EXISTS conversations",
        "CREATE TABLE IF NOT EXISTS conversation_jobs",
        "CREATE INDEX IF NOT EXISTS conversation_jobs_thread_idx",
        "ON conversation_jobs (workspace_id, conversation_id, created_at)",
        "PRIMARY KEY (workspace_id, conversation_id)",
        "PRIMARY KEY (workspace_id, job_id)",
        "CHECK (mode IN ('active', 'assistance_requested', 'human_control', 'closed'))",
        "CHECK (audience IN ('external', 'internal'))",
    ):
        assert needle in sql
    assert sql.count("position(':' in workspace_id) = 0") == 2
    assert sql.count("REFERENCES conversations (workspace_id, conversation_id)") == 1
    assert sql.count("ON DELETE CASCADE") == 1

    script = (
        "import sys, felops.adapters.postgres as pg; "
        "from felops.ports.conversations import ConversationRepository; "
        "m = 'felops.adapters.postgres.conversations'; "
        "assert 'psycopg' not in sys.modules and m not in sys.modules; "
        "name = 'PostgresConversationRepository'; "
        "assert name in pg.__all__ and name in dir(pg); "
        "cls = getattr(pg, name); "
        "assert m in sys.modules and isinstance(cls(object()), ConversationRepository)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


@pytest.mark.asyncio
async def test_advisory_locks_and_input_validation() -> None:
    upsert_seen = False

    def handler(q: str, _p: dict[str, Any]):
        nonlocal upsert_seen
        if "pg_advisory_xact_lock" in q:
            return 1, None, []
        if (
            "INSERT INTO conversations" in q
            or "SELECT workspace_id, conversation_id, agent_id" in q
        ):
            return 1, _row(), []
        if "SELECT conversation_id" in q:
            return (1, {"conversation_id": "conv-1"}, []) if upsert_seen else (0, None, [])
        if "INSERT INTO conversation_jobs" in q:
            upsert_seen = True
            return 1, None, []
        if "UPDATE conversations" in q:
            return 1, _row(mode="human_control", mode_updated_by="op", last_job_id="job-1"), []
        raise AssertionError(f"Unexpected SQL: {q}")

    ctx = WorkspaceContext(workspace_id="ws-1")
    pool = _FakePool(handler)
    repo = PostgresConversationRepository(pool)  # type: ignore[arg-type]
    await repo.ensure_thread(ctx, "conv-1")
    await repo.set_mode(ctx, "conv-1", ConversationMode.HUMAN_CONTROL, actor="op")
    await repo.bind_job(ctx, "conv-1", "job-1")
    locks = [(q, p, tx) for q, p, tx in pool.conn.calls if "pg_advisory_xact_lock" in q]
    assert len(locks) == 3 and pool.conn.commits == 3 and pool.conn.rollbacks == 0
    assert all(
        "hashtextextended(%(lock_key)s, 42)" in q and p == {"lock_key": "conv:ws-1:conv-1"} and tx
        for q, p, tx in locks
    )

    no_db = _FakePool(lambda q, _p: (_ for _ in ()).throw(AssertionError(f"DB hit: {q}")))
    vrepo = PostgresConversationRepository(no_db)  # type: ignore[arg-type]
    for bad in ("", "   ", 123):
        for call in (
            vrepo.get_thread(ctx, bad),  # type: ignore[arg-type]
            vrepo.ensure_thread(ctx, bad),  # type: ignore[arg-type]
            vrepo.set_mode(ctx, bad, ConversationMode.ACTIVE, actor="op"),  # type: ignore[arg-type]
            vrepo.set_mode(ctx, "c", ConversationMode.ACTIVE, actor=bad),  # type: ignore[arg-type]
            vrepo.bind_job(ctx, bad, "j"),  # type: ignore[arg-type]
            vrepo.bind_job(ctx, "c", bad),  # type: ignore[arg-type]
            vrepo.ensure_thread(ctx, "c", agent_id=bad),  # type: ignore[arg-type]
            vrepo.set_mode(ctx, "c", ConversationMode.ACTIVE, actor="op", agent_id=bad),  # type: ignore[arg-type]
            vrepo.bind_job(ctx, "c", "j", agent_id=bad),  # type: ignore[arg-type]
        ):
            with pytest.raises(ValueError):
                await call
    for bad_sub in ("sales", 123):
        with pytest.raises(InvalidSubAgentError):
            await vrepo.ensure_thread(ctx, "c", active_sub_agent_id=bad_sub)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await vrepo.set_mode(ctx, "c", "invalid", actor="op")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await vrepo.set_mode(
            ctx, "c", ConversationMode.ACTIVE, actor="op", expected_modes=frozenset({"bad"})
        )  # type: ignore[arg-type]
    assert no_db.conn.calls == []


@pytest.mark.asyncio
async def test_ensure_thread_get_by_job_and_bind_conflicts() -> None:
    ctx, state = WorkspaceContext(workspace_id="ws-1"), None

    def job_handler(q: str, p: dict[str, Any]):
        assert "FROM conversation_jobs j" in q and "JOIN conversations c" in q
        assert "c.workspace_id = j.workspace_id" in q and "j.workspace_id = %(ws)s" in q
        assert p == {"ws": "ws-1", "job_id": "job-42"}
        return 1, _row(conversation_id="conv-42", last_job_id="job-42"), []

    jpool = _FakePool(job_handler)
    jrepo = PostgresConversationRepository(jpool)  # type: ignore[arg-type]
    for blank in ("", "   ", None, 999):
        assert await jrepo.get_thread_by_job(ctx, blank) is None  # type: ignore[arg-type]
    assert jpool.conn.calls == []
    found = await jrepo.get_thread_by_job(ctx, "  job-42  ")
    assert found is not None and (found.conversation_id, found.last_job_id) == ("conv-42", "job-42")

    def ensure_handler(q: str, p: dict[str, Any]):
        nonlocal state
        if "pg_advisory_xact_lock" in q:
            return 1, None, []
        if "INSERT INTO conversations" in q:
            if state is None:
                state = _row(
                    workspace_id=p["ws"], conversation_id=p["conv"], agent_id=p["agent_id"]
                )
                return 1, dict(state), []
            return 0, None, []
        if "AND agent_id IS NULL" in q:
            assert state is not None
            if state["agent_id"] is None:
                state["agent_id"] = p["agent_id"]
                return 1, dict(state), []
            return 0, None, []
        return 1, dict(state), []  # type: ignore[arg-type]

    erepo = PostgresConversationRepository(_FakePool(ensure_handler))  # type: ignore[arg-type]
    assert (await erepo.ensure_thread(ctx, "conv-1")).agent_id is None
    assert (await erepo.ensure_thread(ctx, "conv-1", agent_id="agent-1")).agent_id == "agent-1"
    state.update(mode="human_control", mode_updated_by="op")  # type: ignore[union-attr]
    kept = await erepo.ensure_thread(ctx, "conv-1", agent_id="agent-2")
    assert (kept.agent_id, kept.mode, kept.mode_updated_by) == (
        "agent-1",
        ConversationMode.HUMAN_CONTROL,
        "op",
    )

    pre_pool = _FakePool(
        lambda q, _p: (
            (1, None, [])
            if "pg_advisory_xact_lock" in q
            else (1, {"conversation_id": "conv-other"}, [])
            if "SELECT conversation_id" in q
            else (_ for _ in ()).throw(AssertionError(f"Must not write: {q}"))
        )
    )
    with pytest.raises(ValueError, match="conv-other"):
        await PostgresConversationRepository(pre_pool).bind_job(ctx, "conv-new", "job-1")  # type: ignore[arg-type]
    assert pre_pool.conn.rollbacks == 1

    upsert_seen = False

    def race_handler(q: str, p: dict[str, Any]):
        nonlocal upsert_seen
        if "pg_advisory_xact_lock" in q:
            return 1, None, []
        if "SELECT conversation_id" in q:
            return (1, {"conversation_id": "conv-winner"}, []) if upsert_seen else (0, None, [])
        if "INSERT INTO conversations" in q:
            return 1, _row(conversation_id=p["conv"]), []
        if "INSERT INTO conversation_jobs" in q:
            assert "ON CONFLICT (workspace_id, job_id) DO NOTHING" in q
            upsert_seen = True
            return 0, None, []
        raise AssertionError(f"Unexpected SQL: {q}")

    race_pool = _FakePool(race_handler)
    with pytest.raises(ValueError, match="conv-winner"):
        await PostgresConversationRepository(race_pool).bind_job(ctx, "conv-loser", "job-race")  # type: ignore[arg-type]
    assert race_pool.conn.rollbacks == 1 and race_pool.conn.commits == 0


@pytest.mark.asyncio
async def test_set_mode_branch_matrix() -> None:
    ctx, now = WorkspaceContext(workspace_id="ws-1"), datetime.now(timezone.utc)

    def _run(handler):
        pool = _FakePool(handler)
        return pool, PostgresConversationRepository(pool)

    # Missing + open / expected={ACTIVE} / blocked / existing guard miss
    for target, expected, actor, want_mode, want_ok, want_actor in (
        (ConversationMode.HUMAN_CONTROL, None, "op", ConversationMode.HUMAN_CONTROL, True, "op"),
        (
            ConversationMode.ASSISTANCE_REQUESTED,
            frozenset({ConversationMode.ACTIVE}),
            "ai",
            ConversationMode.ASSISTANCE_REQUESTED,
            True,
            "ai",
        ),
        (
            ConversationMode.ASSISTANCE_REQUESTED,
            frozenset({ConversationMode.HUMAN_CONTROL}),
            "ai",
            ConversationMode.ACTIVE,
            False,
            None,
        ),
    ):

        def h(q: str, p: dict[str, Any], wm=want_mode, wa=want_actor):
            if "pg_advisory_xact_lock" in q:
                return 1, None, []
            if "SELECT workspace_id, conversation_id, agent_id" in q:
                return 0, None, []
            if "INSERT INTO conversations" in q:
                return (
                    1,
                    _row(mode=wm.value, mode_updated_by=wa, mode_updated_at=now if wa else None),
                    [],
                )
            raise AssertionError(f"Unexpected SQL: {q}")

        _, repo = _run(h)
        t, ok = await repo.set_mode(ctx, "conv-1", target, actor=actor, expected_modes=expected)  # type: ignore[arg-type]
        assert (ok, t.mode, t.mode_updated_by) == (want_ok, want_mode, want_actor)

    _, miss_repo = _run(
        lambda q, _p: (
            (1, None, [])
            if "pg_advisory_xact_lock" in q
            else (1, _row(mode="human_control", mode_updated_by="op"), [])
            if "SELECT" in q
            else (_ for _ in ()).throw(AssertionError(q))
        )
    )
    t_miss, ok_miss = await miss_repo.set_mode(
        ctx,
        "conv-1",
        ConversationMode.ASSISTANCE_REQUESTED,
        actor="ai",
        expected_modes=frozenset({ConversationMode.ACTIVE}),
    )  # type: ignore[arg-type]
    assert ok_miss is False and t_miss.mode is ConversationMode.HUMAN_CONTROL

    for locked, bad_target in (
        (ConversationMode.HUMAN_CONTROL, ConversationMode.ACTIVE),
        (ConversationMode.HUMAN_CONTROL, ConversationMode.ASSISTANCE_REQUESTED),
        (ConversationMode.CLOSED, ConversationMode.ACTIVE),
        (ConversationMode.CLOSED, ConversationMode.HUMAN_CONTROL),
        (ConversationMode.CLOSED, ConversationMode.ASSISTANCE_REQUESTED),
    ):
        p_bad, r_bad = _run(
            lambda q, _p, m=locked: (
                (1, None, [])
                if "pg_advisory_xact_lock" in q
                else (1, _row(mode=m.value, mode_updated_by="op"), [])
                if "SELECT" in q
                else (_ for _ in ()).throw(AssertionError(q))
            )
        )
        with pytest.raises(InvalidModeTransitionError) as exc:
            await r_bad.set_mode(ctx, "conv-1", bad_target, actor="ai")  # type: ignore[arg-type]
        assert (exc.value.current, exc.value.target, p_bad.conn.rollbacks) == (
            locked,
            bad_target,
            1,
        )

    def upd_handler(q: str, p: dict[str, Any]):
        if "pg_advisory_xact_lock" in q:
            return 1, None, []
        if "SELECT workspace_id, conversation_id, agent_id" in q:
            return 1, _row(mode="active", agent_id=None), []
        assert "agent_id = COALESCE(agent_id, %(agent_id)s)" in q
        return (
            1,
            _row(
                mode=p["mode"],
                agent_id=p["agent_id"],
                mode_updated_by=p["actor"],
                mode_updated_at=now,
            ),
            [],
        )

    _, opt_repo = _run(upd_handler)
    t_opt, ok_opt = await opt_repo.set_mode(ctx, "conv-1", ConversationMode.HUMAN_CONTROL)  # type: ignore[arg-type]
    assert (
        ok_opt is True
        and t_opt.mode is ConversationMode.HUMAN_CONTROL
        and t_opt.mode_updated_by is None
    )
    t_op, ok_op = await opt_repo.set_mode(
        ctx, "conv-1", ConversationMode.HUMAN_CONTROL, actor="op", agent_id="agent-9"
    )  # type: ignore[arg-type]
    assert ok_op is True and (t_op.mode, t_op.agent_id, t_op.mode_updated_by) == (
        ConversationMode.HUMAN_CONTROL,
        "agent-9",
        "op",
    )
