"""Unit tests for versioned SQL migration discovery, locking, checksums, and CLI."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg
import pytest

from felops.adapters.postgres import (
    MIGRATION_ADVISORY_LOCK_KEY,
    MigrationChecksumError,
    MigrationError,
    applied_migrations,
    discover_migrations,
    run_migrations,
)
from felops.app import migrate as migrate_module
from felops.app.settings import Settings


class _FakeCursor:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self._rows = rows or []

    async def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FakeMigrationConn:
    def __init__(self) -> None:
        self.autocommit = True
        self.closed = False
        self.table_exists = False
        self.applied: dict[int, dict[str, Any]] = {}
        self._snapshot: dict[int, dict[str, Any]] | None = None
        self.in_tx = False
        self.calls: list[tuple[str, Any]] = []
        self.lock_held = False
        self.fail_on_sql_substring: str | None = None
        self.fail_on_sql_exc: Exception | None = None
        self.fail_on_unlock = False
        self.unlock_exc: BaseException | None = None

    async def close(self) -> None:
        self.closed = True

    @asynccontextmanager
    async def transaction(self):
        self.in_tx = True
        self._snapshot = {k: dict(v) for k, v in self.applied.items()}
        try:
            yield self
        except Exception:
            if self._snapshot is not None:
                self.applied = self._snapshot
            raise
        finally:
            self._snapshot = None
            self.in_tx = False

    async def execute(
        self,
        query: str,
        params: Any = None,
        *,
        prepare: bool | None = None,
    ) -> _FakeCursor:
        self.calls.append((query, params))
        normalized = " ".join(query.split())

        if normalized.startswith("SELECT pg_advisory_lock("):
            assert params == (MIGRATION_ADVISORY_LOCK_KEY,)
            self.lock_held = True
            return _FakeCursor()

        if normalized.startswith("SELECT pg_advisory_unlock("):
            assert params == (MIGRATION_ADVISORY_LOCK_KEY,)
            if self.unlock_exc is not None:
                raise self.unlock_exc
            if self.fail_on_unlock:
                raise RuntimeError("unlock failed")
            self.lock_held = False
            return _FakeCursor()

        if normalized == "SET LOCAL statement_timeout = 0":
            assert params is None
            assert self.in_tx is True
            return _FakeCursor()

        if normalized.startswith("CREATE TABLE IF NOT EXISTS felops_schema_migrations"):
            self.table_exists = True
            return _FakeCursor()

        if normalized.startswith(
            "SELECT version, name, checksum, applied_at FROM felops_schema_migrations"
        ):
            if not self.table_exists:
                raise psycopg.errors.UndefinedTable("felops_schema_migrations does not exist")
            rows = [self.applied[v] for v in sorted(self.applied)]
            return _FakeCursor(rows)

        if normalized.startswith("INSERT INTO felops_schema_migrations"):
            version, name, checksum = params
            self.applied[int(version)] = {
                "version": int(version),
                "name": str(name),
                "checksum": str(checksum),
                "applied_at": datetime.now(timezone.utc),
            }
            return _FakeCursor()

        # Migration SQL execution path: pass params=None and prepare=False (simple query mode).
        assert params is None
        assert prepare is False
        assert self.in_tx is True
        if self.fail_on_sql_substring and self.fail_on_sql_substring in query:
            if self.fail_on_sql_exc is not None:
                raise self.fail_on_sql_exc
            raise RuntimeError("simulated SQL failure")
        return _FakeCursor()


class _FakeMigrationPool:
    def __init__(self, conn: _FakeMigrationConn | None = None) -> None:
        self.conn = conn or _FakeMigrationConn()

    @asynccontextmanager
    async def connection(self):
        yield self.conn


def test_discover_migrations_packaged_baseline_and_validation(tmp_path: Path) -> None:
    packaged = discover_migrations()
    assert len(packaged) >= 1
    assert packaged[0].version == 1
    assert packaged[0].name == "baseline"
    assert "SELECT 1;" in packaged[0].sql

    # Sorting & CRLF checksum normalization
    m2 = tmp_path / "0002_second.sql"
    m1 = tmp_path / "0001_first.sql"
    m2.write_bytes(b"SELECT 2;\r\nSELECT 3;\r\n")
    m1.write_text("SELECT 1;\n", encoding="utf-8")
    discovered = discover_migrations(tmp_path)
    assert [m.version for m in discovered] == [1, 2]
    assert discovered[1].sql == "SELECT 2;\nSELECT 3;\n"

    # Line-ending normalization yields identical checksum
    lf_dir = tmp_path / "lf"
    lf_dir.mkdir()
    (lf_dir / "0002_second.sql").write_bytes(b"SELECT 2;\nSELECT 3;\n")
    assert discover_migrations(lf_dir)[0].checksum == discovered[1].checksum

    # Duplicate version rejected
    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    (dup_dir / "0001_alpha.sql").write_text("SELECT 1;\n", encoding="utf-8")
    (dup_dir / "0001_beta.sql").write_text("SELECT 1;\n", encoding="utf-8")
    with pytest.raises(MigrationError, match="Duplicate migration version 0001"):
        discover_migrations(dup_dir)

    # Malformed filename rejected
    bad_name_dir = tmp_path / "bad_name"
    bad_name_dir.mkdir()
    (bad_name_dir / "1_bad.sql").write_text("SELECT 1;\n", encoding="utf-8")
    with pytest.raises(MigrationError, match="Invalid migration filename"):
        discover_migrations(bad_name_dir)

    # Zero version rejected
    zero_dir = tmp_path / "zero"
    zero_dir.mkdir()
    (zero_dir / "0000_zero.sql").write_text("SELECT 1;\n", encoding="utf-8")
    with pytest.raises(MigrationError, match="version must be >= 1"):
        discover_migrations(zero_dir)

    # Missing directory rejected
    with pytest.raises(MigrationError, match="does not exist"):
        discover_migrations(tmp_path / "missing")


@pytest.mark.asyncio
async def test_run_migrations_idempotent_multi_statement_checksum_and_rollback(
    tmp_path: Path,
) -> None:
    (tmp_path / "0001_init.sql").write_text(
        "CREATE TABLE t1 (id INT);\nCREATE TABLE t2 (id INT);\n",
        encoding="utf-8",
    )
    (tmp_path / "0002_seed.sql").write_text("INSERT INTO t1 VALUES (1);\n", encoding="utf-8")

    pool = _FakeMigrationPool()
    assert await applied_migrations(pool) == []

    first = await run_migrations(pool, migrations_dir=tmp_path)
    assert first == [1, 2]
    assert pool.conn.lock_held is False
    assert [m["version"] for m in await applied_migrations(pool)] == [1, 2]

    # Verify multi-statement migration executed in simple query mode (params=None)
    # and disabled statement_timeout inside the migration transaction.
    sql_calls = [
        (idx, q, p)
        for idx, (q, p) in enumerate(pool.conn.calls)
        if "CREATE TABLE t1" in q
    ]
    assert len(sql_calls) == 1
    assert sql_calls[0][2] is None
    assert pool.conn.calls[sql_calls[0][0] - 1] == ("SET LOCAL statement_timeout = 0", None)

    # Re-running is idempotent.
    second = await run_migrations(pool, migrations_dir=tmp_path)
    assert second == []
    assert pool.conn.lock_held is False

    # Checksum drift raises MigrationChecksumError and releases advisory lock.
    (tmp_path / "0002_seed.sql").write_text("INSERT INTO t1 VALUES (999);\n", encoding="utf-8")
    with pytest.raises(MigrationChecksumError, match="0002_seed"):
        await run_migrations(pool, migrations_dir=tmp_path)
    assert pool.conn.lock_held is False

    # Restore valid 0002, add failing 0003 -> atomic rollback leaves version 3 unrecorded.
    (tmp_path / "0002_seed.sql").write_text("INSERT INTO t1 VALUES (1);\n", encoding="utf-8")
    (tmp_path / "0003_broken.sql").write_text("BROKEN SQL;\n", encoding="utf-8")
    pool.conn.fail_on_sql_substring = "BROKEN SQL"
    with pytest.raises(RuntimeError, match="simulated SQL failure"):
        await run_migrations(pool, migrations_dir=tmp_path)
    assert pool.conn.lock_held is False
    assert [m["version"] for m in await applied_migrations(pool)] == [1, 2]

    # Unlock failure must NOT mask the original SQL error and closes tainted connection.
    pool.conn.fail_on_unlock = True
    with pytest.raises(RuntimeError, match="simulated SQL failure"):
        await run_migrations(pool, migrations_dir=tmp_path)
    assert pool.conn.closed is True

    # Missing applied migration on disk raises MigrationError.
    pool.conn.closed = False
    pool.conn.fail_on_unlock = False
    (tmp_path / "0003_broken.sql").unlink()
    (tmp_path / "0002_seed.sql").unlink()
    with pytest.raises(MigrationError, match="missing on disk"):
        await run_migrations(pool, migrations_dir=tmp_path)
    assert pool.conn.lock_held is False


@pytest.mark.asyncio
async def test_run_migrations_autocommit_psycopg_error_and_unlock_cleanup(
    tmp_path: Path,
) -> None:
    (tmp_path / "0003_broken.sql").write_text("BAD SQL;\n", encoding="utf-8")

    # Non-autocommit connection rejected before taking advisory lock.
    non_ac_pool = _FakeMigrationPool()
    non_ac_pool.conn.autocommit = False
    with pytest.raises(MigrationError, match="autocommit"):
        await run_migrations(non_ac_pool, migrations_dir=tmp_path)
    assert non_ac_pool.conn.calls == []

    # psycopg.Error during SQL apply wraps into MigrationError naming 0003_broken.
    pg_err_pool = _FakeMigrationPool()
    pg_err_pool.conn.fail_on_sql_substring = "BAD SQL"
    pg_err_pool.conn.fail_on_sql_exc = psycopg.errors.SyntaxError("bad syntax")
    with pytest.raises(MigrationError, match="0003_broken") as err_info:
        await run_migrations(pg_err_pool, migrations_dir=tmp_path)
    assert isinstance(err_info.value.__cause__, psycopg.errors.SyntaxError)
    assert pg_err_pool.conn.lock_held is False

    # Unlock CancelledError closes connection and preserves active error or propagates cancellation.
    cancel_on_ok_pool = _FakeMigrationPool()
    (tmp_path / "0003_broken.sql").write_text("SELECT 3;\n", encoding="utf-8")
    cancel_on_ok_pool.conn.unlock_exc = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await run_migrations(cancel_on_ok_pool, migrations_dir=tmp_path)
    assert cancel_on_ok_pool.conn.closed is True

    cancel_on_err_pool = _FakeMigrationPool()
    (tmp_path / "0003_broken.sql").write_text("BAD SQL;\n", encoding="utf-8")
    cancel_on_err_pool.conn.fail_on_sql_substring = "BAD SQL"
    cancel_on_err_pool.conn.fail_on_sql_exc = psycopg.errors.SyntaxError("bad syntax")
    cancel_on_err_pool.conn.unlock_exc = asyncio.CancelledError()
    with pytest.raises(MigrationError, match="0003_broken"):
        await run_migrations(cancel_on_err_pool, migrations_dir=tmp_path)
    assert cancel_on_err_pool.conn.closed is True


@pytest.mark.asyncio
async def test_migrate_cli_runs_migrations_and_checkpointer_setup(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    events: list[str] = []

    class _StubPool:
        def __init__(self, config: Any) -> None:
            self.config = config
            self.redacted_dsn = config.redacted_dsn

        async def open(self) -> None:
            events.append("open")

        async def close(self) -> None:
            events.append("close")

    async def _fake_run_migrations(pool: Any) -> list[int]:
        events.append("run_migrations")
        return [1]

    def _fake_build_checkpointer(pool: Any) -> object:
        events.append("build_checkpointer")
        return object()

    async def _fake_setup_checkpointer(cp: Any) -> None:
        events.append("setup_checkpointer")

    monkeypatch.setattr(migrate_module, "PostgresPool", _StubPool)
    monkeypatch.setattr(migrate_module, "run_migrations", _fake_run_migrations)
    monkeypatch.setattr(migrate_module, "build_postgres_checkpointer", _fake_build_checkpointer)
    monkeypatch.setattr(migrate_module, "setup_postgres_checkpointer", _fake_setup_checkpointer)

    settings = Settings(
        _env_file=None,
        database={
            "url": "postgresql://felops:SUPER_SECRET_PW@db.internal:5432/felops",
            "checkpointer_backend": "auto",
        },
    )
    with caplog.at_level(logging.INFO, logger="felops.app.migrate"):
        applied = await migrate_module.run_migrate(settings=settings)

    assert applied == [1]
    assert events == ["open", "run_migrations", "build_checkpointer", "setup_checkpointer", "close"]
    assert "postgresql://felops:***@db.internal:5432/felops" in caplog.text
    assert "SUPER_SECRET_PW" not in caplog.text

    # memory backend runs SQL migrations but skips checkpointer setup
    events.clear()
    mem_settings = Settings(
        _env_file=None,
        database={
            "url": "postgresql://felops:SUPER_SECRET_PW@db.internal:5432/felops",
            "checkpointer_backend": "memory",
        },
    )
    await migrate_module.run_migrate(settings=mem_settings)
    assert events == ["open", "run_migrations", "close"]

    # Pool still closes when run_migrations fails
    events.clear()

    async def _failing_migrations(pool: Any) -> list[int]:
        events.append("run_migrations_fail")
        raise MigrationChecksumError("checksum mismatch")

    monkeypatch.setattr(migrate_module, "run_migrations", _failing_migrations)
    with pytest.raises(MigrationChecksumError):
        await migrate_module.run_migrate(settings=settings)
    assert events == ["open", "run_migrations_fail", "close"]

    # Pool still closes when pool.open() fails or is cancelled
    for open_exc in (ConnectionError("connect failed"), asyncio.CancelledError()):
        events.clear()

        class _FailingOpenPool(_StubPool):
            async def open(self) -> None:
                events.append("open_fail")
                raise open_exc

        monkeypatch.setattr(migrate_module, "PostgresPool", _FailingOpenPool)
        with pytest.raises(type(open_exc)):
            await migrate_module.run_migrate(settings=settings)
        assert events == ["open_fail", "close"]


def test_migrate_main_exit_codes(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATABASE__URL", raising=False)

    with caplog.at_level(logging.ERROR, logger="felops.app.migrate"):
        assert migrate_module.main() == 1
    assert "DATABASE__URL" in caplog.text

    async def _ok_run_migrate() -> list[int]:
        return [1]

    monkeypatch.setattr(migrate_module, "run_migrate", _ok_run_migrate)
    assert migrate_module.main() == 0
