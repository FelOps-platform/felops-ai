"""Lightweight forward-only SQL migration runner for FelOps Postgres tables."""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from psycopg_pool import AsyncConnectionPool

from felops.adapters.postgres.pool import PostgresPool

logger = logging.getLogger(__name__)

MIGRATION_ADVISORY_LOCK_KEY = 5063537668166864201
DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parent / "sql"
_MIGRATION_FILENAME_RE = re.compile(r"^(\d{4})_([a-z0-9_]+)\.sql$")

_CREATE_MIGRATIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS felops_schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    checksum TEXT NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
)
""".strip()


class MigrationError(RuntimeError):
    """Raised when SQL migration discovery, ordering, or execution fails."""


class MigrationChecksumError(MigrationError):
    """Raised when a previously applied migration file has changed on disk."""


@dataclass(frozen=True, slots=True)
class Migration:
    """A numbered SQL migration script discovered on disk."""

    version: int
    name: str
    path: Path
    sql: str
    checksum: str


def _normalize_sql_and_checksum(raw_sql: str) -> tuple[str, str]:
    normalized = raw_sql.replace("\r\n", "\n").replace("\r", "\n")
    checksum = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return normalized, checksum


def discover_migrations(migrations_dir: Path | None = None) -> list[Migration]:
    """Scan ``migrations_dir`` for ``NNNN_name.sql`` files sorted by version."""
    target_dir = DEFAULT_MIGRATIONS_DIR if migrations_dir is None else Path(migrations_dir)
    if not target_dir.is_dir():
        raise MigrationError(f"Migrations directory does not exist: {target_dir}")

    migrations: list[Migration] = []
    seen_versions: dict[int, Path] = {}

    for entry in sorted(target_dir.iterdir(), key=lambda item: item.name):
        if not entry.is_file() or entry.suffix != ".sql":
            continue
        match = _MIGRATION_FILENAME_RE.match(entry.name)
        if match is None:
            raise MigrationError(
                f"Invalid migration filename {entry.name!r}; expected NNNN_snake_case.sql"
            )
        version = int(match.group(1))
        name = match.group(2)
        if version < 1:
            raise MigrationError(f"Migration version must be >= 1: {entry.name}")
        if version in seen_versions:
            raise MigrationError(
                f"Duplicate migration version {version:04d}: "
                f"{seen_versions[version].name} and {entry.name}"
            )
        seen_versions[version] = entry

        sql, checksum = _normalize_sql_and_checksum(entry.read_text(encoding="utf-8"))
        migrations.append(
            Migration(
                version=version,
                name=name,
                path=entry,
                sql=sql,
                checksum=checksum,
            )
        )

    migrations.sort(key=lambda m: m.version)
    return migrations


def _unpack_migration_row(row: Any) -> dict[str, Any]:
    if isinstance(row, Mapping):
        return {
            "version": int(row["version"]),
            "name": str(row["name"]),
            "checksum": str(row["checksum"]),
            "applied_at": row["applied_at"],
        }
    return {
        "version": int(row[0]),
        "name": str(row[1]),
        "checksum": str(row[2]),
        "applied_at": row[3],
    }


async def run_migrations(
    pool: PostgresPool | AsyncConnectionPool[Any],
    *,
    migrations_dir: Path | None = None,
) -> list[int]:
    """Apply pending SQL migrations idempotently under a session advisory lock."""
    migrations = discover_migrations(migrations_dir)
    migrations_by_version = {migration.version: migration for migration in migrations}
    newly_applied: list[int] = []

    async with pool.connection() as conn:
        if not getattr(conn, "autocommit", True):
            raise MigrationError("run_migrations requires an autocommit connection")
        await conn.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_ADVISORY_LOCK_KEY,))
        active_exc: BaseException | None = None
        try:
            await conn.execute(_CREATE_MIGRATIONS_TABLE_SQL)
            cur = await conn.execute(
                "SELECT version, name, checksum, applied_at "
                "FROM felops_schema_migrations ORDER BY version ASC"
            )
            rows = await cur.fetchall()
            applied_rows = [_unpack_migration_row(row) for row in rows]

            applied_versions: set[int] = set()
            for applied in applied_rows:
                version = applied["version"]
                applied_name = applied["name"]
                applied_checksum = applied["checksum"]
                disk_migration = migrations_by_version.get(version)
                if disk_migration is None:
                    raise MigrationError(
                        f"Applied migration {version:04d}_{applied_name} is missing on disk"
                    )
                if applied_checksum != disk_migration.checksum:
                    raise MigrationChecksumError(
                        f"Checksum mismatch for migration {version:04d}_{disk_migration.name}: "
                        f"applied={applied_checksum}, disk={disk_migration.checksum}"
                    )
                applied_versions.add(version)

            for migration in migrations:
                if migration.version in applied_versions:
                    continue
                try:
                    async with conn.transaction():
                        await conn.execute("SET LOCAL statement_timeout = 0")
                        if migration.sql.strip():
                            # Pass prepare=False so psycopg v3 executes in simple query mode and
                            # supports multi-statement SQL files even if pooling enables prepares.
                            await conn.execute(migration.sql, prepare=False)
                        await conn.execute(
                            "INSERT INTO felops_schema_migrations (version, name, checksum) "
                            "VALUES (%s, %s, %s)",
                            (migration.version, migration.name, migration.checksum),
                        )
                except psycopg.Error as exc:
                    raise MigrationError(
                        f"Failed applying migration {migration.version:04d}_{migration.name}: "
                        f"{type(exc).__name__}"
                    ) from exc
                newly_applied.append(migration.version)
                logger.info(
                    "Applied Postgres migration %04d_%s",
                    migration.version,
                    migration.name,
                )
        except BaseException as exc:
            active_exc = exc
            raise
        finally:
            try:
                await conn.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_ADVISORY_LOCK_KEY,))
            except BaseException as unlock_exc:
                close_fn = getattr(conn, "close", None)
                if callable(close_fn):
                    try:
                        await close_fn()
                    except BaseException:
                        pass
                if isinstance(unlock_exc, Exception):
                    logger.warning(
                        "Failed to release Postgres migration advisory lock (%s); "
                        "closed connection to release session lock",
                        type(unlock_exc).__name__,
                    )
                elif active_exc is None:
                    raise

    return newly_applied


async def applied_migrations(
    pool: PostgresPool | AsyncConnectionPool[Any],
) -> list[dict[str, Any]]:
    """Return applied migrations ordered ascending, or ``[]`` before initialization."""
    async with pool.connection() as conn:
        try:
            cur = await conn.execute(
                "SELECT version, name, checksum, applied_at "
                "FROM felops_schema_migrations ORDER BY version ASC"
            )
        except psycopg.errors.UndefinedTable:
            return []
        rows = await cur.fetchall()
    return [_unpack_migration_row(row) for row in rows]
