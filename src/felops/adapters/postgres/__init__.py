"""Shared async Postgres pool, SQL migrations, and LangGraph checkpointer adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from felops.adapters.postgres.config import PostgresConfig, redact_dsn, validate_postgres_dsn

if TYPE_CHECKING:
    from felops.adapters.postgres.checkpointer import (
        CHECKPOINTER_SETUP_ADVISORY_LOCK_KEY,
        build_postgres_checkpointer,
        make_checkpoint_serializer,
        setup_postgres_checkpointer,
    )
    from felops.adapters.postgres.conversations import PostgresConversationRepository
    from felops.adapters.postgres.jobs import PostgresJobRepository
    from felops.adapters.postgres.knowledge_sources import PostgresKnowledgeSourceRepository
    from felops.adapters.postgres.ledger import PostgresLedger
    from felops.adapters.postgres.migrations import (
        MIGRATION_ADVISORY_LOCK_KEY,
        Migration,
        MigrationChecksumError,
        MigrationError,
        applied_migrations,
        discover_migrations,
        run_migrations,
    )
    from felops.adapters.postgres.pool import PostgresPool

_POOL_EXPORTS = frozenset({"PostgresPool"})
_CONVERSATIONS_EXPORTS = frozenset({"PostgresConversationRepository"})
_JOBS_EXPORTS = frozenset({"PostgresJobRepository"})
_KNOWLEDGE_SOURCES_EXPORTS = frozenset({"PostgresKnowledgeSourceRepository"})
_LEDGER_EXPORTS = frozenset({"PostgresLedger"})
_MIGRATION_EXPORTS = frozenset(
    {
        "MIGRATION_ADVISORY_LOCK_KEY",
        "Migration",
        "MigrationChecksumError",
        "MigrationError",
        "applied_migrations",
        "discover_migrations",
        "run_migrations",
    }
)
_CHECKPOINTER_EXPORTS = frozenset(
    {
        "CHECKPOINTER_SETUP_ADVISORY_LOCK_KEY",
        "build_postgres_checkpointer",
        "make_checkpoint_serializer",
        "setup_postgres_checkpointer",
    }
)

__all__ = [
    "CHECKPOINTER_SETUP_ADVISORY_LOCK_KEY",
    "MIGRATION_ADVISORY_LOCK_KEY",
    "Migration",
    "MigrationChecksumError",
    "MigrationError",
    "PostgresConfig",
    "PostgresConversationRepository",
    "PostgresJobRepository",
    "PostgresKnowledgeSourceRepository",
    "PostgresLedger",
    "PostgresPool",
    "applied_migrations",
    "build_postgres_checkpointer",
    "discover_migrations",
    "make_checkpoint_serializer",
    "redact_dsn",
    "run_migrations",
    "setup_postgres_checkpointer",
    "validate_postgres_dsn",
]


def __getattr__(name: str) -> Any:
    """Lazily load psycopg and langgraph-checkpoint-postgres adapters on demand."""
    if name in _POOL_EXPORTS:
        from felops.adapters.postgres import pool

        return getattr(pool, name)
    if name in _CONVERSATIONS_EXPORTS:
        from felops.adapters.postgres import conversations

        return getattr(conversations, name)
    if name in _JOBS_EXPORTS:
        from felops.adapters.postgres import jobs

        return getattr(jobs, name)
    if name in _KNOWLEDGE_SOURCES_EXPORTS:
        from felops.adapters.postgres import knowledge_sources

        return getattr(knowledge_sources, name)
    if name in _LEDGER_EXPORTS:
        from felops.adapters.postgres import ledger

        return getattr(ledger, name)
    if name in _MIGRATION_EXPORTS:
        from felops.adapters.postgres import migrations

        return getattr(migrations, name)
    if name in _CHECKPOINTER_EXPORTS:
        from felops.adapters.postgres import checkpointer

        return getattr(checkpointer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
