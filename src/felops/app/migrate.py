"""CLI entrypoint for applying FelOps Postgres migrations and checkpointer schema."""

from __future__ import annotations

import asyncio
import logging

from felops.adapters.postgres import (
    MigrationError,
    PostgresPool,
    build_postgres_checkpointer,
    run_migrations,
    setup_postgres_checkpointer,
)
from felops.app.settings import Settings

logger = logging.getLogger(__name__)


async def run_migrate(settings: Settings | None = None) -> list[int]:
    """Open Postgres, apply numbered SQL migrations, and initialize checkpointer DDL."""
    resolved_settings = settings if settings is not None else Settings()
    config = resolved_settings.database.to_postgres_config()
    pool = PostgresPool(config)
    try:
        await pool.open()
        applied = await run_migrations(pool)
        checkpointer_ready = False
        if resolved_settings.database.checkpointer_backend != "memory":
            checkpointer = build_postgres_checkpointer(pool)
            await setup_postgres_checkpointer(checkpointer)
            checkpointer_ready = True
        logger.info(
            "Postgres migrations complete for %s (applied=%s, checkpointer_ready=%s)",
            pool.redacted_dsn,
            applied,
            checkpointer_ready,
        )
        return applied
    finally:
        await pool.close()


def main() -> int:
    """Run ``felops.app.migrate`` as a standalone CLI command."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(levelname)s %(name)s: %(message)s",
        )
    try:
        asyncio.run(run_migrate())
    except (ConnectionError, MigrationError, RuntimeError, ValueError) as exc:
        logger.error("Postgres migration failed: %s", exc)
        return 1
    except Exception as exc:
        logger.error("Postgres migration failed (%s)", type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
