"""Postgres-backed IdempotencyLedger adapter (Task 3.6, ADR-0008)."""

from __future__ import annotations

import asyncio
import math

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from felops.adapters.postgres.pool import PostgresPool
from felops.domain.tools import ToolResult
from felops.ports.ledger import CorruptLedgerEntryError

_GET = """
SELECT result
  FROM idempotency_ledger
 WHERE workspace_id = %(ws)s AND idem_key = %(key)s
"""

_PUT = """
INSERT INTO idempotency_ledger (workspace_id, idem_key, result)
VALUES (%(ws)s, %(key)s, %(result)s)
ON CONFLICT (workspace_id, idem_key) DO NOTHING
"""


def _normalize_key(workspace_id: str, idem_key: str) -> tuple[str, str]:
    ws = workspace_id.strip()
    key = idem_key.strip()
    if not ws or not key:
        raise ValueError("workspace_id and idem_key must be non-blank")
    return ws, key


class PostgresLedger:
    """Postgres implementation of :class:`felops.ports.ledger.IdempotencyLedger`."""

    def __init__(self, pool: PostgresPool, *, timeout: float = 5.0) -> None:
        if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number")
        self._pool = pool
        self._timeout = float(timeout)

    async def get(self, workspace_id: str, idem_key: str) -> ToolResult | None:
        ws, key = _normalize_key(workspace_id, idem_key)
        async with asyncio.timeout(self._timeout):
            async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(_GET, {"ws": ws, "key": key})
                row = await cur.fetchone()
        if row is None:
            return None
        raw = row["result"]
        try:
            if isinstance(raw, str):
                return ToolResult.model_validate_json(raw)
            return ToolResult.model_validate(raw)
        except (ValidationError, ValueError, TypeError) as exc:
            raise CorruptLedgerEntryError("corrupt_ledger_entry") from exc

    async def put(self, workspace_id: str, idem_key: str, result: ToolResult) -> bool:
        ws, key = _normalize_key(workspace_id, idem_key)
        payload = result.model_dump(mode="json")
        async with asyncio.timeout(self._timeout):
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    _PUT,
                    {"ws": ws, "key": key, "result": Jsonb(payload)},
                )
                return cur.rowcount == 1


__all__ = ["PostgresLedger"]
