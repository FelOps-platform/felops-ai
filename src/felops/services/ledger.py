"""In-memory IdempotencyLedger implementation for tests and Postgres-free runs."""

from __future__ import annotations

import asyncio

from felops.domain.tools import ToolResult


def _normalize_key(workspace_id: str, idem_key: str) -> tuple[str, str]:
    ws = workspace_id.strip()
    key = idem_key.strip()
    if not ws or not key:
        raise ValueError("workspace_id and idem_key must be non-blank")
    return ws, key


class InMemoryLedger:
    """In-memory implementation of :class:`felops.ports.ledger.IdempotencyLedger`."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], ToolResult] = {}
        self._lock = asyncio.Lock()

    async def get(self, workspace_id: str, idem_key: str) -> ToolResult | None:
        key = _normalize_key(workspace_id, idem_key)
        async with self._lock:
            entry = self._entries.get(key)
            return entry.model_copy(deep=True) if entry is not None else None

    async def put(self, workspace_id: str, idem_key: str, result: ToolResult) -> bool:
        key = _normalize_key(workspace_id, idem_key)
        async with self._lock:
            if key in self._entries:
                return False
            self._entries[key] = result.model_copy(deep=True)
            return True


__all__ = ["InMemoryLedger"]
