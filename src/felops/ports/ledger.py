"""Idempotency ledger port (§4 Executor, §4.3).

Used by ``Executor`` for all **non-preview** tool calls (both reads and
side-effecting calls).  New invocations generate fresh per-attempt
``idem_key`` values in ``tool_selector``, so new reads still run live while
same-key retries, crash/resume replays, and duplicate deliveries return the
stored terminal outcome.

Implementations must be:

* **Workspace-scoped**: keyed by ``(workspace_id, idem_key)``.
* **Non-blank keyed**: blank/whitespace ``workspace_id`` or ``idem_key``
  values must raise ``ValueError``.
* **First-writer-wins**: ``put`` returns ``False`` when a terminal result
  already exists for ``(workspace_id, idem_key)`` and must never overwrite it.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from felops.domain.tools import ToolResult


class CorruptLedgerEntryError(RuntimeError):
    """Raised when a persisted ledger entry cannot be deserialized into ``ToolResult``.

    Adapters must raise this without embedding raw payloads or tool arguments
    in the exception message.
    """


@runtime_checkable
class IdempotencyLedger(Protocol):
    """Workspace-scoped first-writer-wins ledger for terminal tool results."""

    async def get(self, workspace_id: str, idem_key: str) -> ToolResult | None:
        """Return the stored terminal result, or ``None`` when unseen."""
        ...

    async def put(self, workspace_id: str, idem_key: str, result: ToolResult) -> bool:
        """Store a terminal result; return ``False`` when one already existed."""
        ...


__all__ = [
    "CorruptLedgerEntryError",
    "IdempotencyLedger",
]
