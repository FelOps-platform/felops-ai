"""Outbound event sender seam (Task 3.10 owns transport and retry)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from felops.domain.events import EventEnvelope


@runtime_checkable
class EventSender(Protocol):
    """Enqueue one already-persisted event for webhook delivery."""

    async def send(self, event: EventEnvelope) -> None: ...

