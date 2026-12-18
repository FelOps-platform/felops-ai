"""Outbound event sender port (Contract §2, §9)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from felops.domain.events import EventEnvelope


@runtime_checkable
class EventSender(Protocol):
    """Deliver Contract §9 webhook envelopes to the Backend ``POST /webhooks/ai``."""

    async def send(self, event: EventEnvelope) -> bool | None: ...

