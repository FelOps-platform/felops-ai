"""In-process event delivery and bounded replay history."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from typing import Any

from felops.domain.agent import DEFAULT_SUB_AGENT_ID
from felops.domain.events import EventEnvelope, EventType


class EventBus:
    """Publish events to live subscribers and retain replayable history."""

    def __init__(self, *, max_history_per_conversation: int = 1000) -> None:
        if max_history_per_conversation <= 0:
            raise ValueError("max_history_per_conversation must be greater than zero")

        self._max_history_per_conversation = max_history_per_conversation
        self._seq: dict[tuple[str, str], int] = {}
        self._history: dict[tuple[str, str], deque[EventEnvelope]] = {}
        self._subscribers: dict[
            tuple[str, str], set[asyncio.Queue[EventEnvelope | None]]
        ] = {}
        self._closed = False

    def publish(
        self,
        *,
        event_type: EventType,
        workspace_id: str,
        agent_id: str,
        conversation_id: str,
        job_id: str,
        data: dict[str, Any] | None = None,
        sub_agent_id: str = DEFAULT_SUB_AGENT_ID,
    ) -> EventEnvelope:
        """Create and publish an event, assigning a sequence per conversation."""
        key = (workspace_id, conversation_id)
        seq = self._seq.get(key, 0) + 1
        self._seq[key] = seq
        envelope = EventEnvelope(
            seq=seq,
            type=event_type,
            workspace_id=workspace_id,
            agent_id=agent_id,
            sub_agent_id=sub_agent_id,
            conversation_id=conversation_id,
            job_id=job_id,
            data=dict(data or {}),
        )

        if self._closed:
            return envelope

        if event_type is not EventType.MESSAGE_DELTA:
            history = self._history.get(key)
            if history is None:
                history = deque(maxlen=self._max_history_per_conversation)
                self._history[key] = history
            history.append(envelope)

        for queue in self._subscribers.get(key, set()):
            queue.put_nowait(envelope)
        return envelope

    async def subscribe(
        self,
        workspace_id: str,
        conversation_id: str,
        *,
        after_seq: int = 0,
    ) -> AsyncIterator[EventEnvelope]:
        """Yield replayable events after a sequence, followed by live events."""
        if after_seq < 0:
            raise ValueError("after_seq must be non-negative")
        if self._closed:
            return

        key = (workspace_id, conversation_id)
        queue: asyncio.Queue[EventEnvelope | None] = asyncio.Queue()
        self._subscribers.setdefault(key, set()).add(queue)
        last_sent_seq = after_seq
        try:
            history = [e for e in self._history.get(key, ()) if e.seq > after_seq]
            for envelope in history:
                last_sent_seq = envelope.seq
                yield envelope

            while True:
                envelope = await queue.get()
                if envelope is None or self._closed:
                    break
                if envelope.seq <= last_sent_seq:
                    continue
                last_sent_seq = envelope.seq
                yield envelope
        finally:
            subscribers = self._subscribers.get(key)
            if subscribers is not None:
                subscribers.discard(queue)
                if not subscribers:
                    self._subscribers.pop(key, None)

    async def close(self) -> None:
        """Stop the bus and wake all active subscribers."""
        self._closed = True
        for queues in self._subscribers.values():
            for queue in queues:
                queue.put_nowait(None)
