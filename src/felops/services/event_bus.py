"""In-process event delivery and bounded replay history."""

from __future__ import annotations

import asyncio
import copy
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from typing import Any

from felops.domain.agent import DEFAULT_SUB_AGENT_ID
from felops.domain.events import EventEnvelope, EventType


class EventBus:
    """Publish events to live subscribers and retain replayable history.

    Single-process only: state lives in this process's event loop, so run exactly one API
    worker (Design §2.2).

    Deltas may fill only half of a subscriber's queue and are skipped for that
    subscriber past that point; a subscriber that cannot take any other event is
    disconnected so it can reconnect with ``Last-Event-ID``. Sequences stay
    monotonic per conversation within the process, even after the conversation
    is forgotten by the LRU cap.
    """

    def __init__(
        self,
        *,
        max_history_per_conversation: int = 1000,
        max_subscriber_queue: int = 512,
        max_conversations: int = 1000,
    ) -> None:
        if max_history_per_conversation <= 0:
            raise ValueError("max_history_per_conversation must be greater than zero")
        if max_subscriber_queue <= 0:
            raise ValueError("max_subscriber_queue must be > 0")
        if max_conversations <= 0:
            raise ValueError("max_conversations must be > 0")

        self._max_history = max_history_per_conversation
        self._max_queue = max_subscriber_queue
        self._delta_room = max(1, max_subscriber_queue // 2)
        self._max_conversations = max_conversations
        self._seq: OrderedDict[tuple[str, str], int] = OrderedDict()
        # Highest seq of any forgotten conversation. A conversation that comes
        # back continues above it, so no seq is reused within the process.
        self._evicted_seq_floor = 0
        self._history: dict[tuple[str, str], deque[EventEnvelope]] = {}
        self._subscribers: dict[tuple[str, str], set[asyncio.Queue[EventEnvelope | None]]] = {}
        self._closed = False

    def _remove_subscriber(
        self, key: tuple[str, str], queue: asyncio.Queue[EventEnvelope | None]
    ) -> None:
        subscribers = self._subscribers.get(key)
        if subscribers is None:
            return
        subscribers.discard(queue)
        if not subscribers:
            del self._subscribers[key]

    @staticmethod
    def _stop(queue: asyncio.Queue[EventEnvelope | None]) -> None:
        """End a subscriber: drop pending events, then push the stop sentinel.

        Draining first guarantees the sentinel fits even in a full queue.
        """
        while not queue.empty():
            queue.get_nowait()
        queue.put_nowait(None)

    def _evict_idle_conversations(self, keep: tuple[str, str]) -> None:
        """Drop oldest conversations over the cap; never one with live subscribers."""
        for key in list(self._seq):
            if len(self._seq) <= self._max_conversations:
                break
            if key == keep or key in self._subscribers:
                continue
            self._evicted_seq_floor = max(self._evicted_seq_floor, self._seq.pop(key))
            self._history.pop(key, None)

    def next_seq(self, workspace_id: str, conversation_id: str) -> int:
        """Allocate the next sequence without publishing or retaining an event."""
        key = (workspace_id, conversation_id)
        seq = self._seq.get(key, self._evicted_seq_floor) + 1
        self._seq[key] = seq
        self._seq.move_to_end(key)
        if len(self._seq) > self._max_conversations:
            self._evict_idle_conversations(keep=key)
        return seq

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
        seq = self._seq.get(key, self._evicted_seq_floor) + 1
        envelope = EventEnvelope(
            seq=seq,
            type=event_type,
            workspace_id=workspace_id,
            agent_id=agent_id,
            sub_agent_id=sub_agent_id,
            conversation_id=conversation_id,
            job_id=job_id,
            data=copy.deepcopy(dict(data or {})),
        )
        envelope.model_dump_json()

        if self._closed:
            return envelope

        allocated_seq = self.next_seq(workspace_id, conversation_id)
        if allocated_seq != seq:
            envelope = EventEnvelope(
                seq=allocated_seq,
                type=event_type,
                workspace_id=workspace_id,
                agent_id=agent_id,
                sub_agent_id=sub_agent_id,
                conversation_id=conversation_id,
                job_id=job_id,
                data=copy.deepcopy(dict(data or {})),
            )
            envelope.model_dump_json()

        if event_type is not EventType.MESSAGE_DELTA:
            history = self._history.get(key)
            if history is None:
                history = deque(maxlen=self._max_history)
                self._history[key] = history
            history.append(envelope)

        for queue in list(self._subscribers.get(key, ())):
            # Deltas may fill only half a queue, keeping room for the events that
            # follow. message.final carries the full text, so a reader behind on
            # deltas only misses chunks; one that cannot take other events is dropped.
            if event_type is EventType.MESSAGE_DELTA and queue.qsize() >= self._delta_room:
                continue
            try:
                queue.put_nowait(envelope)
            except asyncio.QueueFull:
                self._stop(queue)
                self._remove_subscriber(key, queue)
        return envelope

    async def subscribe(
        self,
        workspace_id: str,
        conversation_id: str,
        *,
        after_seq: int = 0,
        keepalive_seconds: float | None = None,
    ) -> AsyncIterator[EventEnvelope | None]:
        """Yield replayable events after a sequence, followed by live events."""
        if after_seq < 0:
            raise ValueError("after_seq must be non-negative")
        if keepalive_seconds is not None and keepalive_seconds <= 0:
            raise ValueError("keepalive_seconds must be > 0")
        if self._closed:
            return

        key = (workspace_id, conversation_id)
        after_seq = min(after_seq, self._seq.get(key, 0))
        queue: asyncio.Queue[EventEnvelope | None] = asyncio.Queue(maxsize=self._max_queue)
        self._subscribers.setdefault(key, set()).add(queue)
        last_sent_seq = after_seq
        try:
            for envelope in [e for e in self._history.get(key, ()) if e.seq > after_seq]:
                if self._closed:
                    return
                last_sent_seq = envelope.seq
                yield envelope

            while not self._closed:
                try:
                    envelope = await asyncio.wait_for(queue.get(), keepalive_seconds)
                except TimeoutError:
                    yield None
                    continue
                if envelope is None:
                    break
                if envelope.seq <= last_sent_seq:
                    continue
                last_sent_seq = envelope.seq
                yield envelope
        finally:
            self._remove_subscriber(key, queue)

    async def close(self) -> None:
        """Stop the bus and wake all active subscribers."""
        self._closed = True
        for queues in self._subscribers.values():
            for queue in queues:
                self._stop(queue)
