"""Unit tests for the in-process EventBus."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest

from felops.domain.events import EventEnvelope, EventType
from felops.services.event_bus import EventBus


def _publish(
    bus: EventBus,
    event_type: EventType = EventType.MESSAGE_FINAL,
    *,
    workspace_id: str = "ws-1",
    conversation_id: str = "conv-1",
    data: dict[str, Any] | None = None,
):
    return bus.publish(
        event_type=event_type,
        workspace_id=workspace_id,
        agent_id="agent-1",
        conversation_id=conversation_id,
        job_id="job-1",
        data=data,
    )


async def _next_or_none(iterator):
    try:
        return await anext(iterator)
    except StopAsyncIteration:
        return None


async def _collect(gen: AsyncIterator[EventEnvelope | None]) -> list[EventEnvelope | None]:
    return [event async for event in gen]


def test_sequence_is_monotonic_per_workspace_and_conversation() -> None:
    bus = EventBus()

    assert _publish(bus).seq == 1
    assert _publish(bus).seq == 2
    assert _publish(bus, workspace_id="ws-2").seq == 1
    assert _publish(bus, conversation_id="conv-2").seq == 1
    assert _publish(bus).seq == 3


@pytest.mark.asyncio
async def test_subscribers_are_isolated_by_workspace_and_conversation() -> None:
    bus = EventBus()
    ws1_subscription = bus.subscribe("ws-1", "conv-1")
    ws2_subscription = bus.subscribe("ws-2", "conv-1")
    ws1_pending = asyncio.create_task(anext(ws1_subscription))
    ws2_pending = asyncio.create_task(anext(ws2_subscription))
    await asyncio.sleep(0)

    ws1_event = _publish(bus, workspace_id="ws-1")
    assert await ws1_pending == ws1_event
    assert not ws2_pending.done()

    ws2_event = _publish(bus, workspace_id="ws-2")
    assert await ws2_pending == ws2_event
    await ws1_subscription.aclose()
    await ws2_subscription.aclose()


@pytest.mark.asyncio
async def test_live_subscriber_receives_deltas_and_final_in_order() -> None:
    bus = EventBus()
    subscription = bus.subscribe("ws-1", "conv-1")

    first = asyncio.create_task(anext(subscription))
    await asyncio.sleep(0)
    delta = _publish(bus, EventType.MESSAGE_DELTA)
    assert await first == delta

    second = asyncio.create_task(anext(subscription))
    await asyncio.sleep(0)
    final = _publish(bus, EventType.MESSAGE_FINAL)
    assert await second == final
    await subscription.aclose()


@pytest.mark.asyncio
async def test_replay_returns_stored_events_after_sequence_not_deltas() -> None:
    bus = EventBus()
    _publish(bus, EventType.PLAN_CREATED)
    _publish(bus, EventType.MESSAGE_DELTA)
    expected = _publish(bus, EventType.MESSAGE_FINAL)
    _publish(bus, EventType.ERROR)

    subscription = bus.subscribe("ws-1", "conv-1", after_seq=2)
    replayed = [await anext(subscription), await anext(subscription)]

    assert [event.seq for event in replayed] == [expected.seq, expected.seq + 1]
    assert all(event.type is not EventType.MESSAGE_DELTA for event in replayed)
    await subscription.aclose()


@pytest.mark.asyncio
async def test_history_is_bounded_and_drops_oldest_events() -> None:
    bus = EventBus(max_history_per_conversation=2)
    _publish(bus, EventType.PLAN_CREATED)
    second = _publish(bus, EventType.MESSAGE_FINAL)
    third = _publish(bus, EventType.ERROR)

    subscription = bus.subscribe("ws-1", "conv-1")
    replayed = [await anext(subscription), await anext(subscription)]

    assert [event.seq for event in replayed] == [second.seq, third.seq]
    await subscription.aclose()


@pytest.mark.asyncio
async def test_exiting_subscriber_cleans_up_subscriber_queue() -> None:
    bus = EventBus()
    subscription = bus.subscribe("ws-1", "conv-1")
    pending = asyncio.create_task(_next_or_none(subscription))
    await asyncio.sleep(0)

    assert ("ws-1", "conv-1") in bus._subscribers

    event = _publish(bus)
    assert await pending == event
    await subscription.aclose()

    assert ("ws-1", "conv-1") not in bus._subscribers


@pytest.mark.asyncio
async def test_close_wakes_and_terminates_active_subscriber() -> None:
    bus = EventBus()
    subscription = bus.subscribe("ws-1", "conv-1")
    pending = asyncio.create_task(_next_or_none(subscription))
    await asyncio.sleep(0)

    await bus.close()

    assert await pending is None
    assert ("ws-1", "conv-1") not in bus._subscribers


@pytest.mark.asyncio
async def test_publish_during_history_replay_does_not_fail_iteration() -> None:
    bus = EventBus(max_history_per_conversation=2)
    first = _publish(bus, EventType.PLAN_CREATED)
    second = _publish(bus, EventType.MESSAGE_FINAL)

    subscription = bus.subscribe("ws-1", "conv-1")
    assert await anext(subscription) == first
    third = _publish(bus, EventType.ERROR)
    assert await anext(subscription) == second
    assert await anext(subscription) == third
    await subscription.aclose()


@pytest.mark.asyncio
async def test_slow_subscriber_is_evicted_when_its_queue_fills() -> None:
    bus = EventBus(max_subscriber_queue=2)
    task = asyncio.create_task(_collect(bus.subscribe("ws", "c")))
    await asyncio.sleep(0)

    for _ in range(5):
        _publish(bus, workspace_id="ws", conversation_id="c")

    await asyncio.wait_for(task, 1)
    assert bus._subscribers == {}
    _publish(bus, workspace_id="ws", conversation_id="c")


@pytest.mark.asyncio
async def test_subscriber_queue_is_bounded() -> None:
    bus = EventBus(max_subscriber_queue=2)
    task = asyncio.create_task(_collect(bus.subscribe("ws", "c")))
    await asyncio.sleep(0)

    assert next(iter(bus._subscribers[("ws", "c")])).maxsize == 2
    await bus.close()
    await asyncio.wait_for(task, 1)


@pytest.mark.asyncio
async def test_subscriber_receives_keepalive_tick() -> None:
    bus = EventBus()
    gen = bus.subscribe("ws", "c", keepalive_seconds=0.01)

    item = await asyncio.wait_for(anext(gen), 1)
    await gen.aclose()

    assert item is None


@pytest.mark.asyncio
async def test_stale_cursor_does_not_drop_live_events() -> None:
    bus = EventBus()
    subscription = bus.subscribe("ws", "c", after_seq=5000)
    task = asyncio.create_task(anext(subscription))
    await asyncio.sleep(0)

    event = _publish(bus, workspace_id="ws", conversation_id="c")
    assert await asyncio.wait_for(task, 1) == event
    await subscription.aclose()


def test_lru_evicts_oldest_idle_conversation() -> None:
    bus = EventBus(max_conversations=2)
    _publish(bus, workspace_id="ws", conversation_id="c1")
    _publish(bus, workspace_id="ws", conversation_id="c2")
    _publish(bus, workspace_id="ws", conversation_id="c3")

    assert ("ws", "c1") not in bus._seq
    assert ("ws", "c1") not in bus._history
    assert ("ws", "c2") in bus._seq
    assert ("ws", "c3") in bus._seq


@pytest.mark.asyncio
async def test_lru_protects_conversation_with_subscriber() -> None:
    bus = EventBus(max_conversations=2)
    _publish(bus, workspace_id="ws", conversation_id="c1")
    task = asyncio.create_task(_collect(bus.subscribe("ws", "c1")))
    await asyncio.sleep(0)

    _publish(bus, workspace_id="ws", conversation_id="c2")
    _publish(bus, workspace_id="ws", conversation_id="c3")

    assert ("ws", "c1") in bus._seq
    assert ("ws", "c2") not in bus._seq
    await bus.close()
    await asyncio.wait_for(task, 1)


@pytest.mark.asyncio
async def test_close_with_full_subscriber_queue_completes_consumer() -> None:
    bus = EventBus(max_subscriber_queue=1)
    task = asyncio.create_task(_collect(bus.subscribe("ws", "c")))
    await asyncio.sleep(0)
    _publish(bus, workspace_id="ws", conversation_id="c")

    await bus.close()
    await asyncio.wait_for(task, 1)


@pytest.mark.asyncio
async def test_subscribe_after_close_ends_without_registering() -> None:
    bus = EventBus()
    await bus.close()

    events = await _collect(bus.subscribe("ws", "c"))

    assert events == []
    assert bus._subscribers == {}


@pytest.mark.asyncio
async def test_close_during_replay_stops_and_cleans_up_subscriber() -> None:
    bus = EventBus()
    first_event = _publish(bus, EventType.PLAN_CREATED, workspace_id="ws", conversation_id="c")
    _publish(bus, EventType.MESSAGE_FINAL, workspace_id="ws", conversation_id="c")
    _publish(bus, EventType.ERROR, workspace_id="ws", conversation_id="c")
    gen = bus.subscribe("ws", "c")

    first = await asyncio.wait_for(anext(gen), 1)
    await bus.close()
    rest = await asyncio.wait_for(_collect(gen), 1)

    assert first == first_event
    assert rest == []
    assert bus._subscribers == {}


@pytest.mark.asyncio
async def test_publish_after_close_does_not_store_or_consume_sequence() -> None:
    bus = EventBus()
    await bus.close()

    envelope = _publish(bus)

    assert envelope.seq == 1
    assert bus._seq == {}


def test_unserializable_data_raises_before_storing_state() -> None:
    bus = EventBus()

    with pytest.raises(Exception):
        _publish(bus, data={"x": object()})

    assert bus._seq == {}
    assert bus._history == {}


def test_publish_deep_copies_data_before_storing_history() -> None:
    bus = EventBus()
    values = [1]
    _publish(bus, data={"a": values})

    values.append(2)

    assert bus._history[("ws-1", "conv-1")][0].data["a"] == [1]


@pytest.mark.asyncio
async def test_invalid_subscriber_limits_raise_value_error() -> None:
    with pytest.raises(ValueError):
        EventBus(max_subscriber_queue=0)
    with pytest.raises(ValueError):
        EventBus(max_conversations=0)
    with pytest.raises(ValueError):
        await anext(EventBus().subscribe("ws", "c", keepalive_seconds=0))


def test_forgotten_conversation_never_reuses_a_sequence() -> None:
    bus = EventBus(max_conversations=1)
    used = [_publish(bus).seq for _ in range(3)]
    _publish(bus, conversation_id="conv-2")

    assert _publish(bus).seq > max(used)
