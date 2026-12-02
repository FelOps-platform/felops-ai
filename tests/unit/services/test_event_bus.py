"""Unit tests for the in-process EventBus."""

from __future__ import annotations

import asyncio

import pytest

from felops.domain.events import EventType
from felops.services.event_bus import EventBus


def _publish(
    bus: EventBus,
    event_type: EventType = EventType.MESSAGE_FINAL,
    *,
    workspace_id: str = "ws-1",
    conversation_id: str = "conv-1",
):
    return bus.publish(
        event_type=event_type,
        workspace_id=workspace_id,
        agent_id="agent-1",
        conversation_id=conversation_id,
        job_id="job-1",
    )


async def _next_or_none(iterator):
    try:
        return await anext(iterator)
    except StopAsyncIteration:
        return None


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
