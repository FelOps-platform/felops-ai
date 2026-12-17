"""Live event sink for services that report progress from inside a graph node (§7.2).

``Executor`` (and later services) emit ``(EventType, data)`` pairs through a plain
callable.  Inside a node run, this adapter forwards each pair to LangGraph's
``custom`` stream as a ``TraceEvent``.  ``MessageService`` publishes it on the
``EventBus``, adding the envelope identity (workspace, agent, sub-agent,
conversation, job).  The sink never touches the bus, so orchestrator layering holds.

``orchestrator/nodes/executor.py`` wires ``emit_to_stream`` per call; Graph v2
callers should not also pass ``emit_to_stream`` to ``ExecutorOptions.emit``, or
each ``tool.*`` event would be emitted twice.

Outside a LangGraph runnable context ``get_stream_writer()`` raises
``RuntimeError``; ``emit_to_stream`` treats that as a safe no-op so direct node
unit calls work without stream scaffolding.
"""

from __future__ import annotations

from typing import Any

from langgraph.config import get_stream_writer

from felops.domain.events import EventType
from felops.domain.state import TraceEvent

_FORBIDDEN_STREAM_EVENTS = frozenset({EventType.MESSAGE_FINAL, EventType.MESSAGE_DELTA})


def emit_to_stream(event_type: EventType, data: dict[str, Any]) -> None:
    """Forward one non-message event to the ``custom`` stream."""
    if event_type in _FORBIDDEN_STREAM_EVENTS:
        raise ValueError(
            f"emit_to_stream forbids {event_type.value}; "
            "message events belong to responder/delta streaming"
        )
    try:
        writer = get_stream_writer()
    except RuntimeError:
        return
    writer(TraceEvent(event_type=event_type.value, data=dict(data)))
