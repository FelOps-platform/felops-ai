"""Live event sink for services that report progress from inside a graph node (§7.2).

``Executor`` (and later services) emit ``(EventType, data)`` pairs through a plain
callable.  Inside a node run, this adapter forwards each pair to LangGraph's
``custom`` stream as a ``TraceEvent``.  ``MessageService`` publishes it on the
``EventBus``, adding the envelope identity (workspace, agent, sub-agent,
conversation, job).  The sink never touches the bus, so orchestrator layering holds.

Outside a graph run ``get_stream_writer()`` raises ``RuntimeError``; callers such as
``Executor`` already treat a failing sink as best-effort and log it.
"""

from __future__ import annotations

from typing import Any

from langgraph.config import get_stream_writer

from felops.domain.events import EventType
from felops.domain.state import TraceEvent


def emit_to_stream(event_type: EventType, data: dict[str, Any]) -> None:
    """Forward one tool or retrieval event to the ``custom`` stream; never ``message.final``."""
    get_stream_writer()(TraceEvent(event_type=event_type.value, data=data))
