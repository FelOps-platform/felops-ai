"""Event envelope and type vocabulary

Every event emitted by the AI service is wrapped in an EventEnvelope.
The envelope carries workspace, agent, sub-agent, conversation and job
identity so downstream consumers (SSE clients, the backend webhook sink,
the /trace endpoint) can project events without additional lookups.

seq is monotonic per conversation and backs Last-Event-ID replay.
"""

from __future__ import annotations

import copy
import uuid
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from felops.domain.agent import DEFAULT_SUB_AGENT_ID
from felops.domain.workspace import to_wire_id


class EventType(StrEnum):
    """All event types emitted by the AI service.

    String values match the wire format exactly (dot-separated, lower-case).
    """

    PLAN_CREATED = "plan.created"
    RETRIEVAL_COMPLETED = "retrieval.completed"
    CONFIG_WARNING = "config.warning"
    TOOL_STARTED = "tool.started"
    TOOL_COMPLETED = "tool.completed"
    APPROVAL_REQUIRED = "approval.required"
    APPROVAL_RESOLVED = "approval.resolved"
    HANDOFF_REQUESTED = "handoff.requested"
    MESSAGE_DELTA = "message.delta"
    MESSAGE_FINAL = "message.final"
    USAGE_RECORDED = "usage.recorded"
    ERROR = "error"
    JOB_COMPLETED = "job.completed"
    INGESTION_STATUS = "ingestion.status"


class EventEnvelope(BaseModel, frozen=True):
    """Immutable envelope wrapping every event.

    Fields mirror the wire contract:
      {event_id, seq, ts, type, workspace_id, agent_id,
       sub_agent_id, conversation_id, job_id, data}

    seq is monotonic per conversation; the events table and SSE replay
    depend on its ordering guarantee.
    """

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    seq: int = Field(ge=0)
    ts: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    type: EventType
    workspace_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    sub_agent_id: str = Field(default=DEFAULT_SUB_AGENT_ID, min_length=1)
    conversation_id: str = ""
    job_id: str = ""
    data: dict[str, Any] = Field(default_factory=dict)


WEBHOOK_EVENT_TYPES: frozenset[EventType] = frozenset(
    {
        EventType.JOB_COMPLETED,
        EventType.APPROVAL_REQUIRED,
        EventType.INGESTION_STATUS,
        EventType.USAGE_RECORDED,
    }
)


def serialize_webhook_payload(envelope: EventEnvelope) -> dict[str, Any]:
    """Serialize a webhook envelope to the Contract §9 / Backend wire format.

    Numeric IDs are coerced to integers and absent conversation/job IDs are
    sent as ``null`` to match ``BackendConnector``'s wire format.
    """
    if envelope.type not in WEBHOOK_EVENT_TYPES:
        raise ValueError(f"Event type {envelope.type.value!r} is not a webhook event")

    data = copy.deepcopy(dict(envelope.data))
    for key in ("source_id", "agent_id"):
        value = data.get(key)
        if isinstance(value, str):
            data[key] = to_wire_id(value)

    conversation_id = (
        to_wire_id(envelope.conversation_id) if envelope.conversation_id.strip() else None
    )
    job_id = to_wire_id(envelope.job_id) if envelope.job_id.strip() else None
    return {
        "event_id": envelope.event_id,
        "seq": envelope.seq,
        "ts": envelope.model_dump(mode="json")["ts"],
        "type": envelope.type.value,
        "workspace_id": to_wire_id(envelope.workspace_id),
        "agent_id": to_wire_id(envelope.agent_id),
        "sub_agent_id": envelope.sub_agent_id,
        "conversation_id": conversation_id,
        "job_id": job_id,
        "data": data,
    }
