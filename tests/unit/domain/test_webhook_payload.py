"""Unit tests for Contract §9 webhook payload serialization."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

from felops.domain.events import (
    WEBHOOK_EVENT_TYPES,
    EventEnvelope,
    EventType,
    serialize_webhook_payload,
)
from felops.domain.workspace import to_wire_id


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("3", 3),
        ("0", 0),
        ("001", "001"),
        ("-1", "-1"),
        ("abc", "abc"),
        (" 12 ", 12),
        ("١٢", "١٢"),
    ],
)
def test_to_wire_id_only_coerces_canonical_ascii_digits(raw: str, expected: Any) -> None:
    assert to_wire_id(raw) == expected


def test_webhook_event_types_match_contract_allow_list() -> None:
    assert WEBHOOK_EVENT_TYPES == {
        EventType.JOB_COMPLETED,
        EventType.APPROVAL_REQUIRED,
        EventType.INGESTION_STATUS,
        EventType.USAGE_RECORDED,
    }


def test_serialize_webhook_payload_coerces_ids_and_preserves_envelope_fields() -> None:
    ts = datetime(2026, 12, 17, 12, 0, 0, tzinfo=timezone.utc)
    data: dict[str, Any] = {
        "approval_id": "apr_501",
        "action": "send_invoice",
        "integration": "quickbooks",
        "params": {"customerId": "cus_123", "amount": 250},
        "params_hash": "sha256:abc",
        "effect_summary": "Invoice of 250",
        "expires_at": "2026-12-18T12:00:00Z",
    }
    envelope = EventEnvelope(
        event_id="evt-1",
        seq=7,
        ts=ts,
        type=EventType.APPROVAL_REQUIRED,
        workspace_id="3",
        agent_id="12",
        sub_agent_id="customer_support",
        conversation_id="456",
        job_id="9f5c2e1a-job",
        data=data,
    )

    payload = serialize_webhook_payload(envelope)

    assert payload == {
        "event_id": "evt-1",
        "seq": 7,
        "ts": "2026-12-17T12:00:00Z",
        "type": "approval.required",
        "workspace_id": 3,
        "agent_id": 12,
        "sub_agent_id": "customer_support",
        "conversation_id": 456,
        "job_id": "9f5c2e1a-job",
        "data": data,
    }
    assert payload["data"] is not data


@pytest.mark.parametrize("event_type", sorted(WEBHOOK_EVENT_TYPES, key=lambda t: t.value))
def test_serialize_webhook_payload_accepts_every_webhook_event_type(
    event_type: EventType,
) -> None:
    envelope = EventEnvelope(
        seq=0,
        type=event_type,
        workspace_id="ws-1",
        agent_id="agent-1",
        data={},
    )
    assert serialize_webhook_payload(envelope)["type"] == event_type.value


def test_serialize_webhook_payload_maps_blank_optional_ids_to_null() -> None:
    envelope = EventEnvelope(
        seq=0,
        type=EventType.INGESTION_STATUS,
        workspace_id="ws-1",
        agent_id="agent-1",
        conversation_id="",
        job_id="  ",
        data={"source_id": "101", "agent_id": "12", "status": "ready", "chunks": 3, "error": None},
    )

    payload = serialize_webhook_payload(envelope)

    assert payload["conversation_id"] is None
    assert payload["job_id"] is None
    assert payload["workspace_id"] == "ws-1"
    assert payload["agent_id"] == "agent-1"
    assert payload["data"] == {
        "source_id": 101,
        "agent_id": 12,
        "status": "ready",
        "chunks": 3,
        "error": None,
    }
    assert envelope.data["source_id"] == "101"
    assert envelope.data["agent_id"] == "12"


def test_serialize_webhook_payload_preserves_non_wire_data_fields() -> None:
    envelope = EventEnvelope(
        seq=1,
        type=EventType.JOB_COMPLETED,
        workspace_id="ws-1",
        agent_id="agent-1",
        data={"status": "failed", "error": "internal_error", "agent_id": "member-7"},
    )
    payload = serialize_webhook_payload(envelope)
    assert payload["data"] == {
        "status": "failed",
        "error": "internal_error",
        "agent_id": "member-7",
    }


def test_serialize_webhook_payload_rejects_non_webhook_event_types() -> None:
    envelope = EventEnvelope(
        seq=1,
        type=EventType.MESSAGE_FINAL,
        workspace_id="ws-1",
        agent_id="agent-1",
        data={"message_id": "m1", "text": "hi", "citations": []},
    )
    with pytest.raises(ValueError, match="not a webhook event"):
        serialize_webhook_payload(envelope)


def test_to_wire_id_and_serialize_webhook_payload_preserve_overlong_numeric_strings() -> None:
    huge_id = "9" * 5000
    assert to_wire_id(huge_id) == huge_id

    envelope = EventEnvelope(
        seq=1,
        type=EventType.INGESTION_STATUS,
        workspace_id=huge_id,
        agent_id=huge_id,
        conversation_id=huge_id,
        job_id=huge_id,
        data={
            "source_id": huge_id,
            "agent_id": huge_id,
            "status": "ready",
            "chunks": 1,
            "error": None,
        },
    )

    payload = serialize_webhook_payload(envelope)

    assert payload["workspace_id"] == huge_id
    assert payload["agent_id"] == huge_id
    assert payload["conversation_id"] == huge_id
    assert payload["job_id"] == huge_id
    assert payload["data"]["source_id"] == huge_id
    assert payload["data"]["agent_id"] == huge_id
