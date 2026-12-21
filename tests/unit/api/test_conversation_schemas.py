"""Unit tests for manual conversation mode request and response schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import get_args

import pytest
from pydantic import ValidationError

from felops.api.schemas.conversations import (
    ManualConversationMode,
    SetConversationModeRequest,
    SetConversationModeResponse,
)
from felops.domain.conversation import MANUAL_CONVERSATION_MODES, ConversationMode


def test_manual_conversation_mode_matches_domain_modes() -> None:
    assert set(get_args(ManualConversationMode)) == {
        mode.value for mode in MANUAL_CONVERSATION_MODES
    }


@pytest.mark.parametrize(
    ("payload", "expected_actor"),
    [
        ({"mode": "active"}, None),
        ({"mode": "human_control"}, None),
        ({"mode": "closed"}, None),
        ({"mode": "human_control", "actor": None}, None),
        ({"mode": "human_control", "actor": "  omar_farouk  "}, "omar_farouk"),
        ({"mode": "closed", "actor": 42}, "42"),
        ({"mode": "closed", "actor": "a" * 255}, "a" * 255),
    ],
)
def test_set_conversation_mode_request_accepts_valid_payloads(
    payload: dict[str, object], expected_actor: str | None
) -> None:
    request = SetConversationModeRequest.model_validate(payload)

    assert request.actor == expected_actor


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"mode": "assistance_requested"},
        {"mode": "unknown"},
        {"mode": ""},
        {"mode": "active", "actor": ""},
        {"mode": "active", "actor": "   "},
        {"mode": "active", "actor": "omar\x00"},
        {"mode": "active", "actor": "omar\nfarouk"},
        {"mode": "active", "actor": "omar\rfarouk"},
        {"mode": "active", "actor": True},
        {"mode": "active", "actor": False},
        {"mode": "active", "actor": 1.5},
        {"mode": "active", "actor": ["x"]},
        {"mode": "active", "actor": {"id": "x"}},
        {"mode": "active", "actor": "a" * 256},
        {"mode": "active", "actor": 10**255},
        {"mode": "human_control", "actor_id": "omar"},
        {"mode": "active", "updated_by": "x"},
    ],
)
def test_set_conversation_mode_request_rejects_invalid_payloads(
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        SetConversationModeRequest.model_validate(payload)


def test_set_conversation_mode_response_serializes_optional_fields_as_none() -> None:
    response = SetConversationModeResponse(
        conversation_id="conversation-1",
        mode=ConversationMode.ACTIVE,
    )

    assert response.model_dump(mode="json") == {
        "conversation_id": "conversation-1",
        "mode": "active",
        "mode_updated_by": None,
        "mode_updated_at": None,
    }


def test_set_conversation_mode_response_serializes_populated_fields() -> None:
    updated_at = datetime(2026, 12, 20, 12, 34, 56, tzinfo=timezone.utc)
    response = SetConversationModeResponse(
        conversation_id="conversation-1",
        mode=ConversationMode.HUMAN_CONTROL,
        mode_updated_by="omar_farouk",
        mode_updated_at=updated_at,
    )

    assert response.model_dump(mode="json") == {
        "conversation_id": "conversation-1",
        "mode": "human_control",
        "mode_updated_by": "omar_farouk",
        "mode_updated_at": "2026-12-20T12:34:56Z",
    }
