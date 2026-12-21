"""Unit tests for felops.domain.conversation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from felops.domain.agent import DEFAULT_SUB_AGENT_ID
from felops.domain.conversation import (
    ALLOWED_MODE_TRANSITIONS,
    MANUAL_CONVERSATION_MODES,
    SILENT_CONVERSATION_MODES,
    ConversationMode,
    InvalidModeTransitionError,
    InvalidSubAgentError,
    Thread,
    validate_mode_transition,
)
from felops.domain.state import STATE_TYPES


def test_modes_and_transition_matrix() -> None:
    a, asr, h, c = (
        ConversationMode.ACTIVE,
        ConversationMode.ASSISTANCE_REQUESTED,
        ConversationMode.HUMAN_CONTROL,
        ConversationMode.CLOSED,
    )
    assert [m.value for m in ConversationMode] == [
        "active",
        "assistance_requested",
        "human_control",
        "closed",
    ]
    assert MANUAL_CONVERSATION_MODES == frozenset({a, h, c})
    assert SILENT_CONVERSATION_MODES == frozenset({h, c})
    assert SILENT_CONVERSATION_MODES <= MANUAL_CONVERSATION_MODES
    expected = {
        a: frozenset({a, asr, h, c}),
        asr: frozenset({asr, a, h, c}),
        h: frozenset({h, c}),
        c: frozenset({c}),
    }
    assert ALLOWED_MODE_TRANSITIONS == expected
    for cur in ConversationMode:
        for tgt in ConversationMode:
            assert validate_mode_transition(cur, tgt) is (tgt in expected[cur])
    assert ConversationMode in STATE_TYPES


def test_domain_errors() -> None:
    err = InvalidModeTransitionError(
        ConversationMode.HUMAN_CONTROL, ConversationMode.ASSISTANCE_REQUESTED
    )
    assert isinstance(err, ValueError)
    assert (err.current, err.target) == (
        ConversationMode.HUMAN_CONTROL,
        ConversationMode.ASSISTANCE_REQUESTED,
    )
    assert "human_control" in str(err) and "assistance_requested" in str(err)
    sub_err = InvalidSubAgentError("other_agent")
    assert isinstance(sub_err, ValueError) and sub_err.active_sub_agent_id == "other_agent"
    assert DEFAULT_SUB_AGENT_ID in str(sub_err)


def test_thread_defaults_stripping_and_validators() -> None:
    t = Thread(workspace_id="ws-1", conversation_id="conv-1")
    assert (t.agent_id, t.active_sub_agent_id, t.audience, t.mode) == (
        None,
        DEFAULT_SUB_AGENT_ID,
        "external",
        ConversationMode.ACTIVE,
    )
    assert (t.mode_updated_by, t.mode_updated_at, t.last_job_id, t.thread_id) == (
        None,
        None,
        None,
        "ws-1:conv-1",
    )
    assert t.created_at is not None and t.updated_at is not None

    stripped = Thread(
        workspace_id="  ws-1  ",
        conversation_id="  conv-1  ",
        agent_id="  agent-1  ",
        active_sub_agent_id="  customer_support  ",
        mode_updated_by="  op-1  ",
        last_job_id="  job-1  ",
        audience="internal",
        mode="closed",
    )
    assert (stripped.workspace_id, stripped.conversation_id, stripped.agent_id) == (
        "ws-1",
        "conv-1",
        "agent-1",
    )
    assert (stripped.active_sub_agent_id, stripped.mode_updated_by, stripped.last_job_id) == (
        DEFAULT_SUB_AGENT_ID,
        "op-1",
        "job-1",
    )
    assert (stripped.audience, stripped.mode) == ("internal", ConversationMode.CLOSED)

    bad_kwargs = (
        [{"workspace_id": v, "conversation_id": "c"} for v in ("", "   ", "ws:1", " ws:1 ")]
        + [{"workspace_id": "w", "conversation_id": v} for v in ("", "   ", "\t\n")]
        + [{"workspace_id": "w", "conversation_id": "c", "agent_id": v} for v in ("", "   ")]
        + [
            {"workspace_id": "w", "conversation_id": "c", "mode_updated_by": v}
            for v in ("", "   ", "\t\n")
        ]
        + [
            {"workspace_id": "w", "conversation_id": "c", "last_job_id": v}
            for v in ("", "   ", "\t\n")
        ]
        + [
            {"workspace_id": "w", "conversation_id": "c", "active_sub_agent_id": "other"},
            {"workspace_id": "w", "conversation_id": "c", "audience": "public"},
            {"workspace_id": "w", "conversation_id": "c", "mode": "unknown"},
        ]
    )
    for kwargs in bad_kwargs:
        with pytest.raises(ValidationError):
            Thread(**kwargs)
