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


class TestConversationMode:
    def test_values(self) -> None:
        assert ConversationMode.ACTIVE == "active"
        assert ConversationMode.ASSISTANCE_REQUESTED == "assistance_requested"
        assert ConversationMode.HUMAN_CONTROL == "human_control"
        assert ConversationMode.CLOSED == "closed"
        assert len(ConversationMode) == 4

    def test_manual_and_silent_mode_sets(self) -> None:
        assert MANUAL_CONVERSATION_MODES == frozenset(
            {
                ConversationMode.ACTIVE,
                ConversationMode.HUMAN_CONTROL,
                ConversationMode.CLOSED,
            }
        )
        assert SILENT_CONVERSATION_MODES == frozenset(
            {
                ConversationMode.HUMAN_CONTROL,
                ConversationMode.CLOSED,
            }
        )
        assert SILENT_CONVERSATION_MODES <= MANUAL_CONVERSATION_MODES
        assert ConversationMode.ASSISTANCE_REQUESTED not in MANUAL_CONVERSATION_MODES
        assert ConversationMode.ASSISTANCE_REQUESTED not in SILENT_CONVERSATION_MODES


class TestModeTransitions:
    def test_transition_matrix(self) -> None:
        active = ConversationMode.ACTIVE
        assistance = ConversationMode.ASSISTANCE_REQUESTED
        human = ConversationMode.HUMAN_CONTROL
        closed = ConversationMode.CLOSED
        assert ALLOWED_MODE_TRANSITIONS == {
            active: frozenset({active, assistance, human, closed}),
            assistance: frozenset({assistance, active, human, closed}),
            human: frozenset({human, active, closed}),
            closed: frozenset({closed, active, human}),
        }

    @pytest.mark.parametrize(
        ("current", "target"),
        [
            (ConversationMode.ACTIVE, ConversationMode.ACTIVE),
            (ConversationMode.ACTIVE, ConversationMode.ASSISTANCE_REQUESTED),
            (ConversationMode.ACTIVE, ConversationMode.HUMAN_CONTROL),
            (ConversationMode.ACTIVE, ConversationMode.CLOSED),
            (ConversationMode.ASSISTANCE_REQUESTED, ConversationMode.ASSISTANCE_REQUESTED),
            (ConversationMode.ASSISTANCE_REQUESTED, ConversationMode.ACTIVE),
            (ConversationMode.ASSISTANCE_REQUESTED, ConversationMode.HUMAN_CONTROL),
            (ConversationMode.ASSISTANCE_REQUESTED, ConversationMode.CLOSED),
            (ConversationMode.HUMAN_CONTROL, ConversationMode.HUMAN_CONTROL),
            (ConversationMode.HUMAN_CONTROL, ConversationMode.ACTIVE),
            (ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED),
            (ConversationMode.CLOSED, ConversationMode.CLOSED),
            (ConversationMode.CLOSED, ConversationMode.ACTIVE),
            (ConversationMode.CLOSED, ConversationMode.HUMAN_CONTROL),
        ],
    )
    def test_allowed_transitions(
        self, current: ConversationMode, target: ConversationMode
    ) -> None:
        assert validate_mode_transition(current, target) is True

    @pytest.mark.parametrize(
        ("current", "target"),
        [
            (ConversationMode.HUMAN_CONTROL, ConversationMode.ASSISTANCE_REQUESTED),
            (ConversationMode.CLOSED, ConversationMode.ASSISTANCE_REQUESTED),
        ],
    )
    def test_human_control_and_closed_cannot_regress_to_assistance_requested(
        self, current: ConversationMode, target: ConversationMode
    ) -> None:
        assert validate_mode_transition(current, target) is False

    def test_invalid_mode_transition_error_attributes(self) -> None:
        error = InvalidModeTransitionError(
            ConversationMode.HUMAN_CONTROL, ConversationMode.ASSISTANCE_REQUESTED
        )
        assert isinstance(error, ValueError)
        assert error.current is ConversationMode.HUMAN_CONTROL
        assert error.target is ConversationMode.ASSISTANCE_REQUESTED
        assert "human_control" in str(error)
        assert "assistance_requested" in str(error)


class TestInvalidSubAgentError:
    def test_is_value_error_and_keeps_value(self) -> None:
        error = InvalidSubAgentError("other_agent")
        assert isinstance(error, ValueError)
        assert error.active_sub_agent_id == "other_agent"
        assert "customer_support" in str(error)


class TestThread:
    def test_defaults(self) -> None:
        thread = Thread(workspace_id="ws-1", conversation_id="conv-1")
        assert thread.workspace_id == "ws-1"
        assert thread.conversation_id == "conv-1"
        assert thread.agent_id is None
        assert thread.active_sub_agent_id == DEFAULT_SUB_AGENT_ID
        assert thread.audience == "external"
        assert thread.mode is ConversationMode.ACTIVE
        assert thread.mode_updated_by is None
        assert thread.mode_updated_at is None
        assert thread.last_job_id is None
        assert thread.created_at is not None
        assert thread.updated_at is not None
        assert thread.thread_id == "ws-1:conv-1"

    def test_strips_identifiers(self) -> None:
        thread = Thread(
            workspace_id="  ws-1  ",
            conversation_id="  conv-1  ",
            agent_id="  agent-1  ",
        )
        assert thread.workspace_id == "ws-1"
        assert thread.conversation_id == "conv-1"
        assert thread.agent_id == "agent-1"
        assert thread.thread_id == "ws-1:conv-1"

    @pytest.mark.parametrize("workspace_id", ["", "   ", "ws:1", "  ws:1  "])
    def test_rejects_blank_or_colon_workspace_id(self, workspace_id: str) -> None:
        with pytest.raises(ValidationError):
            Thread(workspace_id=workspace_id, conversation_id="conv-1")

    @pytest.mark.parametrize("conversation_id", ["", "   ", "\t\n"])
    def test_rejects_blank_conversation_id(self, conversation_id: str) -> None:
        with pytest.raises(ValidationError):
            Thread(workspace_id="ws-1", conversation_id=conversation_id)

    @pytest.mark.parametrize("agent_id", ["", "   "])
    def test_rejects_blank_agent_id_when_provided(self, agent_id: str) -> None:
        with pytest.raises(ValidationError):
            Thread(workspace_id="ws-1", conversation_id="conv-1", agent_id=agent_id)

    @pytest.mark.parametrize("mode_updated_by", ["", "   ", "\t\n"])
    def test_rejects_blank_mode_updated_by_when_provided(
        self, mode_updated_by: str
    ) -> None:
        with pytest.raises(ValidationError):
            Thread(
                workspace_id="ws-1",
                conversation_id="conv-1",
                mode_updated_by=mode_updated_by,
            )

    @pytest.mark.parametrize("last_job_id", ["", "   ", "\t\n"])
    def test_rejects_blank_last_job_id_when_provided(self, last_job_id: str) -> None:
        with pytest.raises(ValidationError):
            Thread(
                workspace_id="ws-1",
                conversation_id="conv-1",
                last_job_id=last_job_id,
            )

    def test_strips_mode_updated_by_and_last_job_id(self) -> None:
        thread = Thread(
            workspace_id="ws-1",
            conversation_id="conv-1",
            mode_updated_by="  operator-1  ",
            last_job_id="  job-1  ",
        )
        assert thread.mode_updated_by == "operator-1"
        assert thread.last_job_id == "job-1"

    def test_active_sub_agent_pinned_in_v1(self) -> None:
        thread = Thread(
            workspace_id="ws-1",
            conversation_id="conv-1",
            active_sub_agent_id="  customer_support  ",
        )
        assert thread.active_sub_agent_id == DEFAULT_SUB_AGENT_ID
        with pytest.raises(ValidationError):
            Thread(
                workspace_id="ws-1",
                conversation_id="conv-1",
                active_sub_agent_id="other",
            )

    def test_audience_values(self) -> None:
        assert (
            Thread(workspace_id="ws-1", conversation_id="conv-1").audience == "external"
        )
        assert (
            Thread(
                workspace_id="ws-1", conversation_id="conv-1", audience="internal"
            ).audience
            == "internal"
        )
        with pytest.raises(ValidationError):
            Thread(workspace_id="ws-1", conversation_id="conv-1", audience="public")

    def test_mode_accepts_enum_and_wire_value(self) -> None:
        thread = Thread(
            workspace_id="ws-1",
            conversation_id="conv-1",
            mode=ConversationMode.HUMAN_CONTROL,
        )
        assert thread.mode is ConversationMode.HUMAN_CONTROL
        assert (
            Thread(workspace_id="ws-1", conversation_id="conv-1", mode="closed").mode
            is ConversationMode.CLOSED
        )
        with pytest.raises(ValidationError):
            Thread(workspace_id="ws-1", conversation_id="conv-1", mode="unknown")


def test_conversation_mode_registered_in_state_types() -> None:
    assert ConversationMode in STATE_TYPES
