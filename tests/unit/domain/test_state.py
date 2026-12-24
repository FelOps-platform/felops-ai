"""Unit tests for felops.domain.state  AgentState and all value objects."""

import copy
import operator

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.message import add_messages
from pydantic import ValidationError

from felops.domain.agent import HandoffReason
from felops.domain.guardrails import (
    GuardrailAction,
    GuardrailCategory,
    GuardrailResult,
    GuardrailStage,
    GuardrailViolation,
)
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.state import (
    STATE_TYPES,
    AgentConfig,
    AgentInstructions,
    AgentState,
    AgentToolConfig,
    Approval,
    ApprovalStatus,
    Plan,
    PlanStep,
    StrictAgentConfig,
    ToolCall,
    TraceEvent,
)

# PlanStep


class TestPlanStep:
    def test_creation_with_required_field(self):
        step = PlanStep(description="Look up order")
        assert step.description == "Look up order"
        assert step.tool_id is None
        assert step.depends_on == []
        assert step.status == "pending"

    def test_step_id_auto_generated(self):
        a = PlanStep(description="a")
        b = PlanStep(description="b")
        assert a.step_id != b.step_id

    def test_explicit_tool_id(self):
        step = PlanStep(description="lookup", tool_id="shopify_lookup")
        assert step.tool_id == "shopify_lookup"

    def test_valid_statuses(self):
        for status in ("pending", "running", "done", "failed"):
            step = PlanStep(description="x", status=status)  # type: ignore[arg-type]
            assert step.status == status

    def test_invalid_status_rejected(self):
        with pytest.raises(ValidationError):
            PlanStep(description="x", status="cancelled")  # type: ignore[arg-type]

    def test_frozen(self):
        step = PlanStep(description="x")
        with pytest.raises(ValidationError):
            step.status = "done"  # type: ignore[misc]


# Plan


class TestPlan:
    def test_defaults(self):
        plan = Plan()
        assert plan.steps == []
        assert plan.cursor == 0

    def test_mutable_cursor(self):
        plan = Plan()
        plan.cursor = 1
        assert plan.cursor == 1

    def test_with_steps(self):
        s1 = PlanStep(description="step 1")
        s2 = PlanStep(description="step 2")
        plan = Plan(steps=[s1, s2])
        assert len(plan.steps) == 2


# ToolCall


class TestToolCall:
    def test_defaults(self):
        tc = ToolCall(tool_id="tool-1", tool_name="shopify_lookup", idem_key="idem-1")
        assert tc.tool_id == "tool-1"
        assert tc.tool_name == "shopify_lookup"
        assert tc.arguments == {}
        assert tc.params_hash is None
        assert tc.idem_key == "idem-1"
        assert tc.outcome is None

    def test_call_id_auto_generated(self):
        a = ToolCall(tool_id="a", tool_name="t", idem_key="idem-a")
        b = ToolCall(tool_id="a", tool_name="t", idem_key="idem-b")
        assert a.call_id != b.call_id

    def test_idem_key_is_required(self):
        with pytest.raises(ValidationError):
            ToolCall(tool_id="tool-1", tool_name="shopify_lookup")  # type: ignore[call-arg]

    def test_idem_key_rejects_none(self):
        with pytest.raises(ValidationError):
            ToolCall(tool_id="tool-1", tool_name="shopify_lookup", idem_key=None)  # type: ignore[arg-type]

    @pytest.mark.parametrize("key", ["", "   ", "\t\n"])
    def test_blank_idem_key_rejected(self, key):
        with pytest.raises(ValidationError):
            ToolCall(tool_id="tool", idem_key=key)

    def test_empty_tool_id_rejected(self):
        with pytest.raises(ValidationError):
            ToolCall(tool_id="", idem_key="key")

    def test_no_side_effect_class_field(self):
        assert "side_effect_class" not in ToolCall.model_fields

    def test_tool_call_supports_tool_id_and_connector_id(self):
        tc = ToolCall(
            tool_id="vondera__get_product",
            connector_id="vondera",
            arguments={"productId": "prod_123"},
            idem_key="idem-123",
        )
        assert tc.tool_id == "vondera__get_product"
        assert tc.connector_id == "vondera"
        assert tc.arguments == {"productId": "prod_123"}
        assert tc.idem_key == "idem-123"

    def test_mutable(self):
        tc = ToolCall(tool_id="a", tool_name="t", idem_key="idem-1")
        tc.outcome = {"status": "ok"}
        assert tc.outcome == {"status": "ok"}

    def test_state_types_allowlist(self):
        assert ToolCall in STATE_TYPES
        assert RetrievedChunk in STATE_TYPES
        assert len(STATE_TYPES) == 20
        assert all(
            guardrail_type in STATE_TYPES
            for guardrail_type in (
                GuardrailViolation,
                GuardrailResult,
                GuardrailAction,
                GuardrailStage,
                GuardrailCategory,
            )
        )
        assert all(t.__name__ != "SideEffectClass" for t in STATE_TYPES)


# ApprovalStatus


class TestApprovalStatus:
    def test_all_values(self):
        assert ApprovalStatus.PENDING == "pending"
        assert ApprovalStatus.APPROVED == "approved"
        assert ApprovalStatus.REJECTED == "rejected"
        assert ApprovalStatus.EXPIRED == "expired"

    def test_member_count(self):
        assert len(ApprovalStatus) == 4


# Approval


class TestApproval:
    def test_defaults(self):
        ap = Approval(call_id="c-1", tool_id="tool-1", params_hash="hash-abc")
        assert ap.status == ApprovalStatus.PENDING
        assert ap.tool_id == "tool-1"
        assert ap.action == ""
        assert ap.integration == ""
        assert ap.params == {}
        assert ap.effect_summary == ""
        assert ap.expires_at is None
        assert ap.approver_id is None

    def test_params_snapshot_stored(self):
        """Params snapshot is persisted for UI and approval.required event."""
        snapshot = {"invoice_id": "INV-101", "amount": 250.0}
        ap = Approval(
            call_id="c-1",
            tool_id="tool-1",
            action="Send invoice",
            integration="QuickBooks",
            params=snapshot,
            params_hash="hash-abc",
            effect_summary="Send invoice INV-101 for $250.00",
        )
        assert ap.params == snapshot
        assert ap.action == "Send invoice"
        assert ap.integration == "QuickBooks"
        assert ap.effect_summary == "Send invoice INV-101 for $250.00"

    def test_approval_id_auto_generated(self):
        a = Approval(call_id="c-1", tool_id="a", params_hash="h")
        b = Approval(call_id="c-1", tool_id="a", params_hash="h")
        assert a.approval_id != b.approval_id

    def test_params_deeply_immutable_and_status_mutable(self):
        source = {"x": {"items": [1, 2]}}
        ap = Approval(call_id="c", tool_id="a", params_hash="h", params=source)
        source["x"]["items"].append(3)
        assert ap.params["x"]["items"] == [1, 2]
        with pytest.raises(TypeError):
            ap.params["new"] = 1
        with pytest.raises(TypeError):
            ap.params["x"]["items"].append(3)
        with pytest.raises(ValidationError):
            ap.params = {}
        ap.status = ApprovalStatus.APPROVED
        ap.approver_id = "user"

    @pytest.mark.parametrize("field", ["call_id", "tool_id", "params_hash"])
    def test_empty_required_ids_rejected(self, field):
        values = dict(call_id="c", tool_id="a", params_hash="h")
        values[field] = ""
        with pytest.raises(ValidationError):
            Approval(**values)

    def test_mutable_status(self):
        ap = Approval(call_id="c-1", tool_id="a", params_hash="h")
        ap.status = ApprovalStatus.APPROVED
        ap.approver_id = "user-42"
        assert ap.status == ApprovalStatus.APPROVED
        assert ap.approver_id == "user-42"

    def test_params_serialization_deepcopy_and_strict_msgpack_roundtrip(self, monkeypatch):
        import langgraph.checkpoint.serde._msgpack as _msgpack
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        ap = Approval(call_id="c", tool_id="t", params_hash="h", params={"nested": [{"x": 1}]})
        assert isinstance(ap.model_dump()["params"], dict)
        assert Approval.model_validate_json(ap.model_dump_json()) == ap
        duplicate = copy.deepcopy(ap)
        with pytest.raises(TypeError):
            duplicate.params["nested"].append(2)

        monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
        monkeypatch.setattr(_msgpack, "STRICT_MSGPACK_ENABLED", True)
        serde = JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)
        restored = serde.loads_typed(serde.dumps_typed(ap))
        assert isinstance(restored, Approval)
        with pytest.raises(TypeError):
            restored.params["nested"][0]["x"] = 2


class TestRetrievedChunk:
    def test_strict_msgpack_serializer_roundtrip(self, monkeypatch):
        import langgraph.checkpoint.serde._msgpack as _msgpack
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        chunk = RetrievedChunk(
            chunk_id="chunk-42",
            source_id="source-7",
            content="Résumé des résultats — 東京のデータ",
            score=0.73,
            metadata={"tags": ["résumé", "東京"], "details": {"page": 4, "kind": "paragraph"}},
        )

        monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
        monkeypatch.setattr(_msgpack, "STRICT_MSGPACK_ENABLED", True)
        assert RetrievedChunk in STATE_TYPES
        serde = JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)
        restored = serde.loads_typed(serde.dumps_typed(chunk))

        assert isinstance(restored, RetrievedChunk)
        assert restored == chunk


# TraceEvent


class TestTraceEvent:
    def test_creation(self):
        te = TraceEvent(event_type="tool.started", data={"call_id": "c-1"})
        assert te.event_type == "tool.started"
        assert te.data["call_id"] == "c-1"

    def test_timestamp_auto_set(self):
        te = TraceEvent(event_type="x")
        assert te.timestamp is not None

    def test_frozen(self):
        te = TraceEvent(event_type="x")
        with pytest.raises(ValidationError):
            te.event_type = "y"  # type: ignore[misc]

    def test_operator_add_reducer(self):
        """execution_trace uses operator.add  plain list concatenation."""
        existing = [TraceEvent(event_type="a")]
        new = [TraceEvent(event_type="b")]
        result = operator.add(existing, new)
        assert len(result) == 2
        assert result[0].event_type == "a"
        assert result[1].event_type == "b"


# AgentConfig


class TestAgentConfig:
    def test_tool_id_must_be_nonempty(self):
        with pytest.raises(ValidationError):
            AgentToolConfig(tool_id="")

    def test_defaults(self):
        cfg = AgentConfig()
        assert cfg.name == ""
        assert cfg.description is None
        assert cfg.instructions.role == ""
        assert cfg.tools == []
        assert cfg.sub_agents == ["customer_support"]

    def test_custom_values(self):
        cfg = AgentConfig(
            name="Customer Experience",
            description="Support agent",
            instructions=AgentInstructions(
                role="Help customers",
                language_constraints="No refunds without approval",
                response_format="Concise",
            ),
            tools=[
                AgentToolConfig(tool_id="get_order", requires_approval=False),
                AgentToolConfig(tool_id="refund_order", requires_approval=True),
            ],
            sub_agents=["customer_support"],
        )
        assert cfg.name == "Customer Experience"
        assert len(cfg.tools) == 2
        assert cfg.tools[1].requires_approval is True
        assert cfg.instructions.role == "Help customers"


# AgentState


class TestAgentState:
    def test_minimal_creation(self):
        state = AgentState(workspace_id="ws-1", agent_id="ag-1")
        assert state.workspace_id == "ws-1"
        assert state.agent_id == "ag-1"

    def test_locale_defaults_to_english_and_accepts_api_locale_values(self):
        assert AgentState(workspace_id="ws-1", agent_id="ag-1").locale == "en"
        assert AgentState(workspace_id="ws-1", agent_id="ag-1", locale="ar").locale == "ar"
        assert (
            AgentState(workspace_id="ws-1", agent_id="ag-1", locale="ar-EG").locale
            == "ar-EG"
        )
        assert (
            AgentState(workspace_id="ws-1", agent_id="ag-1", locale="fr-CA").locale
            == "fr-CA"
        )

    def test_locale_rejects_blank_values_like_the_api_schema(self):
        with pytest.raises(ValidationError):
            AgentState(workspace_id="ws-1", agent_id="ag-1", locale="  ")

    def test_v1_defaults(self):
        state = AgentState(workspace_id="ws-1", agent_id="ag-1")
        assert state.sub_agent_id == "customer_support"
        assert state.audience == "external"
        assert state.channel == ""
        assert state.conversation_id == ""
        assert state.agent_config is None

    def test_empty_collections_by_default(self):
        state = AgentState(workspace_id="ws-1", agent_id="ag-1")
        assert state.messages == []
        assert state.retrieved_context == []
        assert state.tool_calls == []
        assert state.pending_approvals == []
        assert state.execution_trace == []

    def test_none_fields_by_default(self):
        state = AgentState(workspace_id="ws-1", agent_id="ag-1")
        assert state.plan is None
        assert state.handoff is None

    def test_confidence_default(self):
        state = AgentState(workspace_id="ws-1", agent_id="ag-1")
        assert state.confidence == 0.0

    def test_p1_channel_defaults(self):
        state = AgentState(workspace_id="ws-1", agent_id="ag-1")
        assert state.route is None
        assert state.conversation_mode == "active"
        assert state.guardrails_blocked is False
        assert state.draft_answer is None
        assert state.citations == []

    def test_p1_channels_accept_values(self):
        state = AgentState(
            workspace_id="ws-1",
            agent_id="ag-1",
            route="question",
            conversation_mode="assistance_requested",
            guardrails_blocked=True,
            draft_answer="Grounded answer",
            citations=[{"source_id": "src-1", "source_name": "FAQ", "chunk_id": "c-1"}],
        )
        assert state.route == "question"
        assert state.conversation_mode == "assistance_requested"
        assert state.guardrails_blocked is True
        assert state.draft_answer == "Grounded answer"
        assert state.citations == [
            {"source_id": "src-1", "source_name": "FAQ", "chunk_id": "c-1"}
        ]

    @pytest.mark.parametrize(
        "route", ["question", "task", "greeting", "human_control", None]
    )
    def test_valid_routes_accepted(self, route):
        state = AgentState(workspace_id="ws-1", agent_id="ag-1", route=route)
        assert state.route == route

    def test_invalid_route_rejected(self):
        with pytest.raises(ValidationError):
            AgentState(workspace_id="ws-1", agent_id="ag-1", route="chit_chat")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "mode", ["active", "assistance_requested", "human_control", "closed"]
    )
    def test_valid_conversation_modes_accepted(self, mode):
        state = AgentState(workspace_id="ws-1", agent_id="ag-1", conversation_mode=mode)
        assert state.conversation_mode == mode

    def test_invalid_conversation_mode_rejected(self):
        with pytest.raises(ValidationError):
            AgentState(
                workspace_id="ws-1",
                agent_id="ag-1",
                conversation_mode="ai",  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("confidence", [0.0, 0.5, 1.0])
    def test_confidence_within_bounds_accepted(self, confidence):
        state = AgentState(workspace_id="ws-1", agent_id="ag-1", confidence=confidence)
        assert state.confidence == confidence

    @pytest.mark.parametrize("confidence", [-0.01, 1.01, 2.0])
    def test_confidence_out_of_bounds_rejected(self, confidence):
        with pytest.raises(ValidationError):
            AgentState(workspace_id="ws-1", agent_id="ag-1", confidence=confidence)

    def test_p1_fields_strict_msgpack_roundtrip(self, monkeypatch):
        import langgraph.checkpoint.serde._msgpack as _msgpack
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        state = AgentState(
            workspace_id="ws-1",
            agent_id="ag-1",
            conversation_id="conv-1",
            messages=[HumanMessage(content="Where is my order?", id="msg-1")],
            retrieved_context=[
                RetrievedChunk(
                    chunk_id="c-1",
                    source_id="src-1",
                    content="Orders ship in 2 days.",
                    score=0.9,
                    metadata={"source_name": "Shipping FAQ", "chunk_index": 0},
                )
            ],
            route="question",
            conversation_mode="active",
            guardrails_blocked=False,
            draft_answer="Orders ship in 2 days.",
            citations=[
                {"source_id": "src-1", "source_name": "Shipping FAQ", "chunk_id": "c-1"}
            ],
            confidence=0.87,
            handoff=HandoffReason.LOW_CONFIDENCE,
        )

        monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
        monkeypatch.setattr(_msgpack, "STRICT_MSGPACK_ENABLED", True)
        serde = JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)

        # Checkpoints persist channel values, not the AgentState object itself,
        # so round-trip the fields as LangGraph would see them.
        payload = {
            "messages": state.messages,
            "retrieved_context": state.retrieved_context,
            "route": state.route,
            "conversation_mode": state.conversation_mode,
            "guardrails_blocked": state.guardrails_blocked,
            "draft_answer": state.draft_answer,
            "citations": state.citations,
            "confidence": state.confidence,
            "handoff": state.handoff,
        }
        restored = serde.loads_typed(serde.dumps_typed(payload))

        assert restored["route"] == "question"
        assert restored["conversation_mode"] == "active"
        assert restored["guardrails_blocked"] is False
        assert restored["draft_answer"] == "Orders ship in 2 days."
        assert restored["citations"] == [
            {"source_id": "src-1", "source_name": "Shipping FAQ", "chunk_id": "c-1"}
        ]
        assert restored["confidence"] == 0.87
        assert restored["handoff"] == HandoffReason.LOW_CONFIDENCE
        assert isinstance(restored["retrieved_context"][0], RetrievedChunk)
        assert restored["retrieved_context"][0].metadata == {
            "source_name": "Shipping FAQ",
            "chunk_index": 0,
        }
        assert restored["messages"][0].content == "Where is my order?"

    def test_messages_accepts_base_messages(self):
        state = AgentState(workspace_id="ws-1", agent_id="ag-1")
        state.messages = [HumanMessage(content="hello")]
        assert len(state.messages) == 1
        assert state.messages[0].content == "hello"

    def test_add_messages_reducer_merges_and_deduplicates(self):
        """LangGraph add_messages appends distinct messages and updates same-id messages."""
        m1 = HumanMessage(content="first", id="msg-1")
        m2 = AIMessage(content="second", id="msg-2")
        merged = add_messages([m1], [m2])
        assert len(merged) == 2
        assert merged[0].content == "first"
        assert merged[1].content == "second"

        # Updating msg-1 in place
        m1_updated = HumanMessage(content="updated first", id="msg-1")
        updated = add_messages(merged, [m1_updated])
        assert len(updated) == 2
        assert updated[0].content == "updated first"
        assert updated[1].content == "second"

    def test_messages_with_human_and_ai(self):
        human = HumanMessage(content="Where is my order?")
        ai = AIMessage(content="Let me check.")
        state = AgentState(
            workspace_id="ws-1",
            agent_id="ag-1",
            messages=[human, ai],
        )
        assert len(state.messages) == 2
        assert state.messages[0].content == "Where is my order?"
        assert state.messages[1].content == "Let me check."

    def test_handoff_reason_accepted(self):
        state = AgentState(
            workspace_id="ws-1",
            agent_id="ag-1",
            handoff=HandoffReason.LOW_CONFIDENCE,
        )
        assert state.handoff == HandoffReason.LOW_CONFIDENCE

    def test_invalid_audience_rejected(self):
        with pytest.raises(ValidationError):
            AgentState(workspace_id="ws-1", agent_id="ag-1", audience="public")  # type: ignore[arg-type]

    def test_full_state_serialization(self):
        state = AgentState(
            workspace_id="ws-1",
            agent_id="ag-1",
            conversation_id="conv-1",
            messages=[HumanMessage(content="hi")],
        )
        d = state.model_dump()
        assert d["workspace_id"] == "ws-1"
        assert d["agent_id"] == "ag-1"
        assert d["sub_agent_id"] == "customer_support"
        assert isinstance(d["messages"], list)

    def test_plan_can_be_set(self):
        plan = Plan(steps=[PlanStep(description="step 1")])
        state = AgentState(workspace_id="ws-1", agent_id="ag-1", plan=plan)
        assert state.plan is not None
        assert len(state.plan.steps) == 1

    def test_agent_config_can_be_set(self):
        cfg = AgentConfig(name="Support")
        state = AgentState(workspace_id="ws-1", agent_id="ag-1", agent_config=cfg)
        assert state.agent_config is not None
        assert state.agent_config.name == "Support"


class TestStrictAgentConfig:
    def test_required_contract_fields_and_conversion(self):
        payload = {
            "name": "Support",
            "instructions": {
                "role": "help",
                "language_constraints": "English",
                "response_format": "text",
            },
            "tools": [{"tool_id": "lookup", "requires_approval": False}],
            "unknown": 1,
        }
        cfg = StrictAgentConfig.model_validate(payload)
        assert cfg.to_agent_config().name == "Support"
        assert "unknown" not in cfg.model_dump()

    @pytest.mark.parametrize(
        "payload",
        [
            {},
            {"name": " ", "instructions": {}, "tools": []},
            {
                "name": "x",
                "instructions": {"role": "r", "language_constraints": "l", "response_format": "f"},
                "tools": [{"tool_id": "x"}],
            },
        ],
    )
    def test_invalid_contract_config_rejected(self, payload):
        with pytest.raises(ValidationError):
            StrictAgentConfig.model_validate(payload)


class TestStrictAgentConfigSubAgents:
    _BASE = {
        "name": "Support",
        "instructions": {"role": "r", "language_constraints": "", "response_format": ""},
        "tools": [],
    }

    def test_default_sub_agent_accepted(self):
        cfg = StrictAgentConfig.model_validate({**self._BASE, "sub_agents": ["customer_support"]})
        assert cfg.sub_agents == ["customer_support"]

    @pytest.mark.parametrize("sub_agents", [["other"], [], ["customer_support", "other"]])
    def test_other_sub_agents_rejected(self, sub_agents):
        with pytest.raises(ValidationError, match="sub_agent_unsupported"):
            StrictAgentConfig.model_validate({**self._BASE, "sub_agents": sub_agents})
