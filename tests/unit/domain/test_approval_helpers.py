"""Domain helpers and fields for approval handling."""

from __future__ import annotations

from felops.domain.job import Job
from felops.domain.state import AgentState
from felops.domain.tools import ToolSpec, render_effect_summary, render_template


def _spec(tool_id: str, effect_summary: str | None) -> ToolSpec:
    return ToolSpec(
        tool_id=tool_id,
        connector_id="quickbooks" if tool_id == "send_invoice" else "shopify",
        effect_summary=effect_summary,
    )


def test_render_template_substitutes_flat_placeholders_only() -> None:
    assert render_template(None, {}) == ""
    assert render_template("", {}) == ""
    assert render_template("Invoice {number}: {status}", {"number": "INV-1001"}) == (
        "Invoice INV-1001: {status}"
    )
    assert render_template("{a.b} {items[0]}", {"a": {"b": "nested"}}) == (
        "{a.b} {items[0]}"
    )


def test_render_effect_summary_for_side_effecting_tool() -> None:
    spec = _spec(
        "send_invoice",
        "Send invoice {invoice_number} for AED {amount} to {recipient_email}",
    )

    assert render_effect_summary(
        spec,
        {
            "invoice_number": "INV-1001",
            "amount": 125.5,
            "recipient_email": "customer@example.com",
        },
    ) == "Send invoice INV-1001 for AED 125.5 to customer@example.com"


def test_render_effect_summary_for_read_only_tool() -> None:
    spec = _spec("lookup_order", None)

    assert render_effect_summary(
        spec, {"region": "UAE", "order_number": "#1042"}
    ) == (
        "Run lookup_order (order_number=#1042, region=UAE)"
    )
    assert render_effect_summary(spec, {}) == "Run lookup_order"


def test_approval_fields_default_to_none() -> None:
    state = AgentState(workspace_id="ws-1", agent_id="agent-1")
    job = Job(
        workspace_id="ws-1",
        agent_id="agent-1",
        conversation_id="conversation-1",
        idempotency_key="key-1",
    )

    assert state.active_approval_id is None
    assert state.approved_by is None
    assert job.approval_id is None
