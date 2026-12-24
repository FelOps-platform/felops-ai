"""Unit tests for the GuardrailsPort protocol."""

from __future__ import annotations

from dataclasses import dataclass

from felops.domain.guardrails import (
    GuardrailCategory,
    GuardrailInputContext,
    GuardrailOutputContext,
    GuardrailResult,
    GuardrailStage,
    GuardrailViolation,
)
from felops.ports.guardrails import GuardrailsPort


@dataclass
class StubGuardrails:
    input_result: GuardrailResult
    output_result: GuardrailResult

    def check_input(self, text: str, ctx: GuardrailInputContext) -> GuardrailResult:
        return self.input_result

    def check_output(self, draft: str, ctx: GuardrailOutputContext) -> GuardrailResult:
        return self.output_result


class IncompleteGuardrails:
    def check_input(self, text: str, ctx: GuardrailInputContext) -> GuardrailResult:
        return GuardrailResult.allow(GuardrailStage.INPUT)


def test_guardrails_port_runtime_protocol_check() -> None:
    conforming = StubGuardrails(
        input_result=GuardrailResult.allow(GuardrailStage.INPUT),
        output_result=GuardrailResult.allow(GuardrailStage.OUTPUT),
    )

    assert isinstance(conforming, GuardrailsPort)
    assert not isinstance(IncompleteGuardrails(), GuardrailsPort)


def test_guardrails_port_invocation_returns_allow_and_block_results() -> None:
    violation = GuardrailViolation(
        category=GuardrailCategory.PROMPT_INJECTION,
        rule_id="inj.ignore_instructions",
        reason="Instruction override detected.",
    )
    guardrails = StubGuardrails(
        input_result=GuardrailResult.allow(GuardrailStage.INPUT),
        output_result=GuardrailResult.block(GuardrailStage.OUTPUT, [violation]),
    )
    input_context = GuardrailInputContext(workspace_id="ws-1", agent_id="agent-1")
    output_context = GuardrailOutputContext(workspace_id="ws-1", agent_id="agent-1")

    assert guardrails.check_input("Hello", input_context) == GuardrailResult.allow(
        GuardrailStage.INPUT
    )
    blocked = guardrails.check_output("Draft", output_context)
    assert blocked.blocked
    assert blocked.violations == (violation,)
