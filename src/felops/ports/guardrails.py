"""Synchronous port for input and output guardrail checks."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from felops.domain.guardrails import (
    GuardrailInputContext,
    GuardrailOutputContext,
    GuardrailResult,
)


@runtime_checkable
class GuardrailsPort(Protocol):
    """Check user input and candidate output against guardrail rules."""

    def check_input(self, text: str, ctx: GuardrailInputContext) -> GuardrailResult: ...

    def check_output(self, draft: str, ctx: GuardrailOutputContext) -> GuardrailResult: ...


__all__ = ["GuardrailsPort"]
