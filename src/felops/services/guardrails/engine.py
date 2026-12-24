"""Chain-of-responsibility guardrails engine implementing GuardrailsPort."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from felops.domain.guardrails import (
    GuardrailInputContext,
    GuardrailOutputContext,
    GuardrailResult,
    GuardrailStage,
    GuardrailViolation,
)
from felops.services.guardrails.injection import InjectionRegexCheck
from felops.services.guardrails.output_checks import (
    ForbiddenContentCheck,
    OutputLanguageCheck,
)


def _check_positive_int(name: str, value: int, *, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _check_ratio(name: str, value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not (0.0 < float(value) <= 1.0)
    ):
        raise ValueError(f"{name} must be a finite number in (0, 1]")


@dataclass(frozen=True)
class GuardrailsConfig:
    """Validated runtime configuration for GuardrailsEngine v1."""

    enabled: bool = True
    input_enabled: bool = True
    output_enabled: bool = True
    max_input_chars: int = 32_000
    max_output_chars: int = 65_536
    min_letters_for_language_check: int = 6
    arabic_min_ratio: float = 0.40
    english_min_ratio: float = 0.60
    unsupported_script_max_ratio: float = 0.15
    extra_injection_patterns: tuple[re.Pattern[str], ...] = ()
    forbidden_terms: tuple[str, ...] = ()
    forbidden_patterns: tuple[re.Pattern[str], ...] = ()

    def __post_init__(self) -> None:
        _check_positive_int("max_input_chars", self.max_input_chars, minimum=1)
        _check_positive_int("max_output_chars", self.max_output_chars, minimum=1)
        _check_positive_int(
            "min_letters_for_language_check",
            self.min_letters_for_language_check,
            minimum=1,
        )
        _check_ratio("arabic_min_ratio", self.arabic_min_ratio)
        _check_ratio("english_min_ratio", self.english_min_ratio)
        _check_ratio("unsupported_script_max_ratio", self.unsupported_script_max_ratio)


@runtime_checkable
class InputCheck(Protocol):
    """Single synchronous input guardrail check."""

    def check(self, text: str, ctx: GuardrailInputContext) -> tuple[GuardrailViolation, ...]: ...


@runtime_checkable
class OutputCheck(Protocol):
    """Single synchronous output guardrail check."""

    def check(self, draft: str, ctx: GuardrailOutputContext) -> tuple[GuardrailViolation, ...]: ...


class GuardrailsEngine:
    """Run ordered input and output guardrail checks and aggregate violations."""

    def __init__(
        self,
        config: GuardrailsConfig | None = None,
        *,
        input_checks: Sequence[InputCheck] | None = None,
        output_checks: Sequence[OutputCheck] | None = None,
    ) -> None:
        self._config = config or GuardrailsConfig()
        if input_checks is None:
            self._input_checks: tuple[InputCheck, ...] = (
                InjectionRegexCheck(
                    max_input_chars=self._config.max_input_chars,
                    extra_patterns=self._config.extra_injection_patterns,
                ),
            )
        else:
            self._input_checks = tuple(input_checks)

        if output_checks is None:
            self._output_checks: tuple[OutputCheck, ...] = (
                OutputLanguageCheck(
                    min_letters_for_language_check=self._config.min_letters_for_language_check,
                    arabic_min_ratio=self._config.arabic_min_ratio,
                    english_min_ratio=self._config.english_min_ratio,
                    unsupported_script_max_ratio=self._config.unsupported_script_max_ratio,
                    max_output_chars=self._config.max_output_chars,
                ),
                ForbiddenContentCheck(
                    forbidden_terms=self._config.forbidden_terms,
                    forbidden_patterns=self._config.forbidden_patterns,
                    max_output_chars=self._config.max_output_chars,
                ),
            )
        else:
            self._output_checks = tuple(output_checks)

    @property
    def config(self) -> GuardrailsConfig:
        return self._config

    def check_input(self, text: str, ctx: GuardrailInputContext) -> GuardrailResult:
        """Evaluate all configured input checks and return an aggregate result."""
        if not self._config.enabled or not self._config.input_enabled:
            return GuardrailResult.allow(GuardrailStage.INPUT)
        violations: list[GuardrailViolation] = []
        for check in self._input_checks:
            violations.extend(check.check(text, ctx))
        if violations:
            return GuardrailResult.block(GuardrailStage.INPUT, violations)
        return GuardrailResult.allow(GuardrailStage.INPUT)

    def check_output(self, draft: str, ctx: GuardrailOutputContext) -> GuardrailResult:
        """Evaluate all configured output checks and return an aggregate result."""
        if not self._config.enabled or not self._config.output_enabled:
            return GuardrailResult.allow(GuardrailStage.OUTPUT)
        violations: list[GuardrailViolation] = []
        for check in self._output_checks:
            violations.extend(check.check(draft, ctx))
        if violations:
            return GuardrailResult.block(GuardrailStage.OUTPUT, violations)
        return GuardrailResult.allow(GuardrailStage.OUTPUT)


__all__ = ["GuardrailsConfig", "GuardrailsEngine", "InputCheck", "OutputCheck"]
