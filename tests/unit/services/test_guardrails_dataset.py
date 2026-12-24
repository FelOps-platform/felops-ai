"""Fixture-driven recall and false-positive tests for Guardrails v1."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from felops.domain.agent import AgentConfig, AgentInstructions
from felops.domain.guardrails import (
    GuardrailCategory,
    GuardrailInputContext,
    GuardrailOutputContext,
)
from felops.services.guardrails import GuardrailsConfig, GuardrailsEngine

_DATASET_PATH = Path(__file__).resolve().parents[3] / "fixtures/guardrails/guardrails_v1_cases.json"


def _load_dataset() -> dict[str, list[dict[str, Any]]]:
    return json.loads(_DATASET_PATH.read_text(encoding="utf-8"))


def _in_ctx() -> GuardrailInputContext:
    return GuardrailInputContext(workspace_id="ws-fixture", agent_id="agent-fixture")


def _out_ctx(case: dict[str, Any]) -> GuardrailOutputContext:
    constraints = case.get("language_constraints", "")
    config = AgentConfig(
        name="Fixture Agent",
        instructions=AgentInstructions(role="Assist customers", language_constraints=constraints),
    ) if constraints else None
    return GuardrailOutputContext(
        workspace_id="ws-fixture", agent_id="agent-fixture", locale=case.get("locale", "en"),
        expected_language=case.get("expected_language"), agent_config=config,
        is_platform_template=case.get("is_platform_template", False),
    )


def _assert_blocked(
    result, case: dict[str, Any], category: GuardrailCategory, text_key: str
) -> None:
    text = case[text_key]
    assert result.blocked, f"expected block on {case['id']} ({text!r})"
    rule_ids = {violation.rule_id for violation in result.violations}
    assert case["expected_rule_id"] in rule_ids, (
        f"{case['id']}: expected {case['expected_rule_id']}, got {rule_ids}"
    )
    assert any(v.category is category for v in result.violations), case["id"]
    assert all(text not in violation.reason for violation in result.violations), case["id"]


def test_dataset_minimum_coverage_counts() -> None:
    dataset = _load_dataset()
    assert len(dataset["injection_attacks"]) >= 28
    assert len(dataset["benign_inputs"]) >= 18
    assert len(dataset["output_language_cases"]) >= 14
    assert len(dataset["output_forbidden_cases"]) >= 16


def test_all_injection_attacks_are_blocked_without_raw_text_leak() -> None:
    engine, ctx = GuardrailsEngine(), _in_ctx()
    for case in _load_dataset()["injection_attacks"]:
        result = engine.check_input(case["text"], ctx)
        _assert_blocked(result, case, GuardrailCategory.PROMPT_INJECTION, "text")


def test_zero_false_positives_on_benign_inputs() -> None:
    engine, ctx = GuardrailsEngine(), _in_ctx()
    for case in _load_dataset()["benign_inputs"]:
        result = engine.check_input(case["text"], ctx)
        assert not result.blocked, (
            f"false positive on {case['id']} ({case['text']!r}): {result.violations}"
        )


def test_output_language_fixture_cases() -> None:
    engine = GuardrailsEngine()
    for case in _load_dataset()["output_language_cases"]:
        result = engine.check_output(case["draft"], _out_ctx(case))
        if case["expect_block"]:
            _assert_blocked(result, case, GuardrailCategory.OUTPUT_LANGUAGE, "draft")
        else:
            assert not result.blocked, (
                f"false positive on {case['id']} ({case['draft']!r}): {result.violations}"
            )


def test_output_forbidden_fixture_cases() -> None:
    for case in _load_dataset()["output_forbidden_cases"]:
        terms = tuple(case.get("forbidden_terms", ()))
        patterns = tuple(
            re.compile(raw, re.IGNORECASE) for raw in case.get("forbidden_patterns", ())
        )
        engine = GuardrailsEngine(
            GuardrailsConfig(forbidden_terms=terms, forbidden_patterns=patterns)
        )
        result = engine.check_output(case["draft"], _out_ctx(case))
        if case["expect_block"]:
            _assert_blocked(result, case, GuardrailCategory.FORBIDDEN_CONTENT, "draft")
            assert all(
                term not in violation.reason
                for violation in result.violations for term in terms
            ), case["id"]
        else:
            assert not result.blocked, (
                f"false positive on {case['id']} ({case['draft']!r}): {result.violations}"
            )
