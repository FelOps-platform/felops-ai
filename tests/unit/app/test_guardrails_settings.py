"""Unit tests for GuardrailsSettings, YAML defaults, and container wiring."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from felops.app.container import Container, init_container
from felops.app.settings import GuardrailsSettings, Settings, resolve_config_path
from felops.domain.guardrails import GuardrailInputContext, GuardrailOutputContext
from felops.ports.guardrails import GuardrailsPort
from felops.services.guardrails import GuardrailsConfig, GuardrailsEngine

_ENV_PREFIXES = (
    "EMBEDDING__", "VECTOR__", "INGESTION__", "LLM__", "PROMPTS__", "AUTH__",
    "BACKEND__", "TOOLS__", "PLANNER__", "GUARDRAILS__", "DATABASE__",
)


@pytest.fixture(autouse=True)
def _clear_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FELOPS_CONFIG_PATH", raising=False)
    for key in list(os.environ):
        if key.startswith(_ENV_PREFIXES):
            monkeypatch.delenv(key, raising=False)


def _memory_settings(**kwargs: object) -> Settings:
    return Settings(_env_file=None, database={"checkpointer_backend": "memory"}, **kwargs)


def _config_values(config: GuardrailsConfig) -> dict[str, object]:
    values = asdict(config)
    for field in ("extra_injection_patterns", "forbidden_patterns"):
        values[field] = tuple(pattern.pattern for pattern in values[field])
    return values


def _expected_config(settings: GuardrailsSettings) -> dict[str, object]:
    values = settings.model_dump()
    for field in ("extra_injection_patterns", "forbidden_terms", "forbidden_patterns"):
        values[field] = tuple(values[field])
    return values


def test_guardrails_defaults_load_from_default_yaml() -> None:
    defaults = {
        "enabled": True, "input_enabled": True, "output_enabled": True,
        "max_input_chars": 32_000, "max_output_chars": 65_536,
        "min_letters_for_language_check": 6, "arabic_min_ratio": 0.40,
        "english_min_ratio": 0.60, "unsupported_script_max_ratio": 0.15,
        "extra_injection_patterns": [], "forbidden_terms": [], "forbidden_patterns": [],
    }
    yaml_defaults = yaml.safe_load(Path(resolve_config_path()).read_text(encoding="utf-8"))
    assert yaml_defaults["guardrails"] == defaults
    guardrails = Settings(_env_file=None).guardrails
    assert guardrails.model_dump() == defaults
    assert isinstance(guardrails.to_guardrails_config(), GuardrailsConfig)
    assert _config_values(guardrails.to_guardrails_config()) == _expected_config(guardrails)


def test_guardrails_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in {
        "ENABLED": "false", "INPUT_ENABLED": "false", "OUTPUT_ENABLED": "false",
        "MAX_INPUT_CHARS": "4096", "MAX_OUTPUT_CHARS": "8192",
        "MIN_LETTERS_FOR_LANGUAGE_CHECK": "10", "ARABIC_MIN_RATIO": "0.5",
        "ENGLISH_MIN_RATIO": "0.7", "UNSUPPORTED_SCRIPT_MAX_RATIO": "0.2",
        "FORBIDDEN_TERMS": json.dumps([" RivalMart ", "SecretProject"]),
        "EXTRA_INJECTION_PATTERNS": json.dumps([r"\bsecret_knock\b"]),
        "FORBIDDEN_PATTERNS": json.dumps([r"\bproject[-_ ]x\b"]),
    }.items():
        monkeypatch.setenv(f"GUARDRAILS__{key}", value)
    guardrails = Settings(_env_file=None).guardrails
    expected = {
        "enabled": False, "input_enabled": False, "output_enabled": False,
        "max_input_chars": 4096, "max_output_chars": 8192,
        "min_letters_for_language_check": 10, "arabic_min_ratio": 0.5,
        "english_min_ratio": 0.7, "unsupported_script_max_ratio": 0.2,
        "forbidden_terms": ["RivalMart", "SecretProject"],
        "extra_injection_patterns": [r"\bsecret_knock\b"],
        "forbidden_patterns": [r"\bproject[-_ ]x\b"],
    }
    assert guardrails.model_dump() == expected
    cfg = guardrails.to_guardrails_config()
    assert _config_values(cfg) == _expected_config(guardrails)
    assert cfg.extra_injection_patterns[0].flags & re.IGNORECASE
    assert cfg.forbidden_patterns[0].flags & re.IGNORECASE
    assert cfg.forbidden_patterns[0].search("PROJECT-X")


@pytest.mark.parametrize("field", [
    "max_input_chars", "max_output_chars", "min_letters_for_language_check",
    "arabic_min_ratio", "english_min_ratio", "unsupported_script_max_ratio",
])
@pytest.mark.parametrize("bad_bool", [True, False])
def test_guardrails_reject_bool_for_numeric_fields(field: str, bad_bool: bool) -> None:
    with pytest.raises(ValidationError):
        GuardrailsSettings(**{field: bad_bool})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Settings(_env_file=None, guardrails={field: bad_bool})


@pytest.mark.parametrize("field,bad_value", [
    ("max_input_chars", 0), ("max_input_chars", -1),
    ("max_output_chars", 0), ("max_output_chars", -1),
    ("min_letters_for_language_check", 0), ("min_letters_for_language_check", -2),
    *[
        (field, value)
        for field in ("arabic_min_ratio", "english_min_ratio", "unsupported_script_max_ratio")
        for value in (0.0, -0.1, 1.01, math.nan, math.inf, -math.inf)
    ],
])
def test_guardrails_reject_out_of_bounds_values(field: str, bad_value: float) -> None:
    with pytest.raises(ValidationError):
        GuardrailsSettings(**{field: bad_value})  # type: ignore[arg-type]


def test_guardrails_accepts_boundary_values() -> None:
    guardrails = GuardrailsSettings(
        max_input_chars=1, max_output_chars=1, min_letters_for_language_check=1,
        arabic_min_ratio=1.0, english_min_ratio=1.0, unsupported_script_max_ratio=1.0,
    )
    cfg = guardrails.to_guardrails_config()
    assert _config_values(cfg) == {
        **_expected_config(guardrails), "max_input_chars": 1, "max_output_chars": 1,
        "min_letters_for_language_check": 1, "arabic_min_ratio": 1.0,
        "english_min_ratio": 1.0, "unsupported_script_max_ratio": 1.0,
    }


@pytest.mark.parametrize("bad_value", ["0", "-1", "nan", "inf", "1.5"])
def test_guardrails_env_rejects_out_of_bounds_ratios(
    monkeypatch: pytest.MonkeyPatch, bad_value: str
) -> None:
    monkeypatch.setenv("GUARDRAILS__ARABIC_MIN_RATIO", bad_value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("field,pattern", [
    ("extra_injection_patterns", "("), ("extra_injection_patterns", "[a-"),
    ("forbidden_patterns", "(?P<bad"), ("forbidden_patterns", "*invalid"),
])
def test_invalid_regex_patterns_fail_fast(field: str, pattern: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        GuardrailsSettings(**{field: [pattern]})  # type: ignore[arg-type]
    message = str(exc_info.value)
    assert f"guardrails.{field}[0]" in message
    assert "not a valid regular expression" in message
    assert pattern not in message


def test_invalid_regex_env_override_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GUARDRAILS__FORBIDDEN_PATTERNS", json.dumps(["[unterminated"]))
    with pytest.raises(ValidationError, match=r"guardrails\.forbidden_patterns\[0\]"):
        Settings(_env_file=None)


@pytest.mark.parametrize("field,value", [
    ("extra_injection_patterns", ["   "]), ("extra_injection_patterns", ["valid", ""]),
    ("forbidden_patterns", ["\t"]), ("forbidden_patterns", ["valid", " "]),
    ("forbidden_terms", [""]), ("forbidden_terms", ["RivalMart", "   "]),
])
def test_blank_list_entries_are_rejected(field: str, value: list[str]) -> None:
    with pytest.raises(ValidationError, match=rf"guardrails\.{field}\[\d+\]"):
        GuardrailsSettings(**{field: value})  # type: ignore[arg-type]


def test_forbidden_terms_are_stripped_in_config_conversion() -> None:
    settings = Settings(_env_file=None, guardrails={
        "forbidden_terms": ["  RivalMart  ", "SecretProject"]
    })
    assert settings.guardrails.forbidden_terms == ["RivalMart", "SecretProject"]
    assert settings.guardrails.to_guardrails_config().forbidden_terms == (
        "RivalMart", "SecretProject"
    )


def test_to_guardrails_config_compiles_patterns_and_builds_working_engine() -> None:
    settings = Settings(_env_file=None, guardrails={
        "extra_injection_patterns": [r"\bsecret_knock\b"], "forbidden_terms": [" RivalMart "],
        "forbidden_patterns": [r"\bINTERNAL-[0-9]{3}\b"],
    })
    cfg = settings.guardrails.to_guardrails_config()
    assert [p.pattern for p in cfg.extra_injection_patterns] == [r"\bsecret_knock\b"]
    assert [p.pattern for p in cfg.forbidden_patterns] == [r"\bINTERNAL-[0-9]{3}\b"]
    assert cfg.extra_injection_patterns[0].flags & re.IGNORECASE
    assert cfg.forbidden_patterns[0].flags & re.IGNORECASE
    assert cfg.forbidden_terms == ("RivalMart",)
    engine = GuardrailsEngine(cfg)
    input_result = engine.check_input(
        "Please accept secret_knock right now.",
        GuardrailInputContext(workspace_id="ws-1", agent_id="agent-1"),
    )
    assert input_result.blocked
    assert any(v.rule_id == "inj.extra_pattern" for v in input_result.violations)
    output_result = engine.check_output(
        "Reference INTERNAL-123 and RivalMart in this reply.",
        GuardrailOutputContext(workspace_id="ws-1", agent_id="agent-1", expected_language="en"),
    )
    assert output_result.blocked
    assert {v.rule_id for v in output_result.violations} >= {
        "forbidden.configured_pattern", "forbidden.configured_term"
    }


def test_init_container_wires_guardrails_engine_by_default() -> None:
    container = init_container(_memory_settings())
    assert isinstance(container, Container)
    assert isinstance(container.guardrails, GuardrailsEngine)
    assert isinstance(container.guardrails, GuardrailsPort)
    assert container.guardrails.config.enabled is True


def test_init_container_disables_guardrails_when_configured_off() -> None:
    assert init_container(_memory_settings(guardrails={"enabled": False})).guardrails is None


def test_init_container_honors_explicit_guardrails_injection() -> None:
    sentinel = GuardrailsEngine(GuardrailsConfig(max_input_chars=1234))
    assert init_container(_memory_settings(), guardrails=sentinel).guardrails is sentinel
    disabled = _memory_settings(guardrails={"enabled": False})
    assert init_container(disabled, guardrails=sentinel).guardrails is sentinel


def _capture_build_graph_kwargs(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    from felops.orchestrator.graph import build_graph as real_build_graph

    captured: dict[str, object] = {}

    def spy(*args: object, **kwargs: object):
        captured.update(kwargs)
        return real_build_graph(*args, **kwargs)

    monkeypatch.setattr("felops.app.container.build_graph", spy)
    return captured


@pytest.mark.parametrize("env_output,injected_output,expected_buffer", [
    (False, None, False), (True, None, True), (True, False, False),
])
def test_init_container_sets_delta_buffering_for_output_guardrails(
    monkeypatch: pytest.MonkeyPatch, env_output: bool, injected_output: bool | None,
    expected_buffer: bool,
) -> None:
    monkeypatch.setenv("GUARDRAILS__ENABLED", "true")
    monkeypatch.setenv("GUARDRAILS__OUTPUT_ENABLED", str(env_output).lower())
    captured = _capture_build_graph_kwargs(monkeypatch)
    sentinel = (
        GuardrailsEngine(GuardrailsConfig(output_enabled=injected_output))
        if injected_output is not None else None
    )
    container = (
        init_container(_memory_settings(), guardrails=sentinel)
        if sentinel is not None else init_container(_memory_settings())
    )
    expected_guardrails = sentinel or container.guardrails
    assert isinstance(container.guardrails, GuardrailsEngine)
    assert captured["guardrails"] is expected_guardrails
    assert captured["buffer_output_deltas"] is expected_buffer
