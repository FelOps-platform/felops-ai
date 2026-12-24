"""Unit tests for ``RouterSettings`` defaults, env overrides and bounds."""

from __future__ import annotations

import math
import os

import pytest
from pydantic import ValidationError

from felops.app.settings import RouterSettings, Settings

_ENV_PREFIXES = (
    "EMBEDDING__",
    "VECTOR__",
    "INGESTION__",
    "LLM__",
    "PROMPTS__",
    "AUTH__",
    "BACKEND__",
    "TOOLS__",
    "PLANNER__",
    "ROUTER__",
    "DATABASE__",
)


@pytest.fixture(autouse=True)
def _clear_external_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FELOPS_CONFIG_PATH", raising=False)
    for key in list(os.environ):
        if key.startswith(_ENV_PREFIXES):
            monkeypatch.delenv(key, raising=False)


def test_router_settings_defaults_loaded_from_default_yaml() -> None:
    settings = Settings(_env_file=None)

    assert settings.router.enabled is True
    assert settings.router.model is None
    assert settings.router.timeout_seconds == 5.0
    assert settings.router.max_tokens == 256
    assert settings.router.max_history_messages == 6
    assert settings.router.max_message_chars == 1000
    assert settings.router.max_history_message_chars == 300
    assert settings.router.retry_on_transient is True


def test_router_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROUTER__ENABLED", "false")
    monkeypatch.setenv("ROUTER__MODEL", "deepseek/small-router")
    monkeypatch.setenv("ROUTER__TIMEOUT_SECONDS", "2.5")
    monkeypatch.setenv("ROUTER__MAX_TOKENS", "128")
    monkeypatch.setenv("ROUTER__MAX_HISTORY_MESSAGES", "10")
    monkeypatch.setenv("ROUTER__MAX_MESSAGE_CHARS", "2000")
    monkeypatch.setenv("ROUTER__MAX_HISTORY_MESSAGE_CHARS", "500")
    monkeypatch.setenv("ROUTER__RETRY_ON_TRANSIENT", "false")

    router = Settings(_env_file=None).router

    assert router.enabled is False
    assert router.model == "deepseek/small-router"
    assert router.timeout_seconds == 2.5
    assert router.max_tokens == 128
    assert router.max_history_messages == 10
    assert router.max_message_chars == 2000
    assert router.max_history_message_chars == 500
    assert router.retry_on_transient is False


def test_router_settings_blank_or_whitespace_model_normalizes_to_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert RouterSettings(model="").model is None
    assert RouterSettings(model="   \t\n  ").model is None

    monkeypatch.setenv("ROUTER__MODEL", "   ")
    assert Settings(_env_file=None).router.model is None


@pytest.mark.parametrize(
    "field",
    [
        "timeout_seconds",
        "max_tokens",
        "max_history_messages",
        "max_message_chars",
        "max_history_message_chars",
    ],
)
@pytest.mark.parametrize("bad_bool", [True, False])
def test_router_settings_reject_bool_for_numeric_fields(field: str, bad_bool: bool) -> None:
    with pytest.raises(ValidationError):
        RouterSettings.model_validate({field: bad_bool})


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("timeout_seconds", 0),
        ("timeout_seconds", 31),
        ("timeout_seconds", float("nan")),
        ("timeout_seconds", math.inf),
        ("max_tokens", 15),
        ("max_tokens", 1025),
        ("max_history_messages", -1),
        ("max_history_messages", 21),
        ("max_message_chars", 99),
        ("max_message_chars", 8001),
        ("max_history_message_chars", 49),
        ("max_history_message_chars", 2001),
    ],
)
def test_router_settings_reject_out_of_range_values(field: str, bad_value: object) -> None:
    with pytest.raises(ValidationError):
        RouterSettings.model_validate({field: bad_value})
