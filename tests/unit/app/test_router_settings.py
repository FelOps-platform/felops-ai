"""Unit tests for ``RouterSettings`` defaults, env overrides and bounds."""

from __future__ import annotations

import math
import os

import pytest
from pydantic import ValidationError

from felops.app.settings import RouterSettings, Settings

_ENV_PREFIXES = (
    "EMBEDDING__", "VECTOR__", "INGESTION__", "LLM__", "PROMPTS__", "AUTH__",
    "BACKEND__", "TOOLS__", "PLANNER__", "ROUTER__", "DATABASE__",
)


@pytest.fixture(autouse=True)
def _clear_external_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FELOPS_CONFIG_PATH", raising=False)
    for key in list(os.environ):
        if key.startswith(_ENV_PREFIXES):
            monkeypatch.delenv(key, raising=False)


class TestRouterSettings:

    def test_router_settings_defaults_loaded_from_default_yaml(self):
        router = Settings(_env_file=None).router
        assert tuple(router.model_dump().values()) == (True, None, 5.0, 256, 6, 1000, 300, True)

    def test_router_settings_env_overrides(self, monkeypatch):
        for key, value in {
            "ROUTER__ENABLED": "false", "ROUTER__MODEL": "deepseek/small-router",
            "ROUTER__TIMEOUT_SECONDS": "2.5", "ROUTER__MAX_TOKENS": "128",
            "ROUTER__MAX_HISTORY_MESSAGES": "10",
            "ROUTER__MAX_MESSAGE_CHARS": "2000", "ROUTER__MAX_HISTORY_MESSAGE_CHARS": "500",
            "ROUTER__RETRY_ON_TRANSIENT": "false",
        }.items():
            monkeypatch.setenv(key, value)
        router = Settings(_env_file=None).router
        assert tuple(router.model_dump().values()) == (
            False, "deepseek/small-router", 2.5, 128, 10, 2000, 500, False
        )

    def test_router_settings_blank_or_whitespace_model_normalizes_to_none(self, monkeypatch):
        assert (RouterSettings(model="").model, RouterSettings(model="   \t\n  ").model) == (
            None, None
        )
        monkeypatch.setenv("ROUTER__MODEL", "   ")
        assert Settings(_env_file=None).router.model is None

    @pytest.mark.parametrize("field", ("timeout_seconds", "max_tokens", "max_history_messages",
                                        "max_message_chars", "max_history_message_chars"))
    @pytest.mark.parametrize("bad_bool", [True, False])
    def test_router_settings_reject_bool_for_numeric_fields(self, field: str, bad_bool: bool):
        with pytest.raises(ValidationError):
            RouterSettings.model_validate({field: bad_bool})

    @pytest.mark.parametrize(
        ("field", "bad_value"),
        [
            ("timeout_seconds", 0), ("timeout_seconds", 31),
            ("timeout_seconds", float("nan")), ("timeout_seconds", math.inf),
            ("max_tokens", 15), ("max_tokens", 1025),
            ("max_history_messages", -1), ("max_history_messages", 21),
            ("max_message_chars", 99), ("max_message_chars", 8001),
            ("max_history_message_chars", 49), ("max_history_message_chars", 2001),
        ],
    )
    def test_router_settings_reject_out_of_range_values(self, field: str, bad_value: object):
        with pytest.raises(ValidationError):
            RouterSettings.model_validate({field: bad_value})
