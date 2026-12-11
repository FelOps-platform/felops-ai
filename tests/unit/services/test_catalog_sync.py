"""Tests for catalog sync and predefined manifest drift checks (task 2.10, issue #142)."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from felops.domain.tools import CatalogSnapshot
from felops.ports.tools import CatalogFetchError
from felops.services.catalog_sync import (
    apply_catalog_update,
    find_missing_predefined_tools,
    sync_catalog_on_startup,
)
from felops.services.tool_registry import ToolRegistry

_ROOT = Path(__file__).resolve().parents[3]
_CATALOG_PATH = _ROOT / "fixtures" / "catalog" / "catalog.json"
_MANIFEST_DIR = _ROOT / "config" / "subagents"


def _catalog_payload() -> dict[str, Any]:
    return json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))


def _seed_registry() -> ToolRegistry:
    return ToolRegistry.from_files(_CATALOG_PATH, _MANIFEST_DIR)


class _StubCatalogSource:
    def __init__(
        self,
        *,
        snapshot: CatalogSnapshot | None = None,
        error: BaseException | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._snapshot = snapshot
        self._error = error
        self._delay_seconds = delay_seconds

    async def fetch_catalog(self) -> CatalogSnapshot:
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        if self._error is not None:
            raise self._error
        assert self._snapshot is not None
        return self._snapshot


def test_all_subagent_manifests_match_seed_catalog_and_are_not_deprecated() -> None:
    """Issue #142: every P tool ID across config/subagents/*.json exists and is active."""
    manifest_files = sorted(_MANIFEST_DIR.glob("*.json"))
    assert manifest_files, "expected at least one sub-agent manifest in config/subagents/"

    registry = _seed_registry()
    assert len(registry.subagent_ids) == len(manifest_files)
    assert find_missing_predefined_tools(registry) == {}

    for sub_agent_id in sorted(registry.subagent_ids):
        predefined = registry.predefined_tool_ids(sub_agent_id)
        assert predefined is not None
        for tool_id in sorted(predefined):
            spec = registry.get(tool_id)
            assert spec is not None, (sub_agent_id, tool_id)
            assert not spec.deprecated, (sub_agent_id, tool_id)


def test_apply_catalog_update_warns_on_missing_and_deprecated_without_rejecting(
    caplog: pytest.LogCaptureFixture,
) -> None:
    registry = _seed_registry()
    payload = _catalog_payload()
    payload["tools"] = [tool for tool in payload["tools"] if tool["tool_id"] != "send_invoice"]
    for tool in payload["tools"]:
        if tool["tool_id"] == "refund_order":
            tool["deprecated"] = True

    with caplog.at_level(logging.INFO, logger="felops.services.catalog_sync"):
        count = apply_catalog_update(registry, payload)

    assert count == 5
    assert registry.get("send_invoice") is None
    refund = registry.get("refund_order")
    assert refund is not None and refund.deprecated is True

    warning_messages = [
        record.getMessage() for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert any("customer_support" in msg and "send_invoice" in msg for msg in warning_messages)
    assert any("customer_support" in msg and "refund_order" in msg for msg in warning_messages)


def test_apply_catalog_update_keeps_existing_catalog_on_invalid_payload() -> None:
    registry = _seed_registry()
    original_catalog = registry.catalog

    invalid = _catalog_payload()
    invalid["tools"][0]["parameters"] = {"type": "not-a-json-schema-type"}

    with pytest.raises(ValueError, match="invalid JSON Schema"):
        apply_catalog_update(registry, invalid)

    assert registry.catalog is original_catalog


def test_apply_catalog_update_rejects_empty_tools_and_keeps_existing_catalog() -> None:
    registry = _seed_registry()
    original_catalog = registry.catalog

    with pytest.raises(ValueError):
        apply_catalog_update(registry, {"tools": []})

    assert registry.catalog is original_catalog


@pytest.mark.asyncio
async def test_sync_catalog_on_startup_skips_when_unconfigured() -> None:
    registry = _seed_registry()
    source = _StubCatalogSource(snapshot=registry.catalog)

    assert await sync_catalog_on_startup(None, registry) is False
    assert await sync_catalog_on_startup(source, None) is False
    assert await sync_catalog_on_startup(None, None) is False


@pytest.mark.asyncio
async def test_sync_catalog_on_startup_applies_pulled_snapshot() -> None:
    registry = _seed_registry()
    payload = _catalog_payload()
    payload["tools"] = [tool for tool in payload["tools"] if tool["tool_id"] != "get_case"]
    pulled = CatalogSnapshot.model_validate(payload)

    ok = await sync_catalog_on_startup(_StubCatalogSource(snapshot=pulled), registry)

    assert ok is True
    assert registry.catalog == pulled
    assert registry.catalog is not pulled
    assert registry.get("get_case") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected_level", "expected_reason", "expected_status", "expected_retryable"),
    [
        (
            CatalogFetchError("CANARY_AUTH_LEAK_401\nsecret-line", status_code=401),
            logging.ERROR,
            "auth error",
            "status=401",
            "retryable=False",
        ),
        (
            CatalogFetchError(
                "CANARY_BACKEND_LEAK_503",
                retryable=True,
                status_code=503,
            ),
            logging.ERROR,
            "Startup catalog sync failed",
            "status=503",
            "retryable=True",
        ),
    ],
)
async def test_sync_catalog_on_startup_fails_soft_on_fetch_error(
    error: CatalogFetchError,
    expected_level: int,
    expected_reason: str,
    expected_status: str,
    expected_retryable: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    registry = _seed_registry()
    original_catalog = registry.catalog

    with caplog.at_level(logging.WARNING, logger="felops.services.catalog_sync"):
        ok = await sync_catalog_on_startup(_StubCatalogSource(error=error), registry)

    assert ok is False
    assert registry.catalog is original_catalog
    assert any(record.levelno == expected_level for record in caplog.records)
    assert "CANARY_AUTH_LEAK_401" not in caplog.text
    assert "CANARY_BACKEND_LEAK_503" not in caplog.text
    assert "secret-line" not in caplog.text
    assert expected_reason in caplog.text
    assert expected_status in caplog.text
    assert expected_retryable in caplog.text


@pytest.mark.asyncio
async def test_sync_catalog_on_startup_fails_soft_on_timeout(
    caplog: pytest.LogCaptureFixture,
) -> None:
    registry = _seed_registry()
    original_catalog = registry.catalog
    slow_source = _StubCatalogSource(snapshot=original_catalog, delay_seconds=1.0)

    with caplog.at_level(logging.ERROR, logger="felops.services.catalog_sync"):
        ok = await sync_catalog_on_startup(slow_source, registry, timeout_seconds=0.01)

    assert ok is False
    assert registry.catalog is original_catalog
    assert any(record.levelno == logging.ERROR for record in caplog.records)


@pytest.mark.asyncio
async def test_sync_catalog_on_startup_fails_soft_on_invalid_schema(
    caplog: pytest.LogCaptureFixture,
) -> None:
    registry = _seed_registry()
    original_catalog = registry.catalog

    invalid_payload = _catalog_payload()
    invalid_payload["tools"][0]["parameters"] = {"type": "not-a-json-schema-type"}
    invalid_snapshot = CatalogSnapshot.model_validate(invalid_payload)

    with caplog.at_level(logging.ERROR, logger="felops.services.catalog_sync"):
        ok = await sync_catalog_on_startup(_StubCatalogSource(snapshot=invalid_snapshot), registry)

    assert ok is False
    assert registry.catalog is original_catalog
    assert any(record.levelno == logging.ERROR for record in caplog.records)


@pytest.mark.asyncio
async def test_sync_catalog_on_startup_reraises_cancelled_error() -> None:
    registry = _seed_registry()
    source = _StubCatalogSource(error=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await sync_catalog_on_startup(source, registry)


@pytest.mark.asyncio
async def test_sync_catalog_on_startup_returns_true_if_drift_warning_fails(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import felops.services.catalog_sync as catalog_sync_module

    registry = _seed_registry()
    payload = _catalog_payload()
    payload["tools"] = [tool for tool in payload["tools"] if tool["tool_id"] != "get_case"]
    pulled = CatalogSnapshot.model_validate(payload)

    def _boom(_reg: Any) -> Any:
        raise RuntimeError("drift check failed")

    monkeypatch.setattr(catalog_sync_module, "warn_missing_predefined_tools", _boom)

    with caplog.at_level(logging.WARNING, logger="felops.services.catalog_sync"):
        ok = await sync_catalog_on_startup(_StubCatalogSource(snapshot=pulled), registry)

    assert ok is True
    assert registry.catalog == pulled
    assert "keeping seed catalog" not in caplog.text
    assert "manifest drift check failed" in caplog.text
