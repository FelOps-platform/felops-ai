"""Unit tests for InMemoryLedger (Task 3.6, ADR-0008)."""

from __future__ import annotations

import asyncio

import pytest

from felops.domain.tools import ToolError, ToolResult
from felops.ports.ledger import IdempotencyLedger
from felops.services.ledger import InMemoryLedger


def _succeeded(**data: object) -> ToolResult:
    return ToolResult(status="succeeded", data=dict(data), error=None)


def _failed() -> ToolResult:
    return ToolResult(
        status="failed",
        data=None,
        error=ToolError(
            code="connector_not_connected",
            message="Shopify not connected",
            retryable=False,
        ),
    )


def test_in_memory_ledger_satisfies_idempotency_ledger_protocol() -> None:
    assert isinstance(InMemoryLedger(), IdempotencyLedger)


@pytest.mark.asyncio
async def test_round_trips_succeeded_and_failed_results() -> None:
    ledger = InMemoryLedger()
    succeeded = ToolResult(
        status="succeeded",
        data={
            "order_number": "#1042",
            "status": "shipped",
            "lines": [{"sku": "LAMP-1", "qty": 2}],
        },
        error=None,
    )
    failed = _failed()

    assert await ledger.put("ws-1", "key-ok", succeeded) is True
    assert await ledger.put("ws-1", "key-fail", failed) is True

    loaded_ok = await ledger.get("ws-1", "key-ok")
    loaded_fail = await ledger.get("ws-1", "key-fail")
    assert loaded_ok == succeeded
    assert loaded_fail == failed
    assert loaded_ok is not None and loaded_ok.error is None
    assert loaded_fail is not None and loaded_fail.error is not None
    assert loaded_fail.error.code == "connector_not_connected"


@pytest.mark.asyncio
async def test_first_writer_wins_and_original_is_never_overwritten() -> None:
    ledger = InMemoryLedger()
    first = _succeeded(refund_id="RFD-1")
    second = _succeeded(refund_id="RFD-2")

    assert await ledger.put("ws-1", "idem-1", first) is True
    assert await ledger.put("ws-1", "idem-1", second) is False
    assert await ledger.put("ws-1", "idem-1", first) is False
    assert await ledger.get("ws-1", "idem-1") == first


@pytest.mark.asyncio
async def test_same_idem_key_is_isolated_per_workspace() -> None:
    ledger = InMemoryLedger()
    ws_one = _succeeded(workspace="one")
    ws_two = _succeeded(workspace="two")

    assert await ledger.get("ws-1", "shared-key") is None
    assert await ledger.get("ws-2", "shared-key") is None

    assert await ledger.put("ws-1", "shared-key", ws_one) is True
    assert await ledger.get("ws-2", "shared-key") is None
    assert await ledger.put("ws-2", "shared-key", ws_two) is True

    assert await ledger.put("ws-1", "shared-key", ws_two) is False
    assert await ledger.get("ws-1", "shared-key") == ws_one
    assert await ledger.get("ws-2", "shared-key") == ws_two


@pytest.mark.asyncio
async def test_keys_are_trimmed_before_lookup_and_store() -> None:
    ledger = InMemoryLedger()
    original = _succeeded(value=1)

    assert await ledger.put("  ws-1  ", "\tidem-1\n", original) is True
    assert await ledger.get("ws-1", "idem-1") == original
    assert await ledger.put("ws-1", "idem-1", _succeeded(value=2)) is False
    assert await ledger.get(" ws-1 ", " idem-1 ") == original


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("workspace_id", "idem_key"),
    [
        ("", "idem-1"),
        ("   ", "idem-1"),
        ("\t\n", "idem-1"),
        ("ws-1", ""),
        ("ws-1", "   "),
        ("ws-1", "\t\n"),
    ],
)
async def test_blank_keys_raise_value_error_on_get_and_put(
    workspace_id: str, idem_key: str
) -> None:
    ledger = InMemoryLedger()
    result = _succeeded()

    with pytest.raises(ValueError, match="non-blank"):
        await ledger.get(workspace_id, idem_key)
    with pytest.raises(ValueError, match="non-blank"):
        await ledger.put(workspace_id, idem_key, result)


@pytest.mark.asyncio
async def test_put_and_get_deep_copy_callers_dicts_and_returned_results() -> None:
    ledger = InMemoryLedger()
    payload = {"nested": {"items": [1, 2]}, "tags": ["a"]}
    result = ToolResult(status="succeeded", data=payload, error=None)

    assert await ledger.put("ws-1", "idem-copy", result) is True

    # Mutating the caller's dict after put does not affect the stored entry.
    assert result.data is not None
    result.data["nested"]["items"].append(999)
    result.data["tags"].append("mutated")

    stored = await ledger.get("ws-1", "idem-copy")
    assert stored is not None
    assert stored is not result
    assert stored.data == {"nested": {"items": [1, 2]}, "tags": ["a"]}

    # Mutating the returned result's nested data does not affect the ledger either.
    assert stored.data is not None
    stored.data["nested"]["items"].append(3)
    stored.data["tags"].append("changed")

    again = await ledger.get("ws-1", "idem-copy")
    assert again == ToolResult(
        status="succeeded",
        data={"nested": {"items": [1, 2]}, "tags": ["a"]},
        error=None,
    )
    assert again is not stored


@pytest.mark.asyncio
async def test_concurrent_put_race_has_exactly_one_winner() -> None:
    ledger = InMemoryLedger()
    results = [_succeeded(winner=index) for index in range(16)]

    outcomes = await asyncio.gather(
        *(ledger.put("ws-1", "race-key", result) for result in results)
    )

    assert sum(outcomes) == 1
    winner = results[outcomes.index(True)]
    assert await ledger.get("ws-1", "race-key") == winner
