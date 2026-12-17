"""Tests for Executor v0 (task 2.2, §4 Executor).

Covers the connector round trip, ``tool.*`` event payloads, retry/backoff
behaviour, the per-side-effect-class retry split and the fail-closed pre-flight
paths.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from felops.domain.events import EventType
from felops.domain.state import ToolCall
from felops.domain.tools import (
    CatalogSnapshot,
    ExecutionScope,
    SideEffectClass,
    ToolCallRequest,
    ToolError,
    ToolResult,
)
from felops.domain.workspace import WorkspaceContext
from felops.ports.ledger import CorruptLedgerEntryError
from felops.services.executor import Executor, ExecutorOptions, RetryPolicy, _render
from felops.services.ledger import InMemoryLedger
from felops.services.tool_registry import ToolRegistry, load_subagent_specs

_ROOT = Path(__file__).resolve().parents[3]
_CATALOG_PATH = _ROOT / "fixtures" / "catalog" / "catalog.json"
_MANIFEST_DIR = _ROOT / "config" / "subagents"
_CTX = WorkspaceContext(workspace_id="ws-1")
_SCOPE = ExecutionScope(agent_id="agent-7", conversation_id="conv-9")


class ScriptedConnector:
    """Connector double that returns scripted results and records calls."""

    def __init__(self, results: list[ToolResult]) -> None:
        self._results = results
        self.calls: list[dict[str, Any]] = []

    async def call(
        self,
        request: ToolCallRequest,
        ctx: WorkspaceContext,
    ) -> ToolResult:
        self.calls.append(
            {
                "request": request,
                "tool": request.tool_id,
                "args": request.arguments,
                "ctx": ctx,
                "idem_key": request.idem_key,
            }
        )
        index = min(len(self.calls) - 1, len(self._results) - 1)
        return self._results[index]


def _registry() -> ToolRegistry:
    catalog = CatalogSnapshot.model_validate(
        json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    )
    return ToolRegistry(catalog, load_subagent_specs(_MANIFEST_DIR))


def _call(tool_id: str, **arguments: Any) -> ToolCall:
    return ToolCall(tool_id=tool_id, arguments=arguments, idem_key="idem-1")


def _success(data: dict[str, Any]) -> ToolResult:
    return ToolResult(status="succeeded", data=data, error=None)


def _failure(
    *, retryable: bool = True, message: str = "provider error", code: str = "provider_error"
) -> ToolResult:
    return ToolResult(
        status="failed",
        data=None,
        error=ToolError(code=code, message=message, retryable=retryable),
    )


def _transport_failure(
    *, message: str = "backend unavailable", code: str = "backend_unavailable"
) -> ToolResult:
    """A non-terminal failure the executor may retry with the same idem_key."""
    return _failure(code=code, message=message)


async def _noop_sleep(delay: float) -> None:
    return None


def _registry_with(tool_id: str, **overrides: Any) -> ToolRegistry:
    payload = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    for tool in payload["tools"]:
        if tool["tool_id"] == tool_id:
            tool.update(overrides)
    return ToolRegistry(
        CatalogSnapshot.model_validate(payload), load_subagent_specs(_MANIFEST_DIR)
    )


def _options(
    *,
    retry: dict[SideEffectClass, RetryPolicy] | None = None,
    emit: Any = None,
    sleep: Any = None,
    ledger: Any = None,
) -> ExecutorOptions:
    return ExecutorOptions(
        retry=retry,
        emit=emit,
        sleep=sleep or _noop_sleep,
        ledger=ledger,
    )


def _executor(
    connector: ScriptedConnector,
    *,
    registry: ToolRegistry | None = None,
    options: ExecutorOptions | None = None,
) -> Executor:
    return Executor(registry or _registry(), connector, options or _options())


# ---------------------------------------------------------------------------
# The lookup runs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lookup_runs_through_the_connector() -> None:
    connector = ScriptedConnector(
        [
            _success(
                {
                    "order_number": "#1042",
                    "status": "shipped",
                    "tracking_number": "TRK8812",
                }
            )
        ]
    )
    call = _call("lookup_order", order_number="#1042")

    outcome = await _executor(connector).execute(call, _CTX, _SCOPE)

    assert outcome.result.status == "succeeded"
    assert outcome.result.data is not None
    assert outcome.result.data["tracking_number"] == "TRK8812"
    assert outcome.side_effect_class is SideEffectClass.READ_ONLY
    assert outcome.attempts == 1
    assert len(connector.calls) == 1
    recorded = connector.calls[0]
    assert recorded["tool"] == "lookup_order"
    assert recorded["args"] == {"order_number": "#1042"}
    assert recorded["ctx"] == _CTX
    assert recorded["idem_key"] == "idem-1"
    assert recorded["request"].connector_id == "shopify"
    assert call.outcome == outcome.result.model_dump(mode="json")


@pytest.mark.asyncio
async def test_emits_tool_started_and_completed() -> None:
    events: list[tuple[EventType, dict[str, Any]]] = []
    connector = ScriptedConnector(
        [
            _success(
                {
                    "refund_id": "RFD-3081",
                    "order_number": "#1042",
                    "amount": 120.0,
                    "status": "completed",
                    "currency": "AED",
                }
            )
        ]
    )
    call = _call("refund_order", order_number="#1042", amount=120.0, reason="damaged_on_arrival")

    await _executor(
        connector, options=_options(emit=lambda kind, data: events.append((kind, data)))
    ).execute(
        call, _CTX, _SCOPE
    )

    assert [kind for kind, _ in events] == [
        EventType.TOOL_STARTED,
        EventType.TOOL_COMPLETED,
    ]
    started = events[0][1]
    assert started == {
        "call_id": call.call_id,
        "tool_id": "refund_order",
        "tool_version": 1,
        "action": "refund_order",
        "integration": "shopify",
        "params_summary": (
            "Refund AED 120.0 on order #1042 to the original payment method"
        ),
    }
    completed = events[1][1]
    assert completed == {
        "call_id": call.call_id,
        "status": "succeeded",
        "result_summary": "Refund RFD-3081 · AED 120.0 · completed",
        "initiated_by": "auto",
    }


@pytest.mark.asyncio
async def test_emits_read_only_events_with_arguments() -> None:
    events: list[tuple[EventType, dict[str, Any]]] = []
    connector = ScriptedConnector(
        [_success({"order_number": "#1042", "status": "shipped"})]
    )
    call = _call("lookup_order", order_number="#1042")

    await _executor(
        connector, options=_options(emit=lambda kind, data: events.append((kind, data)))
    ).execute(call, _CTX, _SCOPE)

    assert events[0][1]["params_summary"] == "order_number=#1042"
    assert events[1][1]["result_summary"] == "Order #1042 · shipped"


@pytest.mark.asyncio
async def test_emits_once_per_execution_across_retries() -> None:
    events: list[tuple[EventType, dict[str, Any]]] = []
    connector = ScriptedConnector([_transport_failure(), _success({"order_number": "#1042"})])

    await _executor(
        connector, options=_options(emit=lambda kind, data: events.append((kind, data)))
    ).execute(_call("lookup_order", order_number="#1042"), _CTX, _SCOPE)

    assert [kind for kind, _ in events] == [
        EventType.TOOL_STARTED,
        EventType.TOOL_COMPLETED,
    ]


@pytest.mark.asyncio
async def test_failed_execution_emits_failed_completion() -> None:
    events: list[tuple[EventType, dict[str, Any]]] = []
    connector = ScriptedConnector(
        [_failure(retryable=False, message="provider down")]
    )

    await _executor(
        connector, options=_options(emit=lambda kind, data: events.append((kind, data)))
    ).execute(_call("lookup_order", order_number="#1042"), _CTX, _SCOPE)

    assert events[-1][0] is EventType.TOOL_COMPLETED
    assert events[-1][1]["status"] == "failed"
    assert events[-1][1]["result_summary"] == "provider down"


@pytest.mark.asyncio
async def test_raising_event_sink_does_not_lose_a_completed_outcome(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def raising_emit(_kind: EventType, _data: dict[str, Any]) -> None:
        raise RuntimeError("trace sink down")

    connector = ScriptedConnector(
        [_success({"order_number": "#1042", "status": "shipped"})]
    )
    call = _call("lookup_order", order_number="#1042")

    with caplog.at_level("ERROR"):
        outcome = await _executor(connector, options=_options(emit=raising_emit)).execute(
            call, _CTX, _SCOPE
        )

    assert outcome.result.status == "succeeded"
    assert call.outcome == outcome.result.model_dump(mode="json")
    assert len(connector.calls) == 1
    assert "tool event sink failed" in caplog.text


# ---------------------------------------------------------------------------
# Retry and backoff
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retries_retryable_failures_with_the_same_idem_key() -> None:
    delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    connector = ScriptedConnector([_transport_failure(), _success({"ok": True})])
    call = _call("lookup_order", order_number="#1042")

    outcome = await _executor(connector, options=_options(sleep=record_sleep)).execute(
        call, _CTX, _SCOPE
    )

    assert outcome.result.status == "succeeded"
    assert outcome.attempts == 2
    assert [record["idem_key"] for record in connector.calls] == ["idem-1", "idem-1"]
    assert delays == [0.05]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code", ["backend_timeout", "backend_unavailable", "execution_in_progress"]
)
async def test_retries_every_non_terminal_transport_code(code: str) -> None:
    connector = ScriptedConnector(
        [_transport_failure(code=code), _success({"order_number": "#1042"})]
    )

    outcome = await _executor(connector).execute(
        _call("lookup_order", order_number="#1042"), _CTX, _SCOPE
    )

    assert outcome.result.status == "succeeded"
    assert outcome.attempts == 2
    assert len(connector.calls) == 2


@pytest.mark.asyncio
async def test_non_retryable_failure_is_not_retried() -> None:
    connector = ScriptedConnector([_failure(retryable=False)])

    outcome = await _executor(connector).execute(
        _call("lookup_order", order_number="#1042"), _CTX, _SCOPE
    )

    assert outcome.attempts == 1
    assert len(connector.calls) == 1
    assert outcome.result.status == "failed"


@pytest.mark.asyncio
async def test_terminal_provider_failure_is_not_retried() -> None:
    """A terminal duplicate replays the stored failure, so retrying is useless."""
    connector = ScriptedConnector([_failure()])

    outcome = await _executor(connector).execute(
        _call("lookup_order", order_number="#1042"), _CTX, _SCOPE
    )

    assert outcome.attempts == 1
    assert len(connector.calls) == 1
    assert outcome.result.status == "failed"
    assert outcome.result.error is not None
    assert outcome.result.error.code == "provider_error"
    assert outcome.result.error.retryable is True


@pytest.mark.asyncio
async def test_exhausted_retries_return_the_last_failure() -> None:
    delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    connector = ScriptedConnector(
        [
            _transport_failure(),
            _transport_failure(),
            _transport_failure(message="final"),
        ]
    )

    outcome = await _executor(connector, options=_options(sleep=record_sleep)).execute(
        _call("lookup_order", order_number="#1042"), _CTX, _SCOPE
    )

    assert outcome.attempts == 3
    assert outcome.result.status == "failed"
    assert outcome.result.error is not None
    assert outcome.result.error.message == "final"
    assert delays == [0.05, 0.1]


@pytest.mark.asyncio
async def test_backoff_is_capped() -> None:
    delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    policy = RetryPolicy(max_attempts=4, base_delay=0.4, max_delay=0.5)
    connector = ScriptedConnector([_transport_failure() for _ in range(4)])

    await _executor(
        connector,
        options=_options(
            retry={side_effect: policy for side_effect in SideEffectClass},
            sleep=record_sleep,
        ),
    ).execute(_call("lookup_order", order_number="#1042"), _CTX, _SCOPE)

    assert delays == [0.4, 0.5, 0.5]


@pytest.mark.asyncio
async def test_retry_policy_is_selected_by_side_effect_class() -> None:
    retry = {
        SideEffectClass.READ_ONLY: RetryPolicy(max_attempts=3),
        SideEffectClass.SIDE_EFFECTING: RetryPolicy(max_attempts=1),
    }

    read_connector = ScriptedConnector([_transport_failure() for _ in range(3)])
    write_connector = ScriptedConnector([_transport_failure() for _ in range(2)])
    executor = _executor(read_connector, options=_options(retry=retry))
    write_executor = _executor(write_connector, options=_options(retry=retry))

    read_outcome = await executor.execute(
        _call("lookup_order", order_number="#1042"), _CTX, _SCOPE
    )
    write_outcome = await write_executor.execute(
        _call(
            "refund_order",
            order_number="#1042",
            amount=120.0,
            reason="damaged_on_arrival",
        ),
        _CTX,
        _SCOPE,
    )

    assert read_outcome.side_effect_class is SideEffectClass.READ_ONLY
    assert read_outcome.attempts == 3
    assert write_outcome.side_effect_class is SideEffectClass.SIDE_EFFECTING
    assert write_outcome.attempts == 1


# ---------------------------------------------------------------------------
# Fail-closed pre-flight paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_blank_idem_key_fails_closed() -> None:
    events: list[tuple[EventType, dict[str, Any]]] = []
    connector = ScriptedConnector([_success({})])
    call = ToolCall.model_construct(
        call_id="call-blank-idem", tool_id="lookup_order", arguments={}, idem_key="  "
    )

    outcome = await _executor(
        connector, options=_options(emit=lambda kind, data: events.append((kind, data)))
    ).execute(call, _CTX, _SCOPE)

    assert outcome.result.status == "failed"
    assert outcome.result.error is not None
    assert outcome.result.error.code == "invalid_idem_key"
    assert outcome.attempts == 0
    assert call.outcome is not None
    assert connector.calls == []
    assert events == []


@pytest.mark.asyncio
async def test_unknown_tool_fails_closed() -> None:
    events: list[tuple[EventType, dict[str, Any]]] = []
    connector = ScriptedConnector([_success({})])
    call = _call("delete_everything")

    outcome = await _executor(
        connector, options=_options(emit=lambda kind, data: events.append((kind, data)))
    ).execute(call, _CTX, _SCOPE)

    assert outcome.result.status == "failed"
    assert outcome.result.error is not None
    assert outcome.result.error.code == "unknown_tool"
    assert outcome.attempts == 0
    assert call.outcome is not None
    assert connector.calls == []
    assert events == []


@pytest.mark.asyncio
async def test_empty_tool_id_fails_closed_without_a_schema_error() -> None:
    connector = ScriptedConnector([_success({})])
    call = ToolCall.model_construct(
        call_id="call-empty-tool", tool_id="", arguments={}, idem_key="idem-1"
    )

    outcome = await _executor(connector).execute(call, _CTX, _SCOPE)

    assert outcome.result.status == "failed"
    assert outcome.result.error is not None
    assert outcome.result.error.code == "unknown_tool"
    assert outcome.attempts == 0
    assert connector.calls == []


@pytest.mark.asyncio
async def test_deprecated_tool_is_rejected_before_the_connector() -> None:
    events: list[tuple[EventType, dict[str, Any]]] = []
    connector = ScriptedConnector([_success({})])
    call = _call("lookup_order", order_number="#1042")

    outcome = await _executor(
        connector,
        registry=_registry_with("lookup_order", deprecated=True),
        options=_options(emit=lambda kind, data: events.append((kind, data))),
    ).execute(call, _CTX, _SCOPE)

    assert outcome.result.status == "failed"
    assert outcome.result.error is not None
    assert outcome.result.error.code == "deprecated_tool"
    assert outcome.attempts == 0
    assert connector.calls == []
    assert events == []


@pytest.mark.asyncio
async def test_invalid_arguments_fail_closed_before_the_connector() -> None:
    events: list[tuple[EventType, dict[str, Any]]] = []
    connector = ScriptedConnector([_success({})])
    call = _call("lookup_order")

    outcome = await _executor(
        connector, options=_options(emit=lambda kind, data: events.append((kind, data)))
    ).execute(call, _CTX, _SCOPE)

    assert outcome.result.status == "failed"
    assert outcome.result.error is not None
    assert outcome.result.error.code == "invalid_arguments"
    assert "order_number" in outcome.result.error.message
    assert outcome.attempts == 0
    assert call.outcome is not None
    assert connector.calls == []
    assert events == []


@pytest.mark.asyncio
async def test_preview_write_with_invalid_arguments_is_not_mocked_as_success() -> None:
    connector = ScriptedConnector([_success({})])
    call = _call("refund_order", order_number="#1042")
    scope = ExecutionScope(agent_id="agent-7", conversation_id=None, preview=True)

    outcome = await _executor(connector).execute(call, _CTX, scope)

    assert outcome.result.status == "failed"
    assert outcome.result.error is not None
    assert outcome.result.error.code == "invalid_arguments"
    assert outcome.attempts == 0
    assert connector.calls == []


@pytest.mark.asyncio
async def test_side_effecting_retries_reuse_the_idem_key() -> None:
    connector = ScriptedConnector(
        [
            _transport_failure(),
            _success({"refund_id": "RFD-3081", "amount": 120.0, "status": "completed"}),
        ]
    )

    outcome = await _executor(connector).execute(
        _call("refund_order", order_number="#1042", amount=120.0, reason="defective"),
        _CTX,
        _SCOPE,
    )

    assert outcome.attempts == 2
    assert [record["idem_key"] for record in connector.calls] == ["idem-1", "idem-1"]


@pytest.mark.asyncio
async def test_partial_retry_override_keeps_defaults_for_other_classes() -> None:
    retry = {SideEffectClass.SIDE_EFFECTING: RetryPolicy(max_attempts=1)}

    read_connector = ScriptedConnector([_transport_failure() for _ in range(3)])
    write_connector = ScriptedConnector([_transport_failure() for _ in range(2)])

    read_outcome = await _executor(read_connector, options=_options(retry=retry)).execute(
        _call("lookup_order", order_number="#1042"), _CTX, _SCOPE
    )
    write_outcome = await _executor(write_connector, options=_options(retry=retry)).execute(
        _call(
            "refund_order",
            order_number="#1042",
            amount=120.0,
            reason="damaged_on_arrival",
        ),
        _CTX,
        _SCOPE,
    )

    assert read_outcome.attempts == 3
    assert write_outcome.attempts == 1


# ---------------------------------------------------------------------------
# Template rendering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("template", "values", "expected"),
    [
        ("Order {order_number} · {status}", {"order_number": "#1042"}, "Order #1042 · {status}"),
        ("Refund AED {amount}", {"amount": 120.0}, "Refund AED 120.0"),
        ("{missing}", {}, "{missing}"),
        ("{order.id}", {"order": {"id": 1}}, "{order.id}"),
        ("{items[0]}", {}, "{items[0]}"),
        ("{amount:>5}", {"amount": 1}, "{amount:>5}"),
        (None, {}, ""),
    ],
)
def test_render_only_substitutes_flat_placeholders(
    template: str | None, values: dict[str, Any], expected: str
) -> None:
    assert _render(template, values) == expected


# ---------------------------------------------------------------------------
# Request binding, preview mode, and scope metadata (#148)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_builds_request_from_catalog_connector_id_and_scope() -> None:
    events: list[tuple[EventType, dict[str, Any]]] = []
    connector = ScriptedConnector([_success({"order_number": "#1042", "status": "shipped"})])
    call = ToolCall(
        call_id="call-42",
        tool_id="lookup_order",
        connector_id="hallucinated-connector",
        arguments={"order_number": "#1042"},
        idem_key="idem-42",
    )
    scope = ExecutionScope(
        agent_id="agent-7",
        conversation_id="conv-9",
        initiated_by="approver-3",
    )

    await _executor(
        connector, options=_options(emit=lambda kind, data: events.append((kind, data)))
    ).execute(call, _CTX, scope=scope)

    request = connector.calls[0]["request"]
    assert request.connector_id == "shopify"
    assert request.agent_id == "agent-7"
    assert request.conversation_id == "conv-9"
    assert request.call_id == "call-42"
    assert request.idem_key == "idem-42"
    assert events[-1][1]["initiated_by"] == "approver-3"


@pytest.mark.asyncio
async def test_preview_read_calls_connector_without_conversation_id() -> None:
    connector = ScriptedConnector([_success({"order_number": "#1042", "status": "shipped"})])
    call = _call("lookup_order", order_number="#1042")
    scope = ExecutionScope(agent_id="agent-7", conversation_id=None, preview=True)

    outcome = await _executor(connector).execute(call, _CTX, scope=scope)

    assert outcome.result.status == "succeeded"
    assert outcome.attempts == 1
    request = connector.calls[0]["request"]
    assert request.preview is True
    assert request.conversation_id is None


@pytest.mark.asyncio
async def test_preview_write_mocks_result_without_calling_connector() -> None:
    events: list[tuple[EventType, dict[str, Any]]] = []
    connector = ScriptedConnector([_failure(retryable=False)])
    call = _call(
        "refund_order",
        order_number="#1042",
        amount=120.0,
        reason="damaged_on_arrival",
    )
    scope = ExecutionScope(agent_id="agent-7", conversation_id=None, preview=True)

    outcome = await _executor(
        connector, options=_options(emit=lambda kind, data: events.append((kind, data)))
    ).execute(call, _CTX, scope=scope)

    assert connector.calls == []
    assert outcome.attempts == 0
    assert outcome.side_effect_class is SideEffectClass.SIDE_EFFECTING
    assert outcome.result.status == "succeeded"
    assert outcome.result.data is not None
    assert outcome.result.data["mocked"] is True
    assert call.outcome == outcome.result.model_dump(mode="json")
    assert [kind for kind, _ in events] == [
        EventType.TOOL_STARTED,
        EventType.TOOL_COMPLETED,
    ]
    assert events[-1][1]["result_summary"].startswith(
        "[Preview] Refund AED 120.0 on order #1042"
    )


@pytest.mark.asyncio
async def test_per_call_emit_sink_receives_events_independently_and_tolerates_sink_errors() -> None:
    global_events: list[EventType] = []
    call_events: list[tuple[EventType, dict[str, Any]]] = []
    connector = ScriptedConnector([_success({"order_number": "#1042", "status": "shipped"})])

    def failing_global(_kind: EventType, _data: dict[str, Any]) -> None:
        global_events.append(_kind)
        raise RuntimeError("global sink failure")

    executor = _executor(connector, options=_options(emit=failing_global))
    outcome = await executor.execute(
        _call("lookup_order", order_number="#1042"),
        _CTX,
        _SCOPE,
        emit=lambda kind, data: call_events.append((kind, data)),
    )

    assert outcome.result.status == "succeeded"
    assert global_events == [EventType.TOOL_STARTED, EventType.TOOL_COMPLETED]
    assert [kind for kind, _ in call_events] == [
        EventType.TOOL_STARTED,
        EventType.TOOL_COMPLETED,
    ]


@pytest.mark.asyncio
async def test_concurrent_execute_calls_isolate_per_call_event_sinks() -> None:
    class SlowConnector:
        async def call(self, request: ToolCallRequest, ctx: WorkspaceContext) -> ToolResult:
            await asyncio.sleep(0.01 if request.call_id == "c1" else 0.001)
            return _success({"order_number": request.arguments["order_number"], "status": "ok"})

    executor = _executor(SlowConnector())  # type: ignore[arg-type]
    events_one: list[tuple[EventType, str]] = []
    events_two: list[tuple[EventType, str]] = []

    await asyncio.gather(
        executor.execute(
            ToolCall(
                call_id="c1",
                tool_id="lookup_order",
                arguments={"order_number": "#1001"},
                idem_key="idem-c1",
            ),
            _CTX,
            _SCOPE,
            emit=lambda kind, data: events_one.append((kind, str(data["call_id"]))),
        ),
        executor.execute(
            ToolCall(
                call_id="c2",
                tool_id="lookup_order",
                arguments={"order_number": "#1002"},
                idem_key="idem-c2",
            ),
            _CTX,
            _SCOPE,
            emit=lambda kind, data: events_two.append((kind, str(data["call_id"]))),
        ),
    )

    assert events_one == [
        (EventType.TOOL_STARTED, "c1"),
        (EventType.TOOL_COMPLETED, "c1"),
    ]
    assert events_two == [
        (EventType.TOOL_STARTED, "c2"),
        (EventType.TOOL_COMPLETED, "c2"),
    ]


# ---------------------------------------------------------------------------
# Idempotency ledger integration (Task 3.6, ADR-0008)
# ---------------------------------------------------------------------------


def _refund_call(
    *, idem_key: str = "idem-refund-1", call_id: str = "call-refund-1"
) -> ToolCall:
    return ToolCall(
        call_id=call_id,
        tool_id="refund_order",
        arguments={
            "order_number": "#1042",
            "amount": 120.0,
            "reason": "damaged_on_arrival",
        },
        idem_key=idem_key,
    )


def _lookup_call(
    *, idem_key: str = "idem-lookup-1", call_id: str = "call-lookup-1"
) -> ToolCall:
    return ToolCall(
        call_id=call_id,
        tool_id="lookup_order",
        arguments={"order_number": "#1042"},
        idem_key=idem_key,
    )


def _refund_success(refund_id: str = "RFD-3081") -> ToolResult:
    return _success(
        {
            "refund_id": refund_id,
            "order_number": "#1042",
            "amount": 120.0,
            "status": "completed",
            "currency": "AED",
        }
    )


class _RecordingLedger:
    """Spy wrapper around InMemoryLedger that records get/put calls."""

    def __init__(self) -> None:
        self.inner = InMemoryLedger()
        self.get_calls: list[tuple[str, str]] = []
        self.put_calls: list[tuple[str, str]] = []

    async def get(self, workspace_id: str, idem_key: str) -> ToolResult | None:
        self.get_calls.append((workspace_id, idem_key))
        return await self.inner.get(workspace_id, idem_key)

    async def put(self, workspace_id: str, idem_key: str, result: ToolResult) -> bool:
        self.put_calls.append((workspace_id, idem_key))
        return await self.inner.put(workspace_id, idem_key, result)


class _FailingLedger:
    def __init__(
        self,
        *,
        fail_get: Exception | None = None,
        fail_put: Exception | None = None,
    ) -> None:
        self.fail_get = fail_get
        self.fail_put = fail_put
        self.get_calls = 0
        self.put_calls = 0

    async def get(self, workspace_id: str, idem_key: str) -> ToolResult | None:
        self.get_calls += 1
        if self.fail_get is not None:
            raise self.fail_get
        return None

    async def put(self, workspace_id: str, idem_key: str, result: ToolResult) -> bool:
        self.put_calls += 1
        if self.fail_put is not None:
            raise self.fail_put
        return True


@pytest.mark.asyncio
async def test_side_effecting_duplicate_replays_stored_result_and_emits_events() -> None:
    ledger = InMemoryLedger()
    global_events: list[tuple[EventType, dict[str, Any]]] = []
    call_events: list[tuple[EventType, dict[str, Any]]] = []
    result = _refund_success()
    connector = ScriptedConnector([result])
    scope = ExecutionScope(
        agent_id="agent-7",
        conversation_id="conv-9",
        initiated_by="mem_77",
    )
    executor = _executor(
        connector,
        options=_options(
            ledger=ledger,
            emit=lambda kind, data: global_events.append((kind, data)),
        ),
    )

    first = await executor.execute(
        _refund_call(idem_key="idem-side-1", call_id="call-side-1"), _CTX, scope
    )

    assert first.result == result
    assert first.attempts == 1
    assert first.deduplicated is False
    assert len(connector.calls) == 1
    assert [kind for kind, _ in global_events] == [
        EventType.TOOL_STARTED,
        EventType.TOOL_COMPLETED,
    ]

    second_call = _refund_call(idem_key="idem-side-1", call_id="call-side-2")
    second = await executor.execute(
        second_call,
        _CTX,
        scope,
        emit=lambda kind, data: call_events.append((kind, data)),
    )

    assert second.result == result
    assert second.attempts == 0
    assert second.deduplicated is True
    assert second_call.outcome == result.model_dump(mode="json")
    assert len(connector.calls) == 1
    assert [kind for kind, _ in call_events] == [
        EventType.TOOL_STARTED,
        EventType.TOOL_COMPLETED,
    ]
    assert [kind for kind, _ in global_events] == [
        EventType.TOOL_STARTED,
        EventType.TOOL_COMPLETED,
        EventType.TOOL_STARTED,
        EventType.TOOL_COMPLETED,
    ]
    assert global_events[-1][1]["initiated_by"] == "mem_77"
    assert call_events[-1][1]["initiated_by"] == "mem_77"
    assert call_events[-1][1]["status"] == "succeeded"


@pytest.mark.asyncio
async def test_read_only_same_key_replays_but_new_key_runs_live() -> None:
    ledger = InMemoryLedger()
    first_result = _success({"order_number": "#1042", "status": "shipped"})
    second_result = _success({"order_number": "#1042", "status": "delivered"})
    connector = ScriptedConnector([first_result, second_result])
    executor = _executor(connector, options=_options(ledger=ledger))

    first = await executor.execute(
        _lookup_call(idem_key="idem-read-1", call_id="call-read-1"), _CTX, _SCOPE
    )
    replay = await executor.execute(
        _lookup_call(idem_key="idem-read-1", call_id="call-read-2"), _CTX, _SCOPE
    )
    fresh = await executor.execute(
        _lookup_call(idem_key="idem-read-2", call_id="call-read-3"), _CTX, _SCOPE
    )

    assert first.attempts == 1
    assert first.deduplicated is False
    assert first.result == first_result
    assert replay.attempts == 0
    assert replay.deduplicated is True
    assert replay.result == first_result
    assert fresh.attempts == 1
    assert fresh.deduplicated is False
    assert fresh.result == second_result
    assert len(connector.calls) == 2


@pytest.mark.asyncio
async def test_preview_reads_and_writes_never_touch_the_ledger() -> None:
    ledger = _RecordingLedger()
    connector = ScriptedConnector(
        [_success({"order_number": "#1042", "status": "shipped"})]
    )
    executor = _executor(connector, options=_options(ledger=ledger))
    preview_scope = ExecutionScope(
        agent_id="agent-7",
        conversation_id=None,
        preview=True,
    )

    read_outcome = await executor.execute(
        _lookup_call(idem_key="idem-preview-read"), _CTX, preview_scope
    )
    write_outcome = await executor.execute(
        _refund_call(idem_key="idem-preview-write"), _CTX, preview_scope
    )

    assert read_outcome.result.status == "succeeded"
    assert read_outcome.attempts == 1
    assert read_outcome.deduplicated is False
    assert write_outcome.result.status == "succeeded"
    assert write_outcome.attempts == 0
    assert write_outcome.result.data is not None
    assert write_outcome.result.data["mocked"] is True
    assert len(connector.calls) == 1
    assert ledger.get_calls == []
    assert ledger.put_calls == []
    assert await ledger.inner.get("ws-1", "idem-preview-read") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "retryable"),
    [
        ("backend_timeout", True),
        ("backend_unavailable", True),
        ("execution_in_progress", True),
        ("backend_unauthorized", False),
        ("invalid_backend_response", False),
        ("provider_error", True),
    ],
)
async def test_non_cacheable_failures_are_not_cached_so_next_call_reaches_connector(
    code: str, retryable: bool
) -> None:
    ledger = InMemoryLedger()
    failure = _failure(code=code, retryable=retryable, message="temporary outage")
    success = _refund_success()
    connector = ScriptedConnector([failure, success])
    single_attempt = {
        SideEffectClass.READ_ONLY: RetryPolicy(max_attempts=1),
        SideEffectClass.SIDE_EFFECTING: RetryPolicy(max_attempts=1),
    }
    executor = _executor(
        connector,
        options=_options(ledger=ledger, retry=single_attempt),
    )
    call = _refund_call(idem_key=f"idem-{code}")

    first = await executor.execute(call, _CTX, _SCOPE)

    assert first.result == failure
    assert first.attempts == 1
    assert first.deduplicated is False
    assert len(connector.calls) == 1
    assert await ledger.get("ws-1", call.idem_key) is None

    second = await executor.execute(
        _refund_call(idem_key=call.idem_key, call_id="call-retry"), _CTX, _SCOPE
    )

    assert second.result == success
    assert second.attempts == 1
    assert second.deduplicated is False
    assert len(connector.calls) == 2
    assert await ledger.get("ws-1", call.idem_key) == success


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code", ["connector_not_connected", "invalid_tool_call", "provider_error"]
)
async def test_terminal_backend_failures_are_cached_and_replayed(code: str) -> None:
    ledger = InMemoryLedger()
    failure = _failure(code=code, retryable=False, message="terminal provider failure")
    connector = ScriptedConnector([failure])
    events: list[tuple[EventType, dict[str, Any]]] = []
    scope = ExecutionScope(
        agent_id="agent-7",
        conversation_id="conv-9",
        initiated_by="mem_77",
    )
    executor = _executor(
        connector,
        options=_options(
            ledger=ledger,
            emit=lambda kind, data: events.append((kind, data)),
        ),
    )
    call = _refund_call(idem_key=f"idem-terminal-{code}")

    first = await executor.execute(call, _CTX, scope)

    assert first.result == failure
    assert first.attempts == 1
    assert first.deduplicated is False
    assert await ledger.get("ws-1", call.idem_key) == failure
    assert [kind for kind, _ in events] == [
        EventType.TOOL_STARTED,
        EventType.TOOL_COMPLETED,
    ]
    assert events[-1][1]["status"] == "failed"

    replay = await executor.execute(
        _refund_call(idem_key=call.idem_key, call_id="call-replay"), _CTX, scope
    )

    assert replay.result == failure
    assert replay.attempts == 0
    assert replay.deduplicated is True
    assert len(connector.calls) == 1
    assert [kind for kind, _ in events] == [
        EventType.TOOL_STARTED,
        EventType.TOOL_COMPLETED,
        EventType.TOOL_STARTED,
        EventType.TOOL_COMPLETED,
    ]
    assert events[-1][1]["status"] == "failed"
    assert events[-1][1]["initiated_by"] == "mem_77"


class _BarrierConnector:
    def __init__(
        self,
        call_id: str,
        first: ToolResult,
        second: ToolResult,
    ) -> None:
        self._first_call_id = call_id
        self._results = {"call-winner-1": first, "call-winner-2": second}
        self.calls: list[str] = []
        self._second_entered = asyncio.Event()

    async def call(self, request: ToolCallRequest, ctx: WorkspaceContext) -> ToolResult:
        self.calls.append(request.call_id)
        if request.call_id == self._first_call_id:
            await asyncio.wait_for(self._second_entered.wait(), timeout=2.0)
        else:
            self._second_entered.set()
        return self._results[request.call_id]


class _OrderedWinnerLedger:
    """Deterministically lets call-1 store result_1 before call-2 attempts put."""

    def __init__(self) -> None:
        self.inner = InMemoryLedger()
        self.get_results: list[ToolResult | None] = []
        self.put_results: list[tuple[ToolResult, bool]] = []
        self.first_put_done = asyncio.Event()

    async def get(self, workspace_id: str, idem_key: str) -> ToolResult | None:
        result = await self.inner.get(workspace_id, idem_key)
        self.get_results.append(result)
        return result

    async def put(self, workspace_id: str, idem_key: str, result: ToolResult) -> bool:
        is_second = result.data is not None and result.data.get("label") == "second"
        if is_second:
            await asyncio.wait_for(self.first_put_done.wait(), timeout=2.0)
        stored = await self.inner.put(workspace_id, idem_key, result)
        self.put_results.append((result, stored))
        if stored and not is_second:
            self.first_put_done.set()
        return stored


@pytest.mark.asyncio
async def test_concurrent_cold_miss_reconciles_to_first_writer() -> None:
    first_result = _refund_success("RFD-1")
    assert first_result.data is not None
    first_result = ToolResult(
        status="succeeded",
        data={**first_result.data, "label": "first"},
        error=None,
    )
    second_result = _refund_success("RFD-2")
    assert second_result.data is not None
    second_result = ToolResult(
        status="succeeded",
        data={**second_result.data, "label": "second"},
        error=None,
    )
    ledger = _OrderedWinnerLedger()
    connector = _BarrierConnector("call-winner-1", first_result, second_result)
    executor = _executor(
        connector,  # type: ignore[arg-type]
        options=_options(ledger=ledger),
    )
    call_1 = _refund_call(idem_key="idem-race", call_id="call-winner-1")
    call_2 = _refund_call(idem_key="idem-race", call_id="call-winner-2")
    events_1: list[tuple[EventType, dict[str, Any]]] = []
    events_2: list[tuple[EventType, dict[str, Any]]] = []

    outcome_1, outcome_2 = await asyncio.gather(
        executor.execute(
            call_1,
            _CTX,
            _SCOPE,
            emit=lambda kind, data: events_1.append((kind, data)),
        ),
        executor.execute(
            call_2,
            _CTX,
            _SCOPE,
            emit=lambda kind, data: events_2.append((kind, data)),
        ),
    )

    assert connector.calls == ["call-winner-1", "call-winner-2"]
    assert ledger.get_results[:2] == [None, None]
    assert ledger.get_results[-1] == first_result
    assert ledger.put_results == [(first_result, True), (second_result, False)]
    assert outcome_1.result == first_result
    assert outcome_1.attempts == 1
    assert outcome_1.deduplicated is False
    assert outcome_2.result == first_result
    assert outcome_2.attempts == 1
    assert outcome_2.deduplicated is True
    assert call_1.outcome == first_result.model_dump(mode="json")
    assert call_2.outcome == first_result.model_dump(mode="json")
    assert events_2[-1][0] is EventType.TOOL_COMPLETED
    assert events_2[-1][1]["result_summary"] == "Refund RFD-1 · AED 120.0 · completed"
    assert await ledger.inner.get("ws-1", "idem-race") == first_result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("side", "exc_factory", "expected_log"),
    [
        ("get", lambda: TimeoutError("super-secret-token-123"), "TimeoutError"),
        ("get", lambda: RuntimeError("super-secret-token-123"), "RuntimeError"),
        ("put", lambda: TimeoutError("super-secret-token-123"), "TimeoutError"),
        ("put", lambda: RuntimeError("super-secret-token-123"), "RuntimeError"),
    ],
    ids=["get-timeout", "get-runtime", "put-timeout", "put-runtime"],
)
async def test_ledger_outage_fails_open_with_type_only_diagnostics(
    side: str,
    exc_factory: Any,
    expected_log: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    exc = exc_factory()
    ledger = _FailingLedger(
        fail_get=exc if side == "get" else None,
        fail_put=exc if side == "put" else None,
    )
    success = _refund_success()
    connector = ScriptedConnector([success])
    executor = _executor(connector, options=_options(ledger=ledger))
    call = _refund_call(idem_key=f"idem-outage-{side}")

    with caplog.at_level("WARNING", logger="felops.services.executor"):
        outcome = await executor.execute(call, _CTX, _SCOPE)

    assert outcome.result == success
    assert outcome.attempts == 1
    assert outcome.deduplicated is False
    assert len(connector.calls) == 1
    if side == "get":
        assert ledger.get_calls == 1
        assert "idempotency ledger lookup failed" in caplog.text
    else:
        assert ledger.get_calls == 1
        assert ledger.put_calls == 1
        assert "idempotency ledger store failed" in caplog.text
    assert expected_log in caplog.text
    assert "super-secret-token-123" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("side", ["get", "put"])
async def test_corrupt_ledger_entry_fails_open_and_logs_only_code(
    side: str, caplog: pytest.LogCaptureFixture
) -> None:
    exc = CorruptLedgerEntryError("raw-secret-payload-xyz")
    ledger = _FailingLedger(
        fail_get=exc if side == "get" else None,
        fail_put=exc if side == "put" else None,
    )
    success = _refund_success()
    connector = ScriptedConnector([success])
    executor = _executor(connector, options=_options(ledger=ledger))
    call = _refund_call(idem_key=f"idem-corrupt-{side}", call_id=f"call-corrupt-{side}")

    with caplog.at_level("ERROR", logger="felops.services.executor"):
        outcome = await executor.execute(call, _CTX, _SCOPE)

    assert outcome.result == success
    assert outcome.attempts == 1
    assert outcome.deduplicated is False
    assert len(connector.calls) == 1
    assert "corrupt_ledger_entry" in caplog.text
    assert "raw-secret-payload-xyz" not in caplog.text
    assert any(record.levelname == "ERROR" for record in caplog.records)


@pytest.mark.asyncio
async def test_ledger_store_happens_before_completed_event_sink(
    caplog: pytest.LogCaptureFixture,
) -> None:
    order: list[tuple[str, Any]] = []

    class _OrderRecordingLedger:
        def __init__(self) -> None:
            self.inner = InMemoryLedger()

        async def get(self, workspace_id: str, idem_key: str) -> ToolResult | None:
            return await self.inner.get(workspace_id, idem_key)

        async def put(self, workspace_id: str, idem_key: str, result: ToolResult) -> bool:
            inserted = await self.inner.put(workspace_id, idem_key, result)
            order.append(("put", inserted))
            return inserted

    def sink(kind: EventType, data: dict[str, Any]) -> None:
        order.append(("emit", kind))
        if kind is EventType.TOOL_COMPLETED:
            raise RuntimeError("sink boom")

    ledger = _OrderRecordingLedger()
    success = _refund_success()
    connector = ScriptedConnector([success])
    executor = _executor(
        connector,
        options=_options(ledger=ledger, emit=sink),
    )
    call = _refund_call(idem_key="idem-order")

    with caplog.at_level("ERROR", logger="felops.services.executor"):
        outcome = await executor.execute(call, _CTX, _SCOPE)

    assert outcome.result == success
    assert order == [
        ("emit", EventType.TOOL_STARTED),
        ("put", True),
        ("emit", EventType.TOOL_COMPLETED),
    ]
    assert await ledger.inner.get("ws-1", "idem-order") == success
    assert "tool event sink failed" in caplog.text
