"""Executor v0 (task 2.2, §4 Executor).

Runs an authorised call through the ``Connector`` port, emits the
``tool.started`` / ``tool.completed`` events and retries transient transport
failures with simple exponential backoff.

Retry policy is selected by the tool's ``side_effect_class``.  Only failures
that leave the execution non-terminal on the Backend are retried:
``backend_timeout``, ``backend_unavailable`` and ``execution_in_progress``
(202 polling).  Provider errors belong to the Backend (§4.2); a terminal
``failed`` execution is replayed verbatim by its ``idem_key`` (§4.3), so
retrying it here would only return the same cached failure.  Reads and writes
carry the same ``idem_key`` on every attempt (the finalised contract requires a
key for every call), so a retry cannot duplicate a write: the backend's
``UNIQUE (workspace_id, idempotency_key)`` suppresses it.

Pre-flight failures (unknown/deprecated tool, blank idempotency key, invalid
arguments) never reach the connector and emit no ``tool.*`` events; they are
returned as structured ``ToolResult`` failures like any other execution error.
Authorization is upstream (``policy_check``, task 2.4); this service only runs
calls that were already authorised.  Event emission is best-effort: a failing
sink is logged and never discards a result the tool already produced.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from felops.domain.events import EventType
from felops.domain.state import ToolCall
from felops.domain.tools import (
    ExecutionScope,
    SideEffectClass,
    ToolCallRequest,
    ToolError,
    ToolOutcome,
    ToolResult,
    ToolSpec,
    mock_preview_write,
    render_template,
)
from felops.domain.workspace import WorkspaceContext
from felops.ports.connector import Connector
from felops.ports.ledger import CorruptLedgerEntryError, IdempotencyLedger
from felops.ports.tools import ToolRegistryPort

logger = logging.getLogger(__name__)

EventEmitter = Callable[[EventType, dict[str, Any]], None]
Sleeper = Callable[[float], Awaitable[None]]

# Failures that leave a Backend execution non-terminal and can be retried with
# the same idem_key.  Terminal provider errors are the Backend's job (§4.2) and
# replay the stored result/error on a duplicate key (§4.3), so retrying them
# here cannot recover.  This mirrors the non-terminal codes emitted by
# ``adapters/connector/backend.py``; keep the two in sync.
_RETRYABLE_CODES = frozenset(
    {"backend_timeout", "backend_unavailable", "execution_in_progress"}
)

# Transport, auth, and malformed-response outages must never be permanently
# pinned to an idem_key; only terminal provider/connector outcomes are cached.
_NON_CACHEABLE_ERROR_CODES = _RETRYABLE_CODES | frozenset(
    {"backend_unauthorized", "invalid_backend_response"}
)


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential backoff for one side-effect class."""

    max_attempts: int = 3
    base_delay: float = 0.05
    max_delay: float = 1.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.base_delay < 0 or self.max_delay < 0:
            raise ValueError("retry delays must not be negative")

    def delay_after(self, attempt: int) -> float:
        """Delay after failed *attempt* (1-based), capped at ``max_delay``."""
        return min(self.base_delay * 2 ** (attempt - 1), self.max_delay)


@dataclass(frozen=True)
class ExecutorOptions:
    """Runtime options for one executor instance.

    Grouped so the constructor stays small and callers pass only what they
    change: per-class retry policies, an event sink, an async sleeper, and an
    optional idempotency ledger.
    """

    retry: Mapping[SideEffectClass, RetryPolicy] | None = None
    emit: EventEmitter | None = None
    sleep: Sleeper = asyncio.sleep
    ledger: IdempotencyLedger | None = None


class Executor:
    """Executes authorised calls and reports ``tool.*`` events."""

    def __init__(
        self,
        registry: ToolRegistryPort,
        connector: Connector,
        options: ExecutorOptions | None = None,
    ) -> None:
        options = options or ExecutorOptions()
        self._registry = registry
        self._connector = connector
        self._retry = {side_effect: RetryPolicy() for side_effect in SideEffectClass}
        if options.retry is not None:
            self._retry.update(options.retry)
        self._emit = options.emit
        self._sleep = options.sleep
        self._ledger = options.ledger

    async def execute(
        self,
        call: ToolCall,
        ctx: WorkspaceContext,
        scope: ExecutionScope,
        *,
        emit: EventEmitter | None = None,
    ) -> ToolOutcome:
        """Run *call* and return the outcome with attempt metadata.

        *emit* is an optional per-call sink for this run's ``tool.*`` events, so
        concurrent graph runs sharing one executor collect their own events.
        """
        spec = self._preflight(call)
        if isinstance(spec, ToolOutcome):
            return spec

        if scope.preview and spec.is_side_effecting:
            self._emit_started(call, spec, emit)
            outcome = ToolOutcome(
                call_id=call.call_id,
                tool_id=call.tool_id,
                side_effect_class=spec.side_effect_class,
                attempts=0,
                deduplicated=False,
                result=mock_preview_write(spec, call.arguments),
            )
            return self._record_outcome(call, spec, outcome, scope.initiated_by, emit)

        if not scope.preview:
            cached = await self._lookup(call, ctx)
            if cached is not None:
                self._emit_started(call, spec, emit)
                outcome = ToolOutcome(
                    call_id=call.call_id,
                    tool_id=call.tool_id,
                    side_effect_class=spec.side_effect_class,
                    attempts=0,
                    deduplicated=True,
                    result=cached,
                )
                return self._record_outcome(call, spec, outcome, scope.initiated_by, emit)

        request = ToolCallRequest.from_spec(spec, scope, call)
        self._emit_started(call, spec, emit)
        result, attempts = await self._call_with_retry(
            request, ctx, spec.side_effect_class
        )
        canonical_result = result
        deduplicated = False
        if not scope.preview and self._ledger is not None and _is_terminal(result):
            canonical_result, deduplicated = await self._store_and_reconcile(
                call, ctx, result
            )
        outcome = ToolOutcome(
            call_id=call.call_id,
            tool_id=call.tool_id,
            side_effect_class=spec.side_effect_class,
            attempts=attempts,
            deduplicated=deduplicated,
            result=canonical_result,
        )
        return self._record_outcome(call, spec, outcome, scope.initiated_by, emit)

    def _preflight(self, call: ToolCall) -> ToolSpec | ToolOutcome:
        spec = self._registry.get(call.tool_id)
        if spec is None:
            return _preflight_failure(
                call,
                SideEffectClass.READ_ONLY,
                "unknown_tool",
                f"unknown tool: {call.tool_id}",
            )
        if spec.deprecated:
            return _preflight_failure(
                call,
                spec.side_effect_class,
                "deprecated_tool",
                f"deprecated tool: {call.tool_id}",
            )
        if not call.idem_key.strip():
            return _preflight_failure(
                call,
                spec.side_effect_class,
                "invalid_idem_key",
                "idem_key is required for every tool call",
            )
        violations = self._registry.validate_args(call)
        if violations:
            return _preflight_failure(
                call,
                spec.side_effect_class,
                "invalid_arguments",
                "; ".join(violations),
            )
        return spec

    async def _call_with_retry(
        self,
        request: ToolCallRequest,
        ctx: WorkspaceContext,
        side_effect: SideEffectClass,
    ) -> tuple[ToolResult, int]:
        policy = self._retry[side_effect]
        attempts = 0
        while True:
            attempts += 1
            result = await self._connector.call(request, ctx)
            if not _should_retry(result, attempts, policy):
                return result, attempts
            await self._sleep(policy.delay_after(attempts))

    async def _lookup(self, call: ToolCall, ctx: WorkspaceContext) -> ToolResult | None:
        if self._ledger is None:
            return None
        try:
            return await self._ledger.get(ctx.workspace_id, call.idem_key)
        except CorruptLedgerEntryError:
            logger.error(
                "corrupt_ledger_entry workspace_id=%s call_id=%s",
                ctx.workspace_id,
                call.call_id,
            )
            return None
        except Exception as exc:  # noqa: BLE001 - fail open on ledger outage
            logger.warning(
                "idempotency ledger lookup failed: workspace_id=%s error=%s",
                ctx.workspace_id,
                type(exc).__name__,
            )
            return None

    async def _store_and_reconcile(
        self, call: ToolCall, ctx: WorkspaceContext, result: ToolResult
    ) -> tuple[ToolResult, bool]:
        if self._ledger is None:
            return result, False
        try:
            inserted = await self._ledger.put(ctx.workspace_id, call.idem_key, result)
            if inserted:
                return result, False
            winner = await self._ledger.get(ctx.workspace_id, call.idem_key)
            if winner is not None:
                return winner, True
            return result, False
        except CorruptLedgerEntryError:
            logger.error(
                "corrupt_ledger_entry workspace_id=%s call_id=%s",
                ctx.workspace_id,
                call.call_id,
            )
            return result, False
        except Exception as exc:  # noqa: BLE001 - fail open, never lose live tool result
            logger.warning(
                "idempotency ledger store failed: workspace_id=%s error=%s",
                ctx.workspace_id,
                type(exc).__name__,
            )
            return result, False

    def _record_outcome(
        self,
        call: ToolCall,
        spec: ToolSpec,
        outcome: ToolOutcome,
        initiated_by: str,
        emit: EventEmitter | None = None,
    ) -> ToolOutcome:
        call.outcome = outcome.result.model_dump(mode="json")
        self._emit_completed(outcome, spec, initiated_by, emit)
        return outcome

    # -- events -------------------------------------------------------------

    def _emit_started(
        self, call: ToolCall, spec: ToolSpec, emit: EventEmitter | None = None
    ) -> None:
        self._emit_event(
            EventType.TOOL_STARTED,
            {
                "call_id": call.call_id,
                "tool_id": call.tool_id,
                "tool_version": spec.version,
                "action": spec.tool_id,
                "integration": spec.connector_id,
                "params_summary": _params_summary(spec, call.arguments),
            },
            emit,
        )

    def _emit_completed(
        self,
        outcome: ToolOutcome,
        spec: ToolSpec,
        initiated_by: str,
        emit: EventEmitter | None = None,
    ) -> None:
        self._emit_event(
            EventType.TOOL_COMPLETED,
            {
                "call_id": outcome.call_id,
                "status": outcome.result.status,
                "result_summary": _summary(spec, outcome.result),
                "initiated_by": initiated_by,
            },
            emit,
        )

    def _emit_event(
        self,
        event_type: EventType,
        data: dict[str, Any],
        emit: EventEmitter | None = None,
    ) -> None:
        sinks = [self._emit]
        if emit is not None and emit is not self._emit:
            sinks.append(emit)
        for sink in sinks:
            if sink is None:
                continue
            try:
                sink(event_type, data)
            except Exception:  # noqa: BLE001 - a trace sink must not lose a tool result
                logger.exception(
                    "tool event sink failed: event_type=%s call_id=%s",
                    event_type,
                    data.get("call_id"),
                )


def _should_retry(result: ToolResult, attempts: int, policy: RetryPolicy) -> bool:
    return (
        result.status == "failed"
        and result.error is not None
        and result.error.retryable
        and result.error.code in _RETRYABLE_CODES
        and attempts < policy.max_attempts
    )


def _is_terminal(result: ToolResult) -> bool:
    if result.status == "succeeded":
        return True
    return (
        result.error is not None
        and not result.error.retryable
        and result.error.code not in _NON_CACHEABLE_ERROR_CODES
    )


def _preflight_failure(
    call: ToolCall,
    side_effect: SideEffectClass,
    code: str,
    message: str,
) -> ToolOutcome:
    result = ToolResult(
        status="failed",
        data=None,
        error=ToolError(code=code, message=message, retryable=False),
    )
    call.outcome = result.model_dump(mode="json")
    return ToolOutcome(
        call_id=call.call_id,
        tool_id=call.tool_id,
        side_effect_class=side_effect,
        attempts=0,
        result=result,
    )


# Keep the prior private name available to existing callers and tests.
_render = render_template


def _params_summary(spec: ToolSpec, arguments: Mapping[str, Any]) -> str:
    """Render the effect template, or list read-only arguments deterministically."""
    if spec.effect_summary:
        return render_template(spec.effect_summary, arguments)
    return ", ".join(f"{key}={value}" for key, value in sorted(arguments.items()))


def _summary(spec: ToolSpec, result: ToolResult) -> str:
    if result.status == "succeeded":
        data = result.data or {}
        if data.get("mocked") is True and spec.effect_summary:
            return f"[Preview] {render_template(spec.effect_summary, data)}"
        return render_template(spec.result_summary, data)
    return result.error.message if result.error is not None else ""


__all__ = [
    "EventEmitter",
    "Executor",
    "ExecutorOptions",
    "RetryPolicy",
]
