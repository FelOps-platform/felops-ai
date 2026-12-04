"""Executor v0 (task 2.2, §4 Executor).

Runs an authorised call through the ``Connector`` port, emits the
``tool.started`` / ``tool.completed`` events and retries transient failures with
simple exponential backoff.

Retry policy is selected by the tool's ``side_effect_class``.  Both reads and
writes carry the same ``idem_key`` on every attempt (the finalized contract
requires a key for every call), so a retry cannot duplicate a write: the
backend's ``UNIQUE (workspace_id, idempotency_key)`` suppresses it.  The split
lets callers tune reads and writes independently without changing the call
path.

Pre-flight failures (unknown tool, blank idempotency key) never reach the
connector and emit no ``tool.*`` events; they are returned as structured
``ToolResult`` failures like any other execution error.
"""

from __future__ import annotations

import asyncio
import logging
import re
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
)
from felops.domain.workspace import WorkspaceContext
from felops.ports.connector import Connector
from felops.services.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)

EventEmitter = Callable[[EventType, dict[str, Any]], None]
Sleeper = Callable[[float], Awaitable[None]]
DEFAULT_EXECUTION_SCOPE = ExecutionScope(agent_id="default", conversation_id="default")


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
    change: per-class retry policies, an event sink and an async sleeper.
    """

    retry: Mapping[SideEffectClass, RetryPolicy] | None = None
    emit: EventEmitter | None = None
    sleep: Sleeper = asyncio.sleep


class Executor:
    """Executes authorised calls and reports ``tool.*`` events."""

    def __init__(
        self,
        registry: ToolRegistry,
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

    async def execute(
        self,
        call: ToolCall,
        ctx: WorkspaceContext,
        scope: ExecutionScope | None = None,
    ) -> ToolOutcome:
        """Run *call* and return the outcome with attempt metadata."""
        spec = self._preflight(call)
        if isinstance(spec, ToolOutcome):
            return spec

        resolved_scope = scope if scope is not None else DEFAULT_EXECUTION_SCOPE
        if resolved_scope.preview and spec.is_side_effecting:
            self._emit_started(call, spec)
            outcome = ToolOutcome(
                call_id=call.call_id,
                tool_id=call.tool_id,
                side_effect_class=spec.side_effect_class,
                attempts=0,
                result=mock_preview_write(spec, call.arguments),
            )
            return self._record_outcome(call, spec, outcome, resolved_scope.initiated_by)

        request = ToolCallRequest.from_spec(spec, resolved_scope, call)
        self._emit_started(call, spec)
        result, attempts = await self._call_with_retry(
            request, ctx, spec.side_effect_class
        )
        outcome = ToolOutcome(
            call_id=call.call_id,
            tool_id=call.tool_id,
            side_effect_class=spec.side_effect_class,
            attempts=attempts,
            result=result,
        )
        return self._record_outcome(call, spec, outcome, resolved_scope.initiated_by)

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

    def _record_outcome(
        self,
        call: ToolCall,
        spec: ToolSpec,
        outcome: ToolOutcome,
        initiated_by: str,
    ) -> ToolOutcome:
        call.outcome = outcome.result.model_dump(mode="json")
        self._emit_completed(outcome, spec, initiated_by)
        return outcome

    # -- events -------------------------------------------------------------

    def _emit_started(self, call: ToolCall, spec: ToolSpec) -> None:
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
        )

    def _emit_completed(
        self, outcome: ToolOutcome, spec: ToolSpec, initiated_by: str
    ) -> None:
        self._emit_event(
            EventType.TOOL_COMPLETED,
            {
                "call_id": outcome.call_id,
                "status": outcome.result.status,
                "result_summary": _summary(spec, outcome.result),
                "initiated_by": initiated_by,
            },
        )

    def _emit_event(self, event_type: EventType, data: dict[str, Any]) -> None:
        if self._emit is not None:
            self._emit(event_type, data)


def _should_retry(result: ToolResult, attempts: int, policy: RetryPolicy) -> bool:
    return (
        result.status == "failed"
        and result.error is not None
        and result.error.retryable
        and attempts < policy.max_attempts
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


_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _render(template: str | None, values: Mapping[str, Any]) -> str:
    """Substitute flat ``{field}`` placeholders and leave everything else.

    Templates are backend-owned strings, so dotted paths, indexing and format
    specs are not evaluated: they stay literal instead of reaching into Python
    objects or raising after a side-effecting call has already run.
    """
    if not template:
        return ""
    return _PLACEHOLDER.sub(
        lambda match: (
            str(values[match.group(1)])
            if match.group(1) in values
            else match.group(0)
        ),
        template,
    )


def _params_summary(spec: ToolSpec, arguments: Mapping[str, Any]) -> str:
    """Render the effect template, or list read-only arguments deterministically."""
    if spec.effect_summary:
        return _render(spec.effect_summary, arguments)
    return ", ".join(f"{key}={value}" for key, value in sorted(arguments.items()))


def _summary(spec: ToolSpec, result: ToolResult) -> str:
    if result.status == "succeeded":
        data = result.data or {}
        if data.get("mocked") is True and spec.effect_summary:
            return f"[Preview] {_render(spec.effect_summary, data)}"
        return _render(spec.result_summary, data)
    return result.error.message if result.error is not None else ""


__all__ = [
    "DEFAULT_EXECUTION_SCOPE",
    "EventEmitter",
    "Executor",
    "ExecutorOptions",
    "RetryPolicy",
]
