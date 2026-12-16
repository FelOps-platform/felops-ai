"""Shared plan clock and active-step failure helpers for orchestrator nodes."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from felops.domain.state import AgentState


def as_utc(value: datetime) -> datetime:
    """Normalize a naive or offset datetime to UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def utc_now(clock: Callable[[], datetime] | None) -> datetime:
    """Return the current UTC timestamp from ``clock`` or ``datetime.now``."""
    now = clock() if clock is not None else datetime.now(timezone.utc)
    return as_utc(now)


def has_active_running_step(state: AgentState) -> bool:
    """Return ``True`` when ``state.plan`` points at a ``"running"`` step."""
    if state.plan is None:
        return False
    current = state.plan.current_step()
    return current is not None and current.status == "running"


def fail_active_plan(state: AgentState) -> dict[str, Any]:
    """Mark an active ``"running"`` plan step failed and clear ``plan_started_at``."""
    if not has_active_running_step(state) or state.plan is None:
        return {}
    return {
        "plan": state.plan.mark_failed(),
        "plan_started_at": None,
    }
