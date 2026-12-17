"""Planner port protocol (task 3.8, Design §4 & §5.1, ADR-0010).

Depends solely on ``felops.domain.plan`` and stdlib so the ``ports`` layer
remains free of LangChain, LangGraph, and vendor I/O imports.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from felops.domain.plan import PlanRequest, PlanResult


@runtime_checkable
class PlannerPort(Protocol):
    """Bounded execution planner over a sub-agent's effective tools."""

    async def plan(self, request: PlanRequest) -> PlanResult:
        """Create a bounded execution plan for the current turn."""
        ...


__all__ = ["PlannerPort"]
