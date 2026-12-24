"""Intent router port (Task 4.7, ADR-0013)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from felops.domain.router import RouterRequest, RouterResult


@runtime_checkable
class IntentRouterPort(Protocol):
    """Intent classifier port over a bounded turn request (Task 4.7, ADR-0013)."""

    async def classify(self, request: RouterRequest) -> RouterResult:
        """Classify the latest customer turn into a canonical intent."""
        ...


__all__ = ["IntentRouterPort"]
