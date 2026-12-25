"""Tests for the runtime-checkable intent router port."""

from __future__ import annotations

import pytest

from felops.domain.router import RouterRequest, RouterResult
from felops.ports.router import IntentRouterPort


class StubIntentRouter:
    async def classify(self, request: RouterRequest) -> RouterResult:
        return RouterResult(intent="greeting", model=f"stub:{request.agent_id}")


def test_intent_router_port_is_runtime_checkable() -> None:
    assert isinstance(StubIntentRouter(), IntentRouterPort)

    class MissingClassify:
        pass

    assert not isinstance(MissingClassify(), IntentRouterPort)


@pytest.mark.asyncio
async def test_conforming_stub_returns_router_result() -> None:
    request = RouterRequest(
        workspace_id="ws-1", agent_id="agent-1", user_message="hello"
    )

    result = await StubIntentRouter().classify(request)

    assert result == RouterResult(intent="greeting", model="stub:agent-1")
