"""Executor → BackendConnector → mock Backend seam tests (task 2.2 review).

``test_executor.py`` uses a scripted connector and ``test_backend_connector.py``
tests the adapter against the mock Backend.  These tests exercise the two
together over ASGI HTTP so the "Lookup runs" criterion is proven through the
real transport, and prove that a terminal provider failure is not retried with
the same ``idem_key`` (the Backend would replay the stored failure).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from mocks.mock_backend.app import MockBackendConfig, create_app

from felops.adapters.connector import BackendConnector, BackendConnectorConfig
from felops.domain.state import ToolCall
from felops.domain.tools import CatalogSnapshot, ExecutionScope
from felops.domain.workspace import WorkspaceContext
from felops.services.executor import Executor, ExecutorOptions
from felops.services.tool_registry import ToolRegistry, load_subagent_specs

_AI_TOKEN = "test-ai-token"
_BACKEND_TOKEN = "test-backend-token"
_CTX = WorkspaceContext(workspace_id="ws-1")
_SCOPE = ExecutionScope(agent_id="12", conversation_id="456")
_ROOT = Path(__file__).resolve().parents[3]
_CATALOG_PATH = _ROOT / "fixtures" / "catalog" / "catalog.json"
_MANIFEST_DIR = _ROOT / "config" / "subagents"


async def _noop_sleep(_delay: float) -> None:
    return None


def _registry() -> ToolRegistry:
    catalog = CatalogSnapshot.model_validate(
        json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    )
    return ToolRegistry(catalog, load_subagent_specs(_MANIFEST_DIR))


def _executor(connector: BackendConnector) -> Executor:
    return Executor(
        _registry(),
        connector,
        ExecutorOptions(sleep=_noop_sleep),
    )


@asynccontextmanager
async def _open_connector(
    *, max_running_polls: int = 3, **config: Any
) -> AsyncIterator[tuple[Any, BackendConnector]]:
    app = create_app(
        MockBackendConfig(
            ai_identity_token=_AI_TOKEN,
            backend_identity_token=_BACKEND_TOKEN,
            **config,
        )
    )
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://mock-backend",
    )
    connector = BackendConnector(
        BackendConnectorConfig(
            url="http://mock-backend",
            ai_identity_token=_AI_TOKEN,
            max_running_polls=max_running_polls,
            running_poll_interval=0.01,
        ),
        client=client,
        sleep=_noop_sleep,
    )
    try:
        yield app, connector
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_lookup_runs_through_the_real_connector_and_mock_backend() -> None:
    async with _open_connector() as (app, connector):
        call = ToolCall(
            call_id="call-lookup-1",
            tool_id="lookup_order",
            arguments={"order_number": "#1042"},
            idem_key="idem-lookup-1",
        )

        outcome = await _executor(connector).execute(call, _CTX, _SCOPE)

    assert outcome.result.status == "succeeded"
    assert outcome.result.data is not None
    assert outcome.result.data["tracking_number"] == "TRK8812"
    assert outcome.attempts == 1

    recorded = app.state.mock_backend.tool_calls
    assert len(recorded) == 1
    assert recorded[0]["toolId"] == "lookup_order"
    assert recorded[0]["connectorId"] == "shopify"
    assert recorded[0]["agentId"] == 12
    assert recorded[0]["conversationId"] == 456
    assert recorded[0]["idempotencyKey"] == "idem-lookup-1"


@pytest.mark.asyncio
async def test_recovers_a_non_terminal_execution_in_progress_through_the_connector() -> None:
    # The connector's own polls run out, so it returns a retryable
    # execution_in_progress.  The executor must retry the whole call with the
    # same idem_key, and the Backend then executes it instead of replaying 202.
    async with _open_connector(
        running_responses={"lookup_order": 2}, max_running_polls=1
    ) as (app, connector):
        call = ToolCall(
            call_id="call-lookup-retry",
            tool_id="lookup_order",
            arguments={"order_number": "#1042"},
            idem_key="idem-lookup-retry",
        )

        outcome = await _executor(connector).execute(call, _CTX, _SCOPE)

    assert outcome.result.status == "succeeded"
    assert outcome.result.data is not None
    assert outcome.result.data["tracking_number"] == "TRK8812"
    assert outcome.attempts == 2

    recorded = app.state.mock_backend.tool_calls
    assert len(recorded) == 3
    assert all(call["idempotencyKey"] == "idem-lookup-retry" for call in recorded)


@pytest.mark.asyncio
async def test_terminal_provider_failure_is_not_retried_with_the_same_key() -> None:
    failures = {
        "refund_order": {
            "code": "provider_error",
            "message": "Shopify provider failed.",
            "retryable": True,
        }
    }

    async with _open_connector(failures=failures) as (app, connector):
        call = ToolCall(
            call_id="call-refund-terminal",
            tool_id="refund_order",
            arguments={
                "order_number": "#1042",
                "amount": 120.0,
                "reason": "damaged_on_arrival",
            },
            idem_key="idem-refund-terminal",
        )

        outcome = await _executor(connector).execute(call, _CTX, _SCOPE)

    assert outcome.result.status == "failed"
    assert outcome.result.error is not None
    assert outcome.result.error.code == "provider_error"
    assert outcome.result.error.retryable is True
    assert outcome.attempts == 1

    # A retry with the same key would replay the stored failure, so the
    # executor must make exactly one Backend call.
    recorded = app.state.mock_backend.tool_calls
    assert len(recorded) == 1
    assert recorded[0]["idempotencyKey"] == "idem-refund-terminal"
