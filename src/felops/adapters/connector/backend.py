"""Backend REST implementation of the ``Connector`` port (§5.1, contract §4.1).

Every tool execution goes through the Backend API endpoint
``POST /internal/workspaces/{workspace_id}/tools/call`` authenticated with the
outbound ``AI_IDENTITY_TOKEN``.  Credentials, OAuth tokens, provider SDKs,
and MCP connections never leave the Backend.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx

from felops.domain.tools import SideEffectClass, ToolCallRequest, ToolError, ToolResult
from felops.domain.workspace import WorkspaceContext

logger = logging.getLogger(__name__)
Sleeper = Callable[[float], Awaitable[None]]


@dataclass(frozen=True)
class BackendConnectorConfig:
    """Connection and poll settings for ``BackendConnector``."""

    url: str
    ai_identity_token: str = field(repr=False)
    timeout: float = 10.0
    max_running_polls: int = 5
    running_poll_interval: float = 0.5

    def __post_init__(self) -> None:
        if not isinstance(self.url, str) or not self.url.strip():
            raise ValueError("Backend connector url is required")
        if not isinstance(self.ai_identity_token, str) or not self.ai_identity_token.strip():
            raise ValueError("Backend ai_identity_token is required")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        if self.max_running_polls < 0:
            raise ValueError("max_running_polls must not be negative")
        if self.running_poll_interval <= 0:
            raise ValueError("running_poll_interval must be positive")


class BackendConnector:
    """REST adapter speaking the Backend tool-call contract (§4.1)."""

    def __init__(
        self,
        config: BackendConnectorConfig,
        *,
        client: httpx.AsyncClient | None = None,
        sleep: Sleeper = asyncio.sleep,
    ) -> None:
        self._config = config
        self._base_url = config.url.strip().rstrip("/")
        self._client = client
        self._owns_client = client is None
        self._sleep = sleep

    async def call(
        self,
        request: ToolCallRequest,
        ctx: WorkspaceContext,
    ) -> ToolResult:
        """Invoke *request* on the Backend API under *ctx*."""
        _validate_call(request, ctx)
        url = _endpoint_url(self._base_url, ctx.workspace_id)
        payload = _build_payload(request)
        started = time.monotonic()
        result = await self._send_with_running_polls(url, payload)
        elapsed_ms = round((time.monotonic() - started) * 1000, 1)
        _log_tool_call(ctx, request, result, elapsed_ms)
        return result

    async def close(self) -> None:
        """Close the owned HTTP client (no-op if injected)."""
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    aclose = close

    def _client_or_create(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._config.timeout,
            )
        return self._client

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._config.ai_identity_token}",
            "Accept": "application/json",
        }

    async def _send_with_running_polls(
        self, url: str, payload: dict[str, Any]
    ) -> ToolResult:
        # Preserve the exact same payload and idempotencyKey across polls so
        # in-progress duplicates (202 running) never trigger a second execution.
        for attempt in range(self._config.max_running_polls + 1):
            response, error = await self._post(url, payload)
            if error is not None:
                return error
            assert response is not None
            if response.status_code != 202:
                return _parse_terminal_response(response)
            malformed = _check_running_202(response)
            if malformed is not None:
                return malformed
            if attempt >= self._config.max_running_polls:
                return _failure(
                    "execution_in_progress",
                    "Tool execution is still running on the Backend.",
                    retryable=True,
                )
            await self._sleep(self._config.running_poll_interval)
        return _failure(
            "execution_in_progress",
            "Tool execution is still running on the Backend.",
            retryable=True,
        )

    async def _post(
        self, url: str, payload: dict[str, Any]
    ) -> tuple[httpx.Response | None, ToolResult | None]:
        try:
            response = await self._client_or_create().post(
                url, json=payload, headers=self._headers()
            )
            return response, None
        except httpx.TimeoutException as exc:
            return None, _failure(
                "backend_timeout",
                f"Backend tool call timed out: {exc}",
                retryable=True,
            )
        except httpx.HTTPError as exc:
            return None, _failure(
                "backend_unavailable",
                f"Backend tool endpoint is unreachable: {exc}",
                retryable=True,
            )


def _log_tool_call(
    ctx: WorkspaceContext,
    request: ToolCallRequest,
    result: ToolResult,
    elapsed_ms: float,
) -> None:
    """Log sanitized, workspace-scoped tool-call metadata (never tokens or arguments)."""
    error_code = result.error.code if result.error is not None else None
    fields = {
        "workspace_id": ctx.workspace_id,
        "agent_id": request.agent_id,
        "call_id": request.call_id,
        "connector_id": request.connector_id,
        "tool_id": request.tool_id,
        "preview": request.preview,
        "status": result.status,
        "error_code": error_code,
        "elapsed_ms": elapsed_ms,
    }
    if result.status == "succeeded":
        logger.info(
            "backend tool call workspace_id=%s call_id=%s tool_id=%s status=%s elapsed_ms=%.1f",
            ctx.workspace_id,
            request.call_id,
            request.tool_id,
            result.status,
            elapsed_ms,
            extra=fields,
        )
    else:
        logger.warning(
            "backend tool call workspace_id=%s call_id=%s tool_id=%s "
            "status=%s error_code=%s elapsed_ms=%.1f",
            ctx.workspace_id,
            request.call_id,
            request.tool_id,
            result.status,
            error_code,
            elapsed_ms,
            extra=fields,
        )


def _validate_call(request: ToolCallRequest, ctx: WorkspaceContext) -> None:
    if not isinstance(ctx, WorkspaceContext):
        raise TypeError("ctx must be a WorkspaceContext")
    if not isinstance(request, ToolCallRequest):
        raise TypeError("request must be a ToolCallRequest")
    if not request.idem_key.strip():
        raise ValueError("idem_key is required for every connector call")
    if request.preview and request.side_effect_class is SideEffectClass.SIDE_EFFECTING:
        raise ValueError(
            "Preview side-effecting tool calls must be mocked and never sent to the Backend"
        )
    if not request.preview and not request.conversation_id:
        raise ValueError("conversation_id is required for non-preview tool calls")


def _to_wire_id(value: str) -> int | str:
    stripped = value.strip()
    if (
        stripped.isascii()
        and stripped.isdigit()
        and (stripped == "0" or not stripped.startswith("0"))
    ):
        return int(stripped)
    return stripped


def _endpoint_url(base_url: str, workspace_id: str) -> str:
    encoded = quote(workspace_id, safe="")
    return f"{base_url}/internal/workspaces/{encoded}/tools/call"


def _build_payload(request: ToolCallRequest) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "agentId": _to_wire_id(request.agent_id),
        "callId": request.call_id,
        "connectorId": request.connector_id,
        "toolId": request.tool_id,
        "arguments": dict(request.arguments),
        "idempotencyKey": request.idem_key,
    }
    if not request.preview and request.conversation_id is not None:
        payload["conversationId"] = _to_wire_id(request.conversation_id)
    return payload


def _failure(code: str, message: str, *, retryable: bool = False) -> ToolResult:
    return ToolResult(
        status="failed",
        data=None,
        error=ToolError(code=code, message=message, retryable=retryable),
    )


def _extract_execution(response: httpx.Response) -> Mapping[str, Any] | ToolResult:
    try:
        body = response.json()
    except ValueError as exc:
        return _failure(
            "invalid_backend_response",
            f"Backend returned invalid JSON: {exc}",
        )
    if not isinstance(body, Mapping):
        return _failure(
            "invalid_backend_response",
            "Backend response body must be a JSON object.",
        )
    data = body.get("data")
    execution = data.get("execution") if isinstance(data, Mapping) else None
    if not isinstance(execution, Mapping):
        return _failure(
            "invalid_backend_response",
            "Backend response is missing data.execution.",
        )
    return execution


def _check_running_202(response: httpx.Response) -> ToolResult | None:
    extracted = _extract_execution(response)
    if isinstance(extracted, ToolResult):
        return extracted
    if extracted.get("status") != "running":
        return _failure(
            "invalid_backend_response",
            "Backend 202 response must report execution status 'running'.",
        )
    return None


def _parse_terminal_response(response: httpx.Response) -> ToolResult:
    if response.status_code != 200:
        return _map_http_error(response)
    extracted = _extract_execution(response)
    if isinstance(extracted, ToolResult):
        return extracted
    status = extracted.get("status")
    if status == "succeeded":
        return _parse_success_execution(extracted)
    if status == "failed":
        return _parse_failed_execution(extracted)
    return _failure(
        "invalid_backend_response",
        f"Backend returned unsupported execution status {status!r}.",
    )


def _parse_success_execution(execution: Mapping[str, Any]) -> ToolResult:
    result = execution.get("result")
    if result is not None and not isinstance(result, Mapping):
        return _failure(
            "invalid_backend_response",
            "Backend succeeded execution result must be an object or null.",
        )
    return ToolResult(
        status="succeeded",
        data=dict(result) if isinstance(result, Mapping) else {},
        error=None,
    )


def _parse_failed_execution(execution: Mapping[str, Any]) -> ToolResult:
    error = execution.get("error")
    if not isinstance(error, Mapping):
        return _failure(
            "invalid_backend_response",
            "Backend failed execution is missing error details.",
        )
    code = error.get("code")
    message = error.get("message")
    if not isinstance(code, str) or not code.strip():
        return _failure(
            "invalid_backend_response",
            "Backend failed execution is missing error.code.",
        )
    if not isinstance(message, str) or not message.strip():
        return _failure(
            "invalid_backend_response",
            "Backend failed execution is missing error.message.",
        )
    return _failure(
        code.strip(),
        message.strip(),
        retryable=bool(error.get("retryable", False)),
    )


def _extract_http_detail(response: httpx.Response) -> str:
    default = f"Backend returned HTTP {response.status_code}."
    try:
        payload = response.json()
    except ValueError:
        return default
    if isinstance(payload, Mapping):
        detail = payload.get("detail") or payload.get("message")
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
        error = payload.get("error")
        if isinstance(error, Mapping) and isinstance(error.get("message"), str):
            msg = error["message"].strip()
            if msg:
                return msg
    return default


def _map_http_error(response: httpx.Response) -> ToolResult:
    status = response.status_code
    if status in (401, 403):
        return _failure(
            "backend_unauthorized",
            f"Backend rejected AI identity token (HTTP {status}).",
        )
    if status in (400, 404, 422):
        return _failure("invalid_tool_call", _extract_http_detail(response))
    if status in (408, 429) or status >= 500:
        return _failure(
            "backend_unavailable",
            _extract_http_detail(response),
            retryable=True,
        )
    return _failure(
        "invalid_backend_response",
        f"Unexpected HTTP {status} from Backend.",
    )


__all__ = ["BackendConnector", "BackendConnectorConfig", "Sleeper"]
