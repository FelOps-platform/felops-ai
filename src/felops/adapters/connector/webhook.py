"""Backend REST webhook sender (Contract §2, §9)."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from felops.adapters.connector.backend import BackendConnectorConfig
from felops.domain.events import EventEnvelope, serialize_webhook_payload

logger = logging.getLogger(__name__)
_MAX_ATTEMPT_TIMEOUT_SECONDS = 3.0


class BackendWebhookSender:
    """REST adapter delivering webhook envelopes to ``POST /webhooks/ai``."""

    def __init__(
        self,
        config: BackendConnectorConfig,
        *,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        timeout: float | None = None,
        max_attempts: int = 3,
        retry_interval: float = 0.25,
    ) -> None:
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError("max_attempts must be an integer >= 1")
        if (
            isinstance(retry_interval, bool)
            or not isinstance(retry_interval, (int, float))
            or not math.isfinite(retry_interval)
            or retry_interval < 0
        ):
            raise ValueError("retry_interval must be a finite number >= 0")

        if timeout is None:
            resolved_timeout = min(config.timeout, _MAX_ATTEMPT_TIMEOUT_SECONDS)
        else:
            if (
                isinstance(timeout, bool)
                or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout)
                or timeout <= 0
            ):
                raise ValueError("timeout must be a finite number > 0")
            resolved_timeout = float(timeout)

        self._config = config
        self._base_url = config.url.strip().rstrip("/")
        self._client = client
        self._owns_client = client is None
        self._sleep = sleep
        self._max_attempts = max_attempts
        self._retry_interval = float(retry_interval)
        self._attempt_timeout = resolved_timeout

    async def send(self, envelope: EventEnvelope) -> bool:
        """Deliver *envelope* with bounded retries; never raises on transport failures."""
        payload = serialize_webhook_payload(envelope)
        url = f"{self._base_url}/webhooks/ai"
        started = time.monotonic()

        for attempt in range(1, self._max_attempts + 1):
            try:
                response = await asyncio.wait_for(
                    self._post(url, payload),
                    timeout=self._attempt_timeout,
                )
            except (TimeoutError, httpx.TimeoutException, httpx.HTTPError) as exc:
                if attempt >= self._max_attempts:
                    elapsed_ms = round((time.monotonic() - started) * 1000, 1)
                    _log_failure(
                        logging.WARNING,
                        envelope,
                        status_code=None,
                        attempts=attempt,
                        elapsed_ms=elapsed_ms,
                        reason=type(exc).__name__,
                    )
                    return False
                await self._sleep(self._retry_interval * (2 ** (attempt - 1)))
                continue

            status = response.status_code
            if 200 <= status < 300:
                elapsed_ms = round((time.monotonic() - started) * 1000, 1)
                _log_success(envelope, status, attempt, elapsed_ms)
                return True

            if status in (408, 429) or status >= 500:
                if attempt < self._max_attempts:
                    await self._sleep(self._retry_interval * (2 ** (attempt - 1)))
                    continue
                elapsed_ms = round((time.monotonic() - started) * 1000, 1)
                _log_failure(
                    logging.WARNING,
                    envelope,
                    status_code=status,
                    attempts=attempt,
                    elapsed_ms=elapsed_ms,
                    reason="retry_exhausted",
                )
                return False

            elapsed_ms = round((time.monotonic() - started) * 1000, 1)
            _log_failure(
                logging.ERROR if status in (401, 403) else logging.WARNING,
                envelope,
                status_code=status,
                attempts=attempt,
                elapsed_ms=elapsed_ms,
                reason="http_error",
            )
            return False

        raise AssertionError("unreachable")  # pragma: no cover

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
                timeout=self._attempt_timeout,
            )
        return self._client

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._config.ai_identity_token}",
            "Accept": "application/json",
        }

    async def _post(self, url: str, payload: dict[str, Any]) -> httpx.Response:
        return await self._client_or_create().post(
            url,
            json=payload,
            headers=self._headers(),
        )


def _log_success(
    envelope: EventEnvelope,
    status_code: int,
    attempts: int,
    elapsed_ms: float,
) -> None:
    logger.info(
        "backend webhook sent event_id=%s event_type=%s workspace_id=%s "
        "status_code=%d attempts=%d elapsed_ms=%.1f",
        envelope.event_id,
        envelope.type.value,
        envelope.workspace_id,
        status_code,
        attempts,
        elapsed_ms,
        extra={
            "event_id": envelope.event_id,
            "event_type": envelope.type.value,
            "workspace_id": envelope.workspace_id,
            "status_code": status_code,
            "attempts": attempts,
            "elapsed_ms": elapsed_ms,
        },
    )


def _log_failure(
    level: int,
    envelope: EventEnvelope,
    *,
    status_code: int | None,
    attempts: int,
    elapsed_ms: float,
    reason: str,
) -> None:
    logger.log(
        level,
        "backend webhook failed event_id=%s event_type=%s workspace_id=%s "
        "status_code=%s attempts=%d elapsed_ms=%.1f reason=%s",
        envelope.event_id,
        envelope.type.value,
        envelope.workspace_id,
        status_code,
        attempts,
        elapsed_ms,
        reason,
        extra={
            "event_id": envelope.event_id,
            "event_type": envelope.type.value,
            "workspace_id": envelope.workspace_id,
            "status_code": status_code,
            "attempts": attempts,
            "elapsed_ms": elapsed_ms,
            "reason": reason,
        },
    )


__all__ = ["BackendWebhookSender"]
