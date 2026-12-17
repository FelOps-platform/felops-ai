"""Backend REST implementation of the ``CatalogSource`` port (§4.3, §7).

Pulls the full system tool catalog from ``GET /catalog?full=true`` authenticated
with the outbound ``AI_IDENTITY_TOKEN``.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable, Mapping

import httpx
from pydantic import ValidationError

from felops.adapters.connector.backend import BackendConnectorConfig
from felops.domain.tools import CatalogSnapshot
from felops.ports.tools import CatalogFetchError

logger = logging.getLogger(__name__)
_MAX_OWNED_CLIENT_TIMEOUT_SECONDS = 3.0


class BackendCatalogClient:
    """REST adapter pulling the full Backend catalog snapshot (§4.3, §7)."""

    def __init__(
        self,
        config: BackendConnectorConfig,
        *,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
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

        self._config = config
        self._base_url = config.url.strip().rstrip("/")
        self._client = client
        self._owns_client = client is None
        self._sleep = sleep
        self._max_attempts = max_attempts
        self._retry_interval = float(retry_interval)
        self._attempt_timeout = min(self._config.timeout, _MAX_OWNED_CLIENT_TIMEOUT_SECONDS)
        if self._config.timeout > _MAX_OWNED_CLIENT_TIMEOUT_SECONDS:
            logger.info(
                "Backend catalog client capping attempt timeout from %.1fs to %.1fs.",
                self._config.timeout,
                self._attempt_timeout,
            )

    async def fetch_catalog(self) -> CatalogSnapshot:
        """Fetch and validate the full system catalog from ``GET /catalog?full=true``."""
        url = f"{self._base_url}/catalog"
        started = time.monotonic()

        for attempt in range(1, self._max_attempts + 1):
            try:
                response = await asyncio.wait_for(
                    self._get_catalog(url),
                    timeout=self._attempt_timeout,
                )
                snapshot = _parse_catalog_response(response)
            except TimeoutError as exc:
                err = CatalogFetchError(
                    "Backend catalog request timed out.",
                    retryable=True,
                )
                if attempt >= self._max_attempts:
                    elapsed_ms = round((time.monotonic() - started) * 1000, 1)
                    _log_catalog_failure(err, attempt, elapsed_ms)
                    raise err from exc
                await self._sleep(self._retry_interval)
                continue
            except CatalogFetchError as exc:
                if not exc.retryable or attempt >= self._max_attempts:
                    elapsed_ms = round((time.monotonic() - started) * 1000, 1)
                    _log_catalog_failure(exc, attempt, elapsed_ms)
                    raise
                await self._sleep(self._retry_interval)
                continue

            elapsed_ms = round((time.monotonic() - started) * 1000, 1)
            _log_catalog_success(attempt, len(snapshot.tools), elapsed_ms)
            return snapshot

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

    async def _get_catalog(self, url: str) -> httpx.Response:
        try:
            return await self._client_or_create().get(
                url,
                params={"full": "true"},
                headers=self._headers(),
            )
        except httpx.TimeoutException as exc:
            raise CatalogFetchError(
                "Backend catalog request timed out.",
                retryable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise CatalogFetchError(
                "Backend catalog request failed.",
                retryable=True,
            ) from exc


def _parse_catalog_response(response: httpx.Response) -> CatalogSnapshot:
    status = response.status_code
    if status != 200:
        raise _http_status_error(status)

    try:
        body = response.json()
    except ValueError as exc:
        raise CatalogFetchError(
            "Backend returned an invalid catalog snapshot.",
            retryable=False,
            status_code=200,
        ) from exc

    if not isinstance(body, Mapping):
        raise CatalogFetchError(
            "Backend returned an invalid catalog snapshot.",
            retryable=False,
            status_code=200,
        )

    try:
        return CatalogSnapshot.model_validate(body)
    except ValidationError as exc:
        raise CatalogFetchError(
            "Backend returned an invalid catalog snapshot.",
            retryable=False,
            status_code=200,
        ) from exc


def _http_status_error(status: int) -> CatalogFetchError:
    if status in (401, 403):
        return CatalogFetchError(
            "Backend rejected AI identity token.",
            retryable=False,
            status_code=status,
        )
    if status in (408, 429) or status >= 500:
        return CatalogFetchError(
            f"Backend catalog request failed with HTTP {status}.",
            retryable=True,
            status_code=status,
        )
    return CatalogFetchError(
        f"Backend catalog request failed with HTTP {status}.",
        retryable=False,
        status_code=status,
    )


def _log_catalog_success(attempts: int, tool_count: int, elapsed_ms: float) -> None:
    logger.info(
        "backend catalog fetch status_code=200 attempts=%d tool_count=%d elapsed_ms=%.1f",
        attempts,
        tool_count,
        elapsed_ms,
        extra={
            "status_code": 200,
            "attempts": attempts,
            "tool_count": tool_count,
            "elapsed_ms": elapsed_ms,
        },
    )


def _log_catalog_failure(error: CatalogFetchError, attempts: int, elapsed_ms: float) -> None:
    logger.warning(
        "backend catalog fetch failed status_code=%s attempts=%d elapsed_ms=%.1f",
        error.status_code,
        attempts,
        elapsed_ms,
        extra={
            "status_code": error.status_code,
            "attempts": attempts,
            "elapsed_ms": elapsed_ms,
        },
    )


__all__ = ["BackendCatalogClient"]
