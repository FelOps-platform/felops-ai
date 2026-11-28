"""Safe HTTP text fetching for ingestion."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

import httpx

from felops.domain.ingestion import IngestionError, IngestionErrorCode
from felops.services.ingestion.text import MAX_INGESTION_BYTES

Resolver = Callable[..., Any]


class HttpTextFetcher:
    """Fetch bounded UTF-8 text over HTTP while rejecting unsafe destinations."""

    def __init__(
        self,
        timeout_seconds: float = 15.0,
        max_bytes: int = MAX_INGESTION_BYTES,
        allowed_hosts: frozenset[str] | None = None,
        require_https: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
        resolver: Resolver | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self._timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes
        self.allowed_hosts = allowed_hosts
        self.require_https = require_https
        self.transport = transport
        self.resolver = resolver or socket.getaddrinfo

    @staticmethod
    def _fail(message: str, *, retryable: bool = False) -> IngestionError:
        return IngestionError(IngestionErrorCode.FETCH_FAILED, message, retryable)

    async def _resolve(self, host: str, port: int) -> list[str]:
        async def resolve() -> Any:
            if self.resolver is socket.getaddrinfo:
                return await asyncio.to_thread(
                    socket.getaddrinfo, host, port, type=socket.SOCK_STREAM
                )
            result = self.resolver(host, port, type=socket.SOCK_STREAM)
            if asyncio.iscoroutine(result) or hasattr(result, "__await__"):
                return await result
            return result

        try:
            result = await asyncio.wait_for(resolve(), timeout=self._timeout_seconds)
        except asyncio.TimeoutError as exc:
            raise self._fail("DNS resolution timed out", retryable=True) from exc
        except Exception as exc:
            raise self._fail("Unable to resolve host", retryable=True) from exc
        addresses: list[str] = []
        try:
            for entry in result:
                value = entry[4][0] if isinstance(entry, tuple) and len(entry) >= 5 else entry
                addresses.append(str(value))
            if not addresses:
                raise ValueError("no addresses")
            for address in addresses:
                ip = ipaddress.ip_address(address.split("%", 1)[0])
                if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
                    ip = ip.ipv4_mapped
                if (
                    ip.is_private
                    or ip.is_loopback
                    or ip.is_link_local
                    or ip.is_multicast
                    or ip.is_reserved
                    or ip.is_unspecified
                ):
                    raise self._fail("Host resolves to a prohibited IP address")
            return addresses
        except IngestionError:
            raise
        except Exception as exc:
            raise self._fail("Unable to validate resolved host") from exc

    async def fetch(self, ref: str) -> bytes:
        try:
            parsed = urlsplit(ref)
            host = parsed.hostname
            scheme = parsed.scheme.lower()
            if scheme not in ({"https"} if self.require_https else {"http", "https"}):
                raise self._fail("URL scheme is not allowed")
            if not host:
                raise self._fail("URL host is required")
            host = host.rstrip(".").lower()
            if self.allowed_hosts is not None and host not in {
                h.lower().rstrip(".") for h in self.allowed_hosts
            }:
                raise self._fail("Host is not allowed")
            port = parsed.port or (443 if scheme == "https" else 80)
            addresses = await self._resolve(host, port)
            timeout = httpx.Timeout(self.timeout_seconds)
            async with httpx.AsyncClient(
                follow_redirects=False, timeout=timeout, transport=self.transport
            ) as client:
                request_url = ref
                headers = {"Host": parsed.netloc}
                extensions = {}
                if self.transport is None:
                    validated_ip = ipaddress.ip_address(addresses[0].split("%", 1)[0])
                    target_url = httpx.URL(ref).copy_with(host=str(validated_ip))
                    request_url = str(target_url)
                    if scheme == "https":
                        extensions["sni_hostname"] = host
                request = client.build_request(
                    "GET", request_url, headers=headers, extensions=extensions
                )
                response = await client.send(request, stream=True)
                try:
                    if 300 <= response.status_code < 400:
                        raise self._fail("Redirects are not allowed")
                    if not 200 <= response.status_code < 300:
                        raise self._fail(
                            f"HTTP status {response.status_code}",
                            retryable=response.status_code >= 500
                            or response.status_code in (408, 429),
                        )
                    content_type = (
                        response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                    )
                    if content_type == "text/html" or not (
                        content_type.startswith("text/")
                        or content_type
                        in {
                            "application/json",
                            "application/xml",
                            "application/ xhtml+xml".replace(" ", ""),
                        }
                    ):
                        raise self._fail("Response is not a text content type")
                    charset = "utf-8"
                    for part in response.headers.get("content-type", "").split(";")[1:]:
                        if part.strip().lower().startswith("charset="):
                            charset = part.split("=", 1)[1].strip().strip("\"'").lower()
                    if charset not in {"utf-8", "utf8"}:
                        raise self._fail("Response charset must be UTF-8")
                    body = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(body) + len(chunk) > self.max_bytes:
                            raise IngestionError(
                                IngestionErrorCode.VALIDATION_ERROR, "Response exceeds maximum size"
                            )
                        body.extend(chunk)
                    return bytes(body)
                finally:
                    await response.aclose()
        except IngestionError:
            raise
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise self._fail("HTTP request failed", retryable=True) from exc
        except (ValueError, UnicodeError) as exc:
            raise self._fail("Invalid URL or response") from exc
