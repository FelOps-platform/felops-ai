"""Safe HTTP source fetching for text and binary ingestion documents."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import urlsplit

import httpx

from felops.domain.ingestion import IngestionError, IngestionErrorCode, SourceType

DEFAULT_MAX_INGESTION_BYTES = 1_048_576
DEFAULT_MAX_PDF_BYTES = 20 * 1024 * 1024
_SPECIAL_BLOCKED = tuple(
    ipaddress.ip_network(network)
    for network in (
        "100.64.0.0/10",
        "192.0.0.0/24",
        "192.88.99.0/24",
        "64:ff9b::/96",
        "64:ff9b:1::/48",
        "2002::/16",
    )
)
_TEXT_SUFFIXES = {".txt", ".text", ".md", ".csv", ".tsv", ".log"}
_PDF_SUFFIXES = {".pdf"}
_PDF_CONTENT_TYPES = {"application/pdf"}
_OCTET_CONTENT_TYPES = {"application/octet-stream", "binary/octet-stream"}

Resolver = Callable[..., Any]


def _prohibited(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return (not ip.is_global) or ip.is_multicast or any(
        ip in network for network in _SPECIAL_BLOCKED
    )


class HttpTextFetcher:
    """Fetch bounded text or binary documents over HTTP while rejecting unsafe destinations."""

    def __init__(
        self,
        timeout_seconds: float = 15.0,
        max_bytes: int = DEFAULT_MAX_INGESTION_BYTES,
        allowed_hosts: frozenset[str] | None = None,
        allow_private_hosts: frozenset[str] = frozenset(),
        allowed_content_types: frozenset[str] = frozenset(),
        require_https: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
        resolver: Resolver | None = None,
        max_pdf_bytes: int = DEFAULT_MAX_PDF_BYTES,
    ) -> None:
        if max_bytes <= 0 or max_pdf_bytes <= 0:
            raise ValueError("max_bytes and max_pdf_bytes must be positive")
        self.timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes
        self.max_pdf_bytes = max_pdf_bytes
        self.allowed_hosts = (
            {h.lower().rstrip(".") for h in allowed_hosts}
            if allowed_hosts is not None
            else None
        )
        self.allow_private_hosts = {h.lower().rstrip(".") for h in allow_private_hosts}
        if self.allow_private_hosts and (
            self.allowed_hosts is None
            or not self.allow_private_hosts.issubset(self.allowed_hosts)
        ):
            raise ValueError("allow_private_hosts must be a subset of allowed_hosts")
        self.allowed_content_types = {
            value.lower().split(";", 1)[0].strip()
            for value in allowed_content_types
        }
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

        dns_failure: IngestionError | None = None
        try:
            result = await asyncio.wait_for(resolve(), timeout=self.timeout_seconds)
        except asyncio.TimeoutError:
            dns_failure = self._fail("DNS resolution timed out", retryable=True)
        except Exception:
            dns_failure = self._fail("Unable to resolve host", retryable=True)
        if dns_failure is not None:
            raise dns_failure from None
        addresses: list[str] = []
        validation_failure: IngestionError | None = None
        try:
            for entry in result:
                value = entry[4][0] if isinstance(entry, tuple) and len(entry) >= 5 else entry
                addresses.append(str(value))
            if not addresses:
                raise ValueError("no addresses")
            for address in addresses:
                ip = ipaddress.ip_address(address.split("%", 1)[0])
                if host not in self.allow_private_hosts and _prohibited(ip):
                    raise self._fail("Host resolves to a prohibited IP address")
            return addresses
        except IngestionError:
            raise
        except Exception:
            validation_failure = self._fail("Unable to validate resolved host")
        if validation_failure is not None:
            raise validation_failure from None
        raise AssertionError("unreachable")

    def _validate_response_headers(
        self,
        *,
        raw_content_type: str,
        path_suffix: str,
        source_type: SourceType,
    ) -> int:
        content_type = raw_content_type.split(";", 1)[0].strip().lower()
        if source_type is SourceType.PDF:
            if content_type in _OCTET_CONTENT_TYPES:
                accepted = path_suffix in _PDF_SUFFIXES
            else:
                accepted = (
                    content_type in _PDF_CONTENT_TYPES
                    or content_type in self.allowed_content_types
                )
            if not accepted:
                raise self._fail("Response is not a PDF content type")
            return self.max_pdf_bytes

        if source_type is not SourceType.TXT:
            raise IngestionError(
                IngestionErrorCode.UNSUPPORTED_TYPE,
                f"Unsupported fetch source type: {source_type.value}",
            )

        if content_type in _OCTET_CONTENT_TYPES:
            accepted = path_suffix in _TEXT_SUFFIXES
        else:
            accepted = (
                content_type.startswith("text/")
                or content_type in {
                    "application/json",
                    "application/xml",
                    "application/xhtml+xml",
                }
                or content_type in self.allowed_content_types
            )
        if content_type == "text/html" or not accepted:
            raise self._fail("Response is not a text content type")
        charset = "utf-8"
        for part in raw_content_type.split(";")[1:]:
            if part.strip().lower().startswith("charset="):
                charset = part.split("=", 1)[1].strip().strip("\"'").lower()
        if charset not in {"utf-8", "utf8"}:
            raise self._fail("Response charset must be UTF-8")
        return self.max_bytes

    async def fetch(
        self,
        ref: str,
        *,
        source_type: SourceType = SourceType.TXT,
    ) -> bytes:
        failure: IngestionError | None = None
        try:
            parsed = urlsplit(ref)
            if parsed.username is not None or parsed.password is not None:
                raise self._fail("URL credentials are not allowed")
            host = parsed.hostname
            scheme = parsed.scheme.lower()
            if scheme not in ({"https"} if self.require_https else {"http", "https"}):
                raise self._fail("URL scheme is not allowed")
            if not host:
                raise self._fail("URL host is required")
            host = host.rstrip(".").lower()
            if self.allowed_hosts is not None and host not in self.allowed_hosts:
                raise self._fail("Host is not allowed")
            port = parsed.port or (443 if scheme == "https" else 80)
            addresses = await self._resolve(host, port)
            timeout = httpx.Timeout(self.timeout_seconds)
            parsed_url = httpx.URL(ref)
            raw_host = parsed_url.raw_host.decode("ascii")
            host_header = f"[{raw_host}]" if ":" in raw_host else raw_host
            if parsed.port is not None and parsed.port != (443 if scheme == "https" else 80):
                host_header = f"{host_header}:{parsed.port}"
            async with httpx.AsyncClient(
                follow_redirects=False,
                timeout=timeout,
                transport=self.transport,
                trust_env=False,
            ) as client:
                request_url = ref
                headers = {"Host": host_header, "Accept-Encoding": "identity"}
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
                    content_encoding = response.headers.get("content-encoding", "").strip().lower()
                    if content_encoding and content_encoding != "identity":
                        raise self._fail(
                            "Compressed responses are not supported",
                            retryable=False,
                        )
                    max_limit = self._validate_response_headers(
                        raw_content_type=response.headers.get("content-type", ""),
                        path_suffix=PurePosixPath(parsed.path).suffix.lower(),
                        source_type=source_type,
                    )
                    body = bytearray()
                    chunk_iter = (
                        response.aiter_bytes()
                        if hasattr(response, "_content")
                        else response.aiter_raw()
                    )
                    async for chunk in chunk_iter:
                        if len(body) + len(chunk) > max_limit:
                            raise IngestionError(
                                IngestionErrorCode.VALIDATION_ERROR, "Response exceeds maximum size"
                            )
                        body.extend(chunk)
                    return bytes(body)
                finally:
                    await response.aclose()
        except IngestionError:
            raise
        except httpx.DecodingError:
            failure = self._fail("Response decoding failed", retryable=False)
        except (
            httpx.TimeoutException,
            httpx.TransportError,
            httpx.RequestError,
            httpx.StreamError,
        ):
            failure = self._fail("HTTP request failed", retryable=True)
        except (ValueError, httpx.InvalidURL):
            failure = self._fail("Invalid URL or response")
        raise failure from None


HttpSourceFetcher = HttpTextFetcher
