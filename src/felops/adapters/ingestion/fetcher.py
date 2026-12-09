"""Safe HTTP source fetching for text and binary ingestion documents."""

from __future__ import annotations

import asyncio
import inspect
import ipaddress
import math
import socket
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import unquote, urlsplit

import httpx

from felops.domain.ingestion import IngestionError, IngestionErrorCode, SourceType

DEFAULT_MAX_INGESTION_BYTES = 1_048_576
DEFAULT_MAX_PDF_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_DOCX_BYTES = 20 * 1024 * 1024
_SPECIAL_BLOCKED = tuple(
    ipaddress.ip_network(network)
    for network in (
        "100.64.0.0/10",
        "192.0.0.0/24",
        "192.88.99.0/24",
        "::/96",
        "::ffff:0:0:0/96",
        "100::/64",
        "64:ff9b::/96",
        "64:ff9b:1::/48",
        "2001::/32",
        "2002::/16",
    )
)
_SUPPORTED_SOURCE_TYPES = frozenset({SourceType.TXT, SourceType.PDF, SourceType.DOCX})
_TEXT_SUFFIXES = {".txt", ".text", ".md", ".csv", ".tsv", ".log"}
_TEXT_EXPLICIT_TYPES = frozenset(
    {"application/json", "application/xml", "application/xhtml+xml"}
)
_PDF_SUFFIXES = {".pdf"}
_PDF_CONTENT_TYPES = {"application/pdf"}
_OCTET_CONTENT_TYPES = {"application/octet-stream", "binary/octet-stream"}
_PDF_MAGIC = b"%PDF-"
_PDF_MAGIC_WINDOW = 1024
_DOCX_SUFFIXES = {".docx"}
_DOCX_CONTENT_TYPES = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
# Some object stores label DOCX uploads as generic ZIP archives.
_ZIP_CONTENT_TYPES = {"application/zip", "application/x-zip-compressed"}
_ZIP_MAGIC = b"PK\x03\x04"
_BINARY_CONTENT_TYPES = frozenset(_PDF_CONTENT_TYPES | _DOCX_CONTENT_TYPES)

# (magic bytes, search window from offset 0, label) for binary source types.
_MAGIC_RULES: dict[SourceType, tuple[bytes, int, str]] = {
    SourceType.PDF: (_PDF_MAGIC, _PDF_MAGIC_WINDOW, "PDF"),
    SourceType.DOCX: (_ZIP_MAGIC, len(_ZIP_MAGIC), "DOCX"),
}

Resolver = Callable[..., Any]


def _prohibited(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return (not ip.is_global) or ip.is_multicast or any(
        ip in network for network in _SPECIAL_BLOCKED
    )


def _has_disposition_suffix(content_disposition: str, suffixes: set[str]) -> bool:
    for part in content_disposition.split(";")[1:]:
        key, sep, value = part.strip().partition("=")
        if not sep:
            continue
        key_lower = key.strip().lower()
        cleaned = value.strip().strip("\"'")
        if key_lower == "filename*":
            if "''" in cleaned:
                cleaned = cleaned.split("''", 1)[1]
            cleaned = unquote(cleaned)
            if PurePosixPath(cleaned).suffix.lower() in suffixes:
                return True
        elif key_lower == "filename":
            if PurePosixPath(cleaned).suffix.lower() in suffixes:
                return True
    return False


class HttpSourceFetcher:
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
        total_timeout_seconds: float | None = None,
        max_docx_bytes: int = DEFAULT_MAX_DOCX_BYTES,
    ) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a positive finite number")
        resolved_total = (
            max(timeout_seconds * 4.0, 60.0)
            if total_timeout_seconds is None
            else total_timeout_seconds
        )
        if (
            isinstance(resolved_total, bool)
            or not math.isfinite(resolved_total)
            or resolved_total <= 0
        ):
            raise ValueError("total_timeout_seconds must be a positive finite number")
        if max_bytes <= 0 or max_pdf_bytes <= 0 or max_docx_bytes <= 0:
            raise ValueError("max_bytes, max_pdf_bytes, and max_docx_bytes must be positive")
        self.timeout_seconds = timeout_seconds
        self.total_timeout_seconds = resolved_total
        self.max_bytes = max_bytes
        self.max_pdf_bytes = max_pdf_bytes
        self.max_docx_bytes = max_docx_bytes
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
            if inspect.iscoroutinefunction(self.resolver) or (
                callable(self.resolver) and inspect.iscoroutinefunction(self.resolver.__call__)
            ):
                return await self.resolver(host, port, type=socket.SOCK_STREAM)
            result = await asyncio.to_thread(
                self.resolver, host, port, type=socket.SOCK_STREAM
            )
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
        content_disposition: str = "",
    ) -> tuple[int, bool]:
        content_type = raw_content_type.split(";", 1)[0].strip().lower()
        if source_type is SourceType.PDF:
            if content_type in _OCTET_CONTENT_TYPES:
                pdf_hint = (
                    path_suffix in _PDF_SUFFIXES
                    or _has_disposition_suffix(content_disposition, _PDF_SUFFIXES)
                )
                return self.max_pdf_bytes, pdf_hint
            if content_type.startswith("text/") or content_type in _TEXT_EXPLICIT_TYPES:
                raise self._fail("Response is not a PDF content type")
            accepted = (
                content_type in _PDF_CONTENT_TYPES
                or content_type in self.allowed_content_types
            )
            if not accepted:
                raise self._fail("Response is not a PDF content type")
            return self.max_pdf_bytes, True

        if source_type is SourceType.DOCX:
            if content_type in _OCTET_CONTENT_TYPES or content_type in _ZIP_CONTENT_TYPES:
                docx_hint = (
                    path_suffix in _DOCX_SUFFIXES
                    or _has_disposition_suffix(content_disposition, _DOCX_SUFFIXES)
                )
                if content_type in _ZIP_CONTENT_TYPES and not docx_hint:
                    raise self._fail("Response is not a DOCX content type")
                return self.max_docx_bytes, docx_hint
            if content_type.startswith("text/") or content_type in _TEXT_EXPLICIT_TYPES:
                raise self._fail("Response is not a DOCX content type")
            accepted = (
                content_type in _DOCX_CONTENT_TYPES
                or content_type in self.allowed_content_types
            )
            if not accepted:
                raise self._fail("Response is not a DOCX content type")
            return self.max_docx_bytes, True

        if source_type is not SourceType.TXT:
            raise IngestionError(
                IngestionErrorCode.UNSUPPORTED_TYPE,
                "Unsupported source type",
            )

        if content_type in _OCTET_CONTENT_TYPES:
            accepted = path_suffix in _TEXT_SUFFIXES
        else:
            accepted = (
                content_type.startswith("text/")
                or content_type in _TEXT_EXPLICIT_TYPES
                or (
                    content_type in self.allowed_content_types
                    and content_type not in _BINARY_CONTENT_TYPES
                )
            )
        if content_type == "text/html" or not accepted:
            raise self._fail("Response is not a text content type")
        charset = "utf-8"
        for part in raw_content_type.split(";")[1:]:
            if part.strip().lower().startswith("charset="):
                charset = part.split("=", 1)[1].strip().strip("\"'").lower()
        if charset not in {"utf-8", "utf8"}:
            raise self._fail("Response charset must be UTF-8")
        return self.max_bytes, False

    @staticmethod
    def _validate_content_length(raw_content_length: str | None, max_limit: int) -> None:
        if raw_content_length is None:
            return
        try:
            declared = int(raw_content_length.strip())
        except ValueError:
            return
        if declared > max_limit:
            raise IngestionError(
                IngestionErrorCode.VALIDATION_ERROR,
                "Response exceeds maximum size",
            )

    def _validate_url(self, ref: str) -> tuple[str, str, str, int, int | None]:
        if not ref or ref != ref.strip() or any(ord(c) < 0x20 or ord(c) == 0x7F for c in ref):
            raise self._fail("Invalid URL or response")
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
        default_port = 443 if scheme == "https" else 80
        parsed_port = parsed.port
        if parsed_port is not None:
            if parsed_port == 0:
                raise self._fail("Invalid URL port")
            port = parsed_port
        else:
            port = default_port
        path_suffix = PurePosixPath(parsed.path).suffix.lower()
        return scheme, host, path_suffix, port, parsed_port

    async def _send_request(
        self,
        client: httpx.AsyncClient,
        ref: str,
        scheme: str,
        headers: dict[str, str],
        addresses: list[str],
    ) -> httpx.Response:
        if self.transport is not None:
            request = client.build_request("GET", ref, headers=headers, extensions={})
            return await client.send(request, stream=True)

        parsed_url = httpx.URL(ref)
        raw_host = parsed_url.raw_host.decode("ascii").rstrip(".")
        unique_addresses = list(dict.fromkeys(addresses))
        for idx, address in enumerate(unique_addresses):
            validated_ip = ipaddress.ip_address(address.split("%", 1)[0])
            target_url = parsed_url.copy_with(host=str(validated_ip))
            extensions = {"sni_hostname": raw_host} if scheme == "https" else {}
            request = client.build_request(
                "GET", str(target_url), headers=headers, extensions=extensions
            )
            try:
                return await client.send(request, stream=True)
            except (httpx.ConnectError, OSError):
                if idx == len(unique_addresses) - 1:
                    raise
        raise AssertionError("unreachable")

    async def _read_bounded_body(
        self,
        *,
        response: httpx.Response,
        source_type: SourceType,
        max_limit: int,
        type_hint_present: bool,
    ) -> bytes:
        body = bytearray()
        magic_rule = _MAGIC_RULES.get(source_type)
        magic_checked = magic_rule is None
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
            if not magic_checked:
                assert magic_rule is not None
                magic, window, label = magic_rule
                if magic in body[:window]:
                    magic_checked = True
                elif len(body) >= window:
                    raise self._magic_failure(label, hint_present=type_hint_present)
        if not magic_checked:
            assert magic_rule is not None
            raise self._magic_failure(magic_rule[2], hint_present=type_hint_present)
        return bytes(body)

    @classmethod
    def _magic_failure(cls, label: str, *, hint_present: bool) -> IngestionError:
        if hint_present:
            return IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                f"Response is not a valid {label}",
                retryable=False,
            )
        return cls._fail(f"Response is not a {label} content type")

    async def fetch(
        self,
        ref: str,
        *,
        source_type: SourceType = SourceType.TXT,
    ) -> bytes:
        if source_type not in _SUPPORTED_SOURCE_TYPES:
            raise IngestionError(
                IngestionErrorCode.UNSUPPORTED_TYPE,
                "Unsupported source type",
            )
        failure: IngestionError | None = None
        try:
            scheme, host, path_suffix, port, parsed_port = self._validate_url(ref)
            addresses = await self._resolve(host, port)
            timeout = httpx.Timeout(self.timeout_seconds)
            parsed_url = httpx.URL(ref)
            raw_host = parsed_url.raw_host.decode("ascii").rstrip(".")
            host_header = f"[{raw_host}]" if ":" in raw_host else raw_host
            default_port = 443 if scheme == "https" else 80
            if parsed_port is not None and parsed_port != default_port:
                host_header = f"{host_header}:{parsed_port}"
            headers = {"Host": host_header, "Accept-Encoding": "identity"}
            async with httpx.AsyncClient(
                follow_redirects=False,
                timeout=timeout,
                transport=self.transport,
                trust_env=False,
            ) as client:
                response: httpx.Response | None = None
                try:
                    async with asyncio.timeout(self.total_timeout_seconds):
                        response = await self._send_request(
                            client, ref, scheme, headers, addresses
                        )
                        if 300 <= response.status_code < 400:
                            raise self._fail("Redirects are not allowed")
                        if not 200 <= response.status_code < 300:
                            raise self._fail(
                                f"HTTP status {response.status_code}",
                                retryable=response.status_code >= 500
                                or response.status_code in (408, 429),
                            )
                        content_encoding = (
                            response.headers.get("content-encoding", "").strip().lower()
                        )
                        if content_encoding and content_encoding != "identity":
                            raise self._fail(
                                "Compressed responses are not supported",
                                retryable=False,
                            )
                        max_limit, type_hint_present = self._validate_response_headers(
                            raw_content_type=response.headers.get("content-type", ""),
                            path_suffix=path_suffix,
                            source_type=source_type,
                            content_disposition=response.headers.get("content-disposition", ""),
                        )
                        self._validate_content_length(
                            response.headers.get("content-length"),
                            max_limit,
                        )
                        return await self._read_bounded_body(
                            response=response,
                            source_type=source_type,
                            max_limit=max_limit,
                            type_hint_present=type_hint_present,
                        )
                finally:
                    if response is not None:
                        await response.aclose()
        except IngestionError:
            raise
        except TimeoutError:
            failure = self._fail("HTTP request timed out", retryable=True)
        except httpx.DecodingError:
            failure = self._fail("Response decoding failed", retryable=False)
        except (
            httpx.TimeoutException,
            httpx.TransportError,
            httpx.RequestError,
            httpx.StreamError,
            OSError,
        ):
            failure = self._fail("HTTP request failed", retryable=True)
        except (ValueError, httpx.InvalidURL):
            failure = self._fail("Invalid URL or response")
        raise failure from None


HttpTextFetcher = HttpSourceFetcher

__all__ = [
    "DEFAULT_MAX_INGESTION_BYTES",
    "DEFAULT_MAX_DOCX_BYTES",
    "DEFAULT_MAX_PDF_BYTES",
    "HttpSourceFetcher",
    "HttpTextFetcher",
    "Resolver",
]
