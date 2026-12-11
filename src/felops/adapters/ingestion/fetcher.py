"""Safe HTTP source fetching for text and binary ingestion documents."""

from __future__ import annotations

import asyncio
import functools
import inspect
import ipaddress
import math
import socket
import threading
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import unquote, urldefrag, urljoin, urlsplit

import httpx

from felops.domain.ingestion import IngestionError, IngestionErrorCode, SourceType

DEFAULT_MAX_INGESTION_BYTES = 1_048_576
DEFAULT_MAX_PDF_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_DOCX_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_URL_BYTES = 5 * 1024 * 1024
DEFAULT_URL_MAX_REDIRECTS = 5
DEFAULT_URL_USER_AGENT = "FelOpsBot/1.0"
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
_SUPPORTED_SOURCE_TYPES = frozenset(
    {SourceType.TXT, SourceType.PDF, SourceType.DOCX, SourceType.URL}
)
_TEXT_SUFFIXES = {".txt", ".text", ".md", ".csv", ".tsv", ".log"}
_TEXT_EXPLICIT_TYPES = frozenset(
    {"application/json", "application/xml", "application/xhtml+xml"}
)
_URL_CONTENT_TYPES = frozenset({"text/html", "application/xhtml+xml"})
_URL_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_URL_ALLOWED_ENCODINGS = frozenset({"", "identity", "gzip", "x-gzip", "deflate"})
_PDF_SUFFIXES = {".pdf"}
_PDF_CONTENT_TYPES = {"application/pdf"}
_OCTET_CONTENT_TYPES = {"application/octet-stream", "binary/octet-stream"}
_PDF_MAGIC = b"%PDF-"
_PDF_MAGIC_WINDOW = 1024
_DNS_EXECUTOR_WORKERS = 16
_DNS_EXECUTOR_LOCK = threading.Lock()
_DNS_EXECUTOR: ThreadPoolExecutor | None = None


def _get_dns_executor() -> ThreadPoolExecutor:
    """Lazily create a bounded executor so stalled DNS lookups cannot starve other tasks."""
    global _DNS_EXECUTOR
    if _DNS_EXECUTOR is None:
        with _DNS_EXECUTOR_LOCK:
            if _DNS_EXECUTOR is None:
                _DNS_EXECUTOR = ThreadPoolExecutor(
                    max_workers=_DNS_EXECUTOR_WORKERS,
                    thread_name_prefix="felops-dns",
                )
    return _DNS_EXECUTOR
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
        max_url_bytes: int = DEFAULT_MAX_URL_BYTES,
        url_allowed_hosts: frozenset[str] | None = None,
        url_allow_private_hosts: frozenset[str] = frozenset(),
        url_require_https: bool | None = None,
        url_max_redirects: int = DEFAULT_URL_MAX_REDIRECTS,
        url_user_agent: str = DEFAULT_URL_USER_AGENT,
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
        if any(
            isinstance(limit, bool) or limit <= 0
            for limit in (max_bytes, max_pdf_bytes, max_docx_bytes, max_url_bytes)
        ):
            raise ValueError(
                "max_bytes, max_pdf_bytes, max_docx_bytes, and max_url_bytes must be positive"
            )
        if isinstance(url_max_redirects, bool) or url_max_redirects < 0:
            raise ValueError("url_max_redirects must be a non-negative integer")
        if not url_user_agent or not url_user_agent.strip():
            raise ValueError("url_user_agent must not be blank")
        self.timeout_seconds = timeout_seconds
        self.total_timeout_seconds = resolved_total
        self.max_bytes = max_bytes
        self.max_pdf_bytes = max_pdf_bytes
        self.max_docx_bytes = max_docx_bytes
        self.max_url_bytes = max_url_bytes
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
        self.url_allowed_hosts = (
            {h.lower().rstrip(".") for h in url_allowed_hosts}
            if url_allowed_hosts is not None
            else None
        )
        self.url_allow_private_hosts = {
            h.lower().rstrip(".") for h in url_allow_private_hosts
        }
        if (
            self.url_allow_private_hosts
            and self.url_allowed_hosts is not None
            and not self.url_allow_private_hosts.issubset(self.url_allowed_hosts)
        ):
            raise ValueError("url_allow_private_hosts must be a subset of url_allowed_hosts")
        self.allowed_content_types = {
            value.lower().split(";", 1)[0].strip()
            for value in allowed_content_types
        }
        self.require_https = require_https
        self.url_require_https = url_require_https
        self.url_max_redirects = url_max_redirects
        self.url_user_agent = url_user_agent.strip()
        self.transport = transport
        self.resolver = resolver or socket.getaddrinfo

    @staticmethod
    def _fail(message: str, *, retryable: bool = False) -> IngestionError:
        return IngestionError(IngestionErrorCode.FETCH_FAILED, message, retryable)

    async def _resolve(
        self,
        host: str,
        port: int,
        *,
        allow_private_hosts: frozenset[str] | None = None,
    ) -> list[str]:
        private_hosts = (
            self.allow_private_hosts if allow_private_hosts is None else allow_private_hosts
        )
        try:
            literal_ip = ipaddress.ip_address(host.split("%", 1)[0])
        except ValueError:
            literal_ip = None
        if literal_ip is not None:
            if host not in private_hosts and _prohibited(literal_ip):
                raise self._fail("Host resolves to a prohibited IP address")
            return [str(literal_ip)]

        async def resolve() -> Any:
            loop = asyncio.get_running_loop()
            if self.resolver is socket.getaddrinfo:
                call = functools.partial(
                    socket.getaddrinfo, host, port, type=socket.SOCK_STREAM
                )
                return await loop.run_in_executor(_get_dns_executor(), call)
            if inspect.iscoroutinefunction(self.resolver) or (
                callable(self.resolver) and inspect.iscoroutinefunction(self.resolver.__call__)
            ):
                return await self.resolver(host, port, type=socket.SOCK_STREAM)
            call = functools.partial(self.resolver, host, port, type=socket.SOCK_STREAM)
            result = await loop.run_in_executor(_get_dns_executor(), call)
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
                if host not in private_hosts and _prohibited(ip):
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
        if source_type is SourceType.URL:
            if content_type not in _URL_CONTENT_TYPES:
                raise self._fail("Response is not an HTML content type")
            return self.max_url_bytes, False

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

    @classmethod
    def _check_url_chars(cls, ref: str) -> None:
        if not ref or ref != ref.strip() or any(ord(c) < 0x20 or ord(c) == 0x7F for c in ref):
            raise cls._fail("Invalid URL or response")

    def _validate_url(
        self, ref: str, *, source_type: SourceType = SourceType.TXT
    ) -> tuple[str, str, str, int, int | None]:
        self._check_url_chars(ref)
        parsed = urlsplit(ref)
        if parsed.username is not None or parsed.password is not None:
            raise self._fail("URL credentials are not allowed")
        host = parsed.hostname
        scheme = parsed.scheme.lower()
        if source_type is SourceType.URL:
            require_https = (
                self.require_https if self.url_require_https is None else self.url_require_https
            )
            allowed_hosts = self.url_allowed_hosts
        else:
            require_https = self.require_https
            allowed_hosts = self.allowed_hosts
        if scheme not in ({"https"} if require_https else {"http", "https"}):
            raise self._fail("URL scheme is not allowed")
        if not host:
            raise self._fail("URL host is required")
        host = host.rstrip(".").lower()
        if allowed_hosts is not None and host not in allowed_hosts:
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

    def _build_request_headers(
        self,
        ref: str,
        scheme: str,
        parsed_port: int | None,
        *,
        source_type: SourceType,
    ) -> dict[str, str]:
        parsed_url = httpx.URL(ref)
        raw_host = parsed_url.raw_host.decode("ascii").rstrip(".")
        host_header = f"[{raw_host}]" if ":" in raw_host else raw_host
        default_port = 443 if scheme == "https" else 80
        if parsed_port is not None and parsed_port != default_port:
            host_header = f"{host_header}:{parsed_port}"
        if source_type is SourceType.URL:
            return {
                "Host": host_header,
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
                "Accept-Encoding": "gzip, deflate",
                "User-Agent": self.url_user_agent,
            }
        return {"Host": host_header, "Accept-Encoding": "identity"}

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
            except (httpx.ConnectError, httpx.ConnectTimeout, OSError):
                if idx == len(unique_addresses) - 1:
                    raise
        raise AssertionError("unreachable")

    @staticmethod
    def _decompress_chunk(
        decomp: Any,
        chunk: bytes,
        remaining: int,
    ) -> bytes:
        out = decomp.decompress(chunk, remaining + 1)
        if len(out) > remaining or decomp.unconsumed_tail:
            raise IngestionError(
                IngestionErrorCode.VALIDATION_ERROR, "Response exceeds maximum size"
            )
        return out

    def _decompress_gzip_chunk(
        self,
        decomp: Any,
        chunk: bytes,
        body: bytearray,
        max_limit: int,
    ) -> Any:
        data = chunk
        while data:
            if decomp.eof:
                decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
            remaining = max_limit - len(body)
            out = self._decompress_chunk(decomp, data, remaining)
            body.extend(out)
            if not decomp.eof:
                break
            data = decomp.unused_data
        return decomp

    def _flush_compressed_tail(
        self,
        decomp: Any,
        body: bytearray,
        max_limit: int,
    ) -> None:
        remaining = max_limit - len(body)
        tail = decomp.flush(min(remaining + 1, zlib.DEF_BUF_SIZE))
        if len(tail) > remaining:
            raise IngestionError(
                IngestionErrorCode.VALIDATION_ERROR, "Response exceeds maximum size"
            )
        body.extend(tail)
        if not decomp.eof or decomp.unused_data:
            raise self._fail("Response decoding failed", retryable=False)

    def _decompress_deflate_prefix(
        self,
        initial: bytes,
        body: bytearray,
        max_limit: int,
    ) -> Any:
        decomp = zlib.decompressobj(zlib.MAX_WBITS)
        try:
            out = self._decompress_chunk(decomp, initial, max_limit - len(body))
        except zlib.error:
            decomp = zlib.decompressobj(-zlib.MAX_WBITS)
            out = self._decompress_chunk(decomp, initial, max_limit - len(body))
        body.extend(out)
        return decomp

    async def _read_bounded_compressed_body(
        self,
        *,
        response: httpx.Response,
        content_encoding: str,
        max_limit: int,
    ) -> bytes:
        body = bytearray()
        wire_bytes = 0
        is_gzip = content_encoding in {"gzip", "x-gzip"}
        decomp = zlib.decompressobj(16 + zlib.MAX_WBITS if is_gzip else zlib.MAX_WBITS)
        deflate_prefix = bytearray()
        deflate_started = False

        try:
            async for chunk in response.aiter_raw():
                if wire_bytes + len(chunk) > max_limit:
                    raise IngestionError(
                        IngestionErrorCode.VALIDATION_ERROR, "Response exceeds maximum size"
                    )
                wire_bytes += len(chunk)
                if not chunk:
                    continue
                if is_gzip:
                    decomp = self._decompress_gzip_chunk(decomp, chunk, body, max_limit)
                    continue

                if not deflate_started:
                    deflate_prefix.extend(chunk)
                    if len(deflate_prefix) < 2:
                        continue
                    decomp = self._decompress_deflate_prefix(
                        bytes(deflate_prefix), body, max_limit
                    )
                    deflate_prefix.clear()
                    deflate_started = True
                    continue

                out = self._decompress_chunk(decomp, chunk, max_limit - len(body))
                body.extend(out)

            if wire_bytes == 0:
                raise self._fail("Response decoding failed", retryable=False)

            if not is_gzip and not deflate_started:
                decomp = self._decompress_deflate_prefix(bytes(deflate_prefix), body, max_limit)
                deflate_prefix.clear()

            self._flush_compressed_tail(decomp, body, max_limit)
        except zlib.error:
            raise self._fail("Response decoding failed", retryable=False) from None

        return bytes(body)

    async def _read_bounded_body(
        self,
        *,
        response: httpx.Response,
        source_type: SourceType,
        max_limit: int,
        type_hint_present: bool,
        content_encoding: str = "",
    ) -> bytes:
        # Eager httpx responses (e.g., MockTransport with content=...) already
        # decode _content and discard compressed wire bytes before bounds can run.
        if source_type is SourceType.URL and content_encoding in {"gzip", "x-gzip", "deflate"}:
            if hasattr(response, "_content"):
                raise self._fail("Response decoding failed", retryable=False)
            return await self._read_bounded_compressed_body(
                response=response,
                content_encoding=content_encoding,
                max_limit=max_limit,
            )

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

    def _validate_content_encoding(self, raw_encoding: str, *, source_type: SourceType) -> str:
        content_encoding = raw_encoding.strip().lower()
        if source_type is SourceType.URL:
            if content_encoding not in _URL_ALLOWED_ENCODINGS:
                raise self._fail("Unsupported content encoding", retryable=False)
            return content_encoding
        if content_encoding and content_encoding != "identity":
            raise self._fail("Compressed responses are not supported", retryable=False)
        return content_encoding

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
            self._check_url_chars(ref)
            current_url = urldefrag(ref)[0] if source_type is SourceType.URL else ref
            scheme, host, path_suffix, port, parsed_port = self._validate_url(
                current_url, source_type=source_type
            )
            allow_private = (
                self.url_allow_private_hosts
                if source_type is SourceType.URL
                else self.allow_private_hosts
            )
            timeout = httpx.Timeout(self.timeout_seconds)
            async with asyncio.timeout(self.total_timeout_seconds):
                addresses = await self._resolve(host, port, allow_private_hosts=allow_private)
                async with httpx.AsyncClient(
                    follow_redirects=False,
                    timeout=timeout,
                    transport=self.transport,
                    trust_env=False,
                ) as client:
                    response: httpx.Response | None = None
                    try:
                        visited_urls: set[str] = {current_url}
                        redirects_followed = 0
                        while True:
                            headers = self._build_request_headers(
                                current_url,
                                scheme,
                                parsed_port,
                                source_type=source_type,
                            )
                            response = await self._send_request(
                                client, current_url, scheme, headers, addresses
                            )
                            if 300 <= response.status_code < 400:
                                try:
                                    if source_type is not SourceType.URL:
                                        raise self._fail("Redirects are not allowed")
                                    if response.status_code not in _URL_REDIRECT_STATUSES:
                                        raise self._fail(
                                            "Unsupported redirect status", retryable=False
                                        )
                                    raw_location = response.headers.get("location", "")
                                    location = raw_location.strip()
                                    if not location:
                                        raise self._fail(
                                            "Redirect response missing Location",
                                            retryable=False,
                                        )
                                    self._check_url_chars(location)
                                    if redirects_followed >= self.url_max_redirects:
                                        raise self._fail("Too many redirects", retryable=False)
                                    next_url = urldefrag(urljoin(current_url, location))[0]
                                    next_scheme = urlsplit(next_url).scheme.lower()
                                    if scheme == "https" and next_scheme == "http":
                                        raise self._fail(
                                            "HTTPS to HTTP redirect is not allowed",
                                            retryable=False,
                                        )
                                    if next_url in visited_urls:
                                        raise self._fail(
                                            "Redirect loop detected", retryable=False
                                        )
                                finally:
                                    await response.aclose()
                                    response = None

                                scheme, host, path_suffix, port, parsed_port = (
                                    self._validate_url(next_url, source_type=source_type)
                                )
                                addresses = await self._resolve(
                                    host, port, allow_private_hosts=allow_private
                                )
                                visited_urls.add(next_url)
                                current_url = next_url
                                redirects_followed += 1
                                continue
                            break

                        if not 200 <= response.status_code < 300:
                            raise self._fail(
                                f"HTTP status {response.status_code}",
                                retryable=response.status_code >= 500
                                or response.status_code in (408, 429),
                            )
                        content_encoding = self._validate_content_encoding(
                            response.headers.get("content-encoding", ""),
                            source_type=source_type,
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
                            content_encoding=content_encoding,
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
    "DEFAULT_MAX_URL_BYTES",
    "DEFAULT_URL_MAX_REDIRECTS",
    "DEFAULT_URL_USER_AGENT",
    "HttpSourceFetcher",
    "HttpTextFetcher",
    "Resolver",
]
