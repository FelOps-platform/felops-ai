"""Postgres connection configuration and credential-safe DSN helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_ALLOWED_SCHEMES = frozenset({"postgresql", "postgres"})
_REDACTED_QUERY_KEYS = frozenset({"password", "sslpassword"})


def redact_dsn(dsn: str) -> str:
    """Return a credential-safe representation of a Postgres DSN.

    Masks any password in the URL userinfo or ``password=`` / ``sslpassword=``
    query parameters with ``***``; returns ``"<invalid-dsn>"`` for unparseable
    or malformed DSNs.
    """
    if not isinstance(dsn, str):
        return "<invalid-dsn>"
    raw = dsn.strip()
    if not raw or any(ch.isspace() for ch in raw):
        return "<invalid-dsn>"
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError:
        return "<invalid-dsn>"

    if not parsed.scheme or not parsed.hostname:
        return "<invalid-dsn>"
    if port is not None and port <= 0:
        return "<invalid-dsn>"

    host = parsed.hostname
    hostport = f"[{host}]" if ":" in host else host
    if port is not None:
        hostport = f"{hostport}:{port}"

    if parsed.password is not None:
        user = "" if parsed.username is None else parsed.username
        netloc = f"{user}:***@{hostport}"
    elif parsed.username is not None:
        netloc = f"{parsed.username}@{hostport}"
    else:
        netloc = hostport

    query = parsed.query
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        if any(key.casefold() in _REDACTED_QUERY_KEYS for key, _ in pairs):
            redacted_pairs = [
                (key, "***" if key.casefold() in _REDACTED_QUERY_KEYS else val)
                for key, val in pairs
            ]
            query = urlencode(redacted_pairs, safe="*")

    return urlunsplit((parsed.scheme, netloc, parsed.path, query, parsed.fragment))


def validate_postgres_dsn(dsn: str) -> str:
    """Validate Postgres DSN syntax without exposing credentials in errors."""
    if not isinstance(dsn, str):
        raise ValueError("Postgres DSN must be a string")
    raw = dsn.strip()
    if not raw:
        raise ValueError("Postgres DSN must not be blank")
    if any(ch.isspace() for ch in raw):
        raise ValueError("Postgres DSN must not contain whitespace")
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError:
        raise ValueError("Postgres DSN is malformed") from None

    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise ValueError("Postgres DSN scheme must be 'postgresql' or 'postgres'")
    if not parsed.hostname:
        raise ValueError("Postgres DSN must include a non-empty host")
    if port is not None and port <= 0:
        raise ValueError("Postgres DSN port must be a positive integer")
    return raw


def _validate_positive_int(value: int, *, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _validate_positive_finite_float(value: float, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{name} must be a finite number > 0")
    return numeric


@dataclass(frozen=True, slots=True)
class PostgresConfig:
    """Validated runtime settings for the shared async Postgres pool."""

    dsn: str = field(repr=False)
    min_size: int = 1
    max_size: int = 10
    connect_timeout: float = 10.0
    pool_timeout: float = 10.0
    statement_timeout_ms: int = 30_000
    max_idle: float = 300.0
    max_lifetime: float = 3600.0

    def __post_init__(self) -> None:
        normalized_dsn = validate_postgres_dsn(self.dsn)
        object.__setattr__(self, "dsn", normalized_dsn)

        min_size = _validate_positive_int(self.min_size, name="min_size", minimum=1)
        max_size = _validate_positive_int(self.max_size, name="max_size", minimum=1)
        if max_size < min_size:
            raise ValueError("max_size must be >= min_size")
        object.__setattr__(self, "min_size", min_size)
        object.__setattr__(self, "max_size", max_size)

        statement_timeout_ms = _validate_positive_int(
            self.statement_timeout_ms,
            name="statement_timeout_ms",
            minimum=1,
        )
        object.__setattr__(self, "statement_timeout_ms", statement_timeout_ms)

        object.__setattr__(
            self,
            "connect_timeout",
            _validate_positive_finite_float(self.connect_timeout, name="connect_timeout"),
        )
        object.__setattr__(
            self,
            "pool_timeout",
            _validate_positive_finite_float(self.pool_timeout, name="pool_timeout"),
        )
        object.__setattr__(
            self,
            "max_idle",
            _validate_positive_finite_float(self.max_idle, name="max_idle"),
        )
        object.__setattr__(
            self,
            "max_lifetime",
            _validate_positive_finite_float(self.max_lifetime, name="max_lifetime"),
        )

    @property
    def redacted_dsn(self) -> str:
        """Return the DSN with credentials redacted."""
        return redact_dsn(self.dsn)
