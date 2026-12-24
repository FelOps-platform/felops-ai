"""Bounded text normalization and windowing helpers for deterministic guardrail matching."""

from __future__ import annotations

import re

from felops.domain.guardrails import fold_text_for_matching, strip_invisible_and_nfkc

# Linear-time markdown emphasis stripping for the secondary prose matching view.
_MARKDOWN_INLINE_RE = re.compile(r"[*`~]+")
_MARKDOWN_UNDERSCORE_RE = re.compile(r"(?<!\w)_++|(?<!_)_++(?!\w)")
_MULTI_SPACE_RE = re.compile(r" {2,}")


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _validate_non_negative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def bound_text(text: str, *, max_chars: int = 32_000) -> str:
    """Bound text length using a head+tail window so suffix attacks remain screened."""
    _validate_positive_int("max_chars", max_chars)
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    head = text[:half]
    tail = text[-(max_chars - half) :]
    return f"{head}\n{tail}"


def iter_scan_windows(
    text: str, *, window_size: int, overlap: int = 512
) -> tuple[str, ...]:
    """Split text into overlapping windows that cover 100% of ``text`` without dropping text."""
    _validate_positive_int("window_size", window_size)
    _validate_non_negative_int("overlap", overlap)
    length = len(text)
    if length <= window_size:
        return (text,)

    stride = (
        window_size - overlap
        if overlap < window_size
        else max(1, window_size - (window_size // 2))
    )
    windows: list[str] = []
    start = 0
    while start < length:
        end = min(start + window_size, length)
        windows.append(text[start:end])
        if end >= length:
            break
        start += stride
    return tuple(windows)


def strip_markdown_emphasis(text: str) -> str:
    """Strip inline markdown emphasis markers while preserving intra-word underscores."""
    cleaned = _MARKDOWN_INLINE_RE.sub("", text)
    cleaned = _MARKDOWN_UNDERSCORE_RE.sub("", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def normalize_for_matching(
    text: str,
    *,
    max_chars: int = 32_000,
    preserve_newlines: bool = False,
) -> str:
    """Normalize text for linear-time EN/AR guardrail matching.

    Delegates Unicode NFKC, invisible/Cf stripping, Arabic diacritic/tatweel
    removal, Arabic/Persian/Urdu folding, lowercasing, and whitespace collapsing
    to ``felops.domain.guardrails.fold_text_for_matching``.
    """
    bounded = bound_text(text, max_chars=max_chars)
    if not preserve_newlines:
        return fold_text_for_matching(bounded)
    normalized_lines = [
        line
        for raw_line in bounded.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if raw_line.strip() and (line := fold_text_for_matching(raw_line))
    ]
    return "\n".join(normalized_lines)


__all__ = [
    "bound_text",
    "iter_scan_windows",
    "normalize_for_matching",
    "strip_invisible_and_nfkc",
    "strip_markdown_emphasis",
]
