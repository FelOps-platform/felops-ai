"""Text decoding, normalization, validation, and hashing for ingestion."""

from __future__ import annotations

import hashlib

from felops.domain.ingestion import IngestionError, IngestionErrorCode

MAX_INGESTION_BYTES = 1 * 1024 * 1024


def decode_utf8_strict(
    raw: bytes, *, max_bytes: int = MAX_INGESTION_BYTES
) -> str:
    """Decode UTF-8 input without replacement and enforce its byte limit."""
    if len(raw) > max_bytes:
        raise IngestionError(
            IngestionErrorCode.VALIDATION_ERROR,
            f"Input exceeds the maximum size of {max_bytes} bytes",
        )
    try:
        return raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise IngestionError(
            IngestionErrorCode.PARSE_FAILED, "Input is not valid UTF-8"
        ) from exc


def normalize_and_validate_text(
    text: str, *, max_chars: int = MAX_INGESTION_BYTES
) -> str:
    """Normalize line endings and validate decoded source text."""
    if text.startswith("\ufeff"):
        text = text[1:]

    for char in text:
        codepoint = ord(char)
        if char == "\x00" or (
            codepoint < 0x20 and char not in "\n\r\t"
        ) or codepoint == 0x7F or 0x80 <= codepoint <= 0x9F:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                f"Input contains a disallowed control character U+{codepoint:04X}",
            )

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > max_chars:
        raise IngestionError(
            IngestionErrorCode.VALIDATION_ERROR,
            f"Input exceeds the maximum size of {max_chars} characters",
        )
    if not text.strip():
        raise IngestionError(
            IngestionErrorCode.EMPTY_CONTENT, "Input text is empty"
        )
    return text


def compute_content_hash(normalized_text: str) -> str:
    """Return the SHA-256 hash of normalized text encoded as UTF-8."""
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()
