"""LiteLLM implementation of the `VisionClient` port for ingestion OCR and image captions."""

from __future__ import annotations

import asyncio
import base64
import logging
import math
import re
import weakref
from collections.abc import Mapping
from typing import Any

import litellm

from felops.domain.ingestion import IngestionError, IngestionErrorCode

logger = logging.getLogger(__name__)

_RETRYABLE_ERRORS: tuple[type[BaseException], ...] = (
    TimeoutError,
    ConnectionError,
    litellm.exceptions.RateLimitError,
    litellm.exceptions.Timeout,
    litellm.exceptions.APIConnectionError,
    litellm.exceptions.ServiceUnavailableError,
    litellm.exceptions.InternalServerError,
    litellm.exceptions.BadGatewayError,
)
_RETRYABLE_STATUS = frozenset({408, 409, 429})
_OPEN_MD_FENCE_RE = re.compile(r"^```(?:markdown|md)?\s*$", re.IGNORECASE)
_CLOSE_FENCE_RE = re.compile(r"^```\s*$")
_INNER_FENCE_OPEN_RE = re.compile(r"^```+\s*\S")


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _is_retryable(exc: Exception, status: Any) -> bool:
    if isinstance(exc, _RETRYABLE_ERRORS):
        return True
    if not isinstance(status, int):
        return False
    return status >= 500 or status in _RETRYABLE_STATUS


def _to_ingestion_error(exc: Exception) -> IngestionError:
    if isinstance(exc, IngestionError):
        return exc
    status = getattr(exc, "status_code", None)
    retryable = _is_retryable(exc, status)
    suffix = f" (status={status})" if isinstance(status, int) else ""
    return IngestionError(
        IngestionErrorCode.PARSE_FAILED,
        f"Vision request failed: {type(exc).__name__}{suffix}",
        retryable=retryable,
    )


def _strip_outer_markdown_fence(text: str) -> str:
    stripped = text.strip()
    lines = stripped.splitlines()
    if len(lines) < 2:
        return stripped
    if not _OPEN_MD_FENCE_RE.match(lines[0]) or not _CLOSE_FENCE_RE.match(lines[-1]):
        return stripped
    in_inner_fence = False
    for line in lines[1:-1]:
        if not in_inner_fence:
            if _CLOSE_FENCE_RE.match(line):
                return stripped
            if _INNER_FENCE_OPEN_RE.match(line):
                in_inner_fence = True
        elif _CLOSE_FENCE_RE.match(line):
            in_inner_fence = False
    if in_inner_fence:
        return stripped
    return "\n".join(lines[1:-1]).strip()


def _sanitize_context_hint(context_hint: str | None) -> str | None:
    if not context_hint:
        return None
    cleaned = " ".join(context_hint.split())
    cleaned = cleaned.replace("<context>", "").replace("</context>", "").strip()
    if not cleaned:
        return None
    return cleaned[:200].rstrip()


class LiteLLMVisionClient:
    """Multimodal VisionClient backed by LiteLLM."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        api_key: str,
        api_base: str | None = None,
        timeout: float = 45.0,
        max_tokens: int = 2048,
        max_concurrency: int = 3,
    ) -> None:
        normalized_provider = provider.strip().lower().rstrip("/")
        if not normalized_provider or not model.strip() or not api_key.strip():
            raise ValueError("provider, model, and api_key must not be blank")
        if not math.isfinite(timeout) or timeout <= 0 or max_tokens <= 0 or max_concurrency <= 0:
            raise ValueError("timeout, max_tokens, and max_concurrency must be positive")
        self.provider = normalized_provider
        self.model = model.strip()
        self._api_key = api_key.strip()
        self._api_base = api_base.strip() if api_base and api_base.strip() else None
        self._timeout = float(timeout)
        self._max_tokens = max_tokens
        self._max_concurrency = max_concurrency
        self._semaphores: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Semaphore
        ] = weakref.WeakKeyDictionary()

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        sem = self._semaphores.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(self._max_concurrency)
            self._semaphores[loop] = sem
        return sem

    def _routed_model(self) -> str:
        prefix = f"{self.provider}/"
        if self.model.lower().startswith(prefix):
            return prefix + self.model[len(prefix) :]
        return prefix + self.model

    async def _complete_image(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        image_bytes: bytes,
        mime_type: str,
    ) -> str:
        if not image_bytes:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Image payload must not be empty",
                retryable=False,
            )
        b64 = base64.b64encode(image_bytes).decode("ascii")
        data_uri = f"data:{mime_type};base64,{b64}"
        routed = self._routed_model()
        kwargs: dict[str, Any] = {
            "model": routed,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                },
            ],
            "temperature": 0.0,
            "max_tokens": self._max_tokens,
            "timeout": self._timeout,
            "num_retries": 0,
            "max_retries": 0,
            "api_key": self._api_key,
        }
        if self._api_base:
            kwargs["api_base"] = self._api_base

        async with self._get_semaphore():
            try:
                async with asyncio.timeout(self._timeout):
                    resp = await litellm.acompletion(**kwargs)
            except IngestionError:
                raise
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                extra: dict[str, Any] = {
                    "vision_model": routed,
                    "error_type": type(exc).__name__,
                }
                if isinstance(status, int):
                    extra["status_code"] = status
                logger.warning("vision call failed", extra=extra)
                raise _to_ingestion_error(exc) from None

        choices = _get(resp, "choices") or []
        if not choices:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Vision model returned no choices",
                retryable=True,
            )
        choice0 = choices[0]
        finish_reason = _get(choice0, "finish_reason")
        message = _get(choice0, "message")
        refusal = _get(message, "refusal")
        if (isinstance(refusal, str) and refusal.strip()) or finish_reason == "content_filter":
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Vision model refused or filtered content",
                retryable=False,
            )
        if finish_reason == "length":
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Vision model response truncated at max_tokens",
                retryable=False,
            )
        content = _get(message, "content")
        if content is None:
            if finish_reason in (None, "stop"):
                return ""
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Vision model returned empty content for incomplete response",
                retryable=False,
            )
        if not isinstance(content, str):
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Vision model returned non-text content",
                retryable=False,
            )
        return content.strip()

    async def describe_image(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        context_hint: str | None = None,
    ) -> str:
        system_prompt = (
            "You describe images extracted from business documents for search indexing. "
            "Write a concise, factual description covering visible text, numbers, labels, "
            "charts, tables, or UI steps. Match the language of the image/document "
            "(English or Arabic). Do not add conversational filler."
        )
        user_prompt = "Describe this image concisely for knowledge-base retrieval."
        sanitized_hint = _sanitize_context_hint(context_hint)
        if sanitized_hint:
            user_prompt += f" Surrounding document context: <context>{sanitized_hint}</context>"
        result = await self._complete_image(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_bytes=image_bytes,
            mime_type=mime_type,
        )
        if not result:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Vision model returned an empty image description",
                retryable=True,
            )
        return result

    async def ocr_page_to_markdown(
        self,
        page_image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        language_hint: str | None = None,
    ) -> str:
        system_prompt = (
            "Transcribe this document page faithfully into clean Markdown for RAG indexing. "
            "Preserve heading hierarchy (#, ##, ###), bullet/numbered lists, paragraphs, and "
            "tables as GitHub-Flavored Markdown pipe tables. Preserve mixed Arabic/English and "
            "Arabic RTL reading order cleanly. Output ONLY the Markdown content with no outer "
            "code fences, preamble, or commentary. If the page is blank, return an empty string."
        )
        user_prompt = "Convert this document page image to clean Markdown."
        if language_hint == "ar":
            user_prompt += (
                " The page contains Arabic text: preserve right-to-left logical word order "
                "and any embedded numbers or English terms accurately."
            )
        elif language_hint and language_hint.strip():
            user_prompt += f" Language hint: {language_hint.strip()}."
        raw = await self._complete_image(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_bytes=page_image_bytes,
            mime_type=mime_type,
        )
        return _strip_outer_markdown_fence(raw)
