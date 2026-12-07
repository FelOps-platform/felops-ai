"""LiteLLM implementation of the `VisionClient` port for ingestion OCR and image captions."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
from collections.abc import Mapping
from typing import Any

import litellm

from felops.domain.ingestion import IngestionError, IngestionErrorCode

logger = logging.getLogger(__name__)

_RETRYABLE_ERRORS: tuple[type[BaseException], ...] = (
    litellm.exceptions.RateLimitError,
    litellm.exceptions.Timeout,
    litellm.exceptions.APIConnectionError,
    litellm.exceptions.ServiceUnavailableError,
    litellm.exceptions.InternalServerError,
)
_RETRYABLE_STATUS = frozenset({408, 409, 429})
_CODE_FENCE_RE = re.compile(r"^```(?:markdown|md)?\s*\n([\s\S]*?)\n```\s*$", re.IGNORECASE)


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
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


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
        if not provider.strip() or not model.strip() or not api_key.strip():
            raise ValueError("provider, model, and api_key must not be blank")
        if timeout <= 0 or max_tokens <= 0 or max_concurrency <= 0:
            raise ValueError("timeout, max_tokens, and max_concurrency must be positive")
        self.provider = provider.strip()
        self.model = model.strip()
        self._api_key = api_key
        self._api_base = api_base
        self._timeout = timeout
        self._max_tokens = max_tokens
        self._semaphore = asyncio.Semaphore(max_concurrency)

    def _routed_model(self) -> str:
        prefix = f"{self.provider}/"
        return self.model if self.model.startswith(prefix) else prefix + self.model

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

        async with self._semaphore:
            try:
                resp = await litellm.acompletion(**kwargs)
            except IngestionError:
                raise
            except Exception as exc:
                logger.warning("vision call failed", extra={"vision_model": routed})
                raise _to_ingestion_error(exc) from None

        choices = _get(resp, "choices") or []
        if not choices:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Vision model returned no choices",
                retryable=True,
            )
        message = _get(choices[0], "message")
        content = _get(message, "content")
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
        if context_hint and context_hint.strip():
            user_prompt += f" Surrounding document context: {context_hint.strip()}"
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
        user_prompt = "Convert this PDF page image to clean Markdown."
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
