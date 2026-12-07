"""Unit tests for `LiteLLMVisionClient` (no network calls)."""

from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace as NS
from typing import Any

import litellm as vendor
import pytest

from felops.adapters.ingestion import vision as mod
from felops.adapters.ingestion.vision import LiteLLMVisionClient
from felops.domain.ingestion import IngestionError, IngestionErrorCode
from felops.ports.ingestion import VisionClient


def _client(**overrides: Any) -> LiteLLMVisionClient:
    kwargs: dict[str, Any] = {
        "provider": "gemini",
        "model": "gemini-2.5-flash-lite",
        "api_key": "secret-vision-key",
        "timeout": 15.0,
        "max_tokens": 1024,
        "max_concurrency": 2,
    }
    kwargs.update(overrides)
    return LiteLLMVisionClient(**kwargs)


def _resp(content: Any) -> NS:
    return NS(choices=[NS(message=NS(content=content))])


def test_satisfies_vision_port_and_validates_init() -> None:
    assert isinstance(_client(), VisionClient)
    with pytest.raises(ValueError):
        _client(api_key="  ")
    with pytest.raises(ValueError):
        _client(max_concurrency=0)


@pytest.mark.asyncio
async def test_describe_image_builds_multimodal_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> NS:
        seen.update(kwargs)
        return _resp("Bar chart showing Q4 sales up 25%.")

    monkeypatch.setattr(mod.litellm, "acompletion", fake_acompletion)
    payload = b"\x89PNG\r\n\x1a\nimg"
    description = await _client().describe_image(payload, context_hint="Quarterly report")

    assert description == "Bar chart showing Q4 sales up 25%."
    assert seen["model"] == "gemini/gemini-2.5-flash-lite"
    assert seen["num_retries"] == 0 and seen["max_retries"] == 0
    assert seen["timeout"] == 15.0
    assert seen["max_tokens"] == 1024
    user_parts = seen["messages"][1]["content"]
    assert "Quarterly report" in user_parts[0]["text"]
    expected_b64 = base64.b64encode(payload).decode("ascii")
    assert user_parts[1]["image_url"]["url"] == f"data:image/png;base64,{expected_b64}"


@pytest.mark.asyncio
async def test_ocr_page_to_markdown_strips_outer_fence_and_includes_arabic_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> NS:
        seen.update(kwargs)
        return _resp("```markdown\n# سياسة الإرجاع\n\nنص عربي\n```")

    monkeypatch.setattr(mod.litellm, "acompletion", fake_acompletion)
    result = await _client(model="gemini/gemini-2.5-flash-lite").ocr_page_to_markdown(
        b"png-bytes", language_hint="ar"
    )

    assert seen["model"] == "gemini/gemini-2.5-flash-lite"  # no double prefix
    assert "Arabic" in seen["messages"][1]["content"][0]["text"]
    assert result == "# سياسة الإرجاع\n\nنص عربي"


@pytest.mark.asyncio
async def test_vision_client_caps_concurrency(monkeypatch: pytest.MonkeyPatch) -> None:
    active = 0
    peak = 0

    async def slow_acompletion(**kwargs: Any) -> NS:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)
        active -= 1
        return _resp("ok")

    monkeypatch.setattr(mod.litellm, "acompletion", slow_acompletion)
    client = _client(max_concurrency=2)
    await asyncio.gather(*(client.describe_image(b"img") for _ in range(5)))
    assert peak == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "expected_retryable"),
    [
        (vendor.exceptions.RateLimitError("secret-vision-key rate limit", "gemini", "m"), True),
        (vendor.exceptions.Timeout("timeout", "gemini", "m"), True),
        (vendor.exceptions.ServiceUnavailableError("down", "gemini", "m", None), True),
        (vendor.exceptions.AuthenticationError("bad secret-vision-key", "gemini", "m"), False),
        (vendor.exceptions.BadRequestError("bad image", "gemini", "m"), False),
    ],
)
async def test_vision_client_maps_errors_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
    expected_retryable: bool,
) -> None:
    async def fail(**kwargs: Any) -> NS:
        raise exc

    monkeypatch.setattr(mod.litellm, "acompletion", fail)
    with pytest.raises(IngestionError) as err:
        await _client().ocr_page_to_markdown(b"png-bytes")
    assert err.value.code is IngestionErrorCode.PARSE_FAILED
    assert err.value.retryable is expected_retryable
    assert "secret-vision-key" not in err.value.message
