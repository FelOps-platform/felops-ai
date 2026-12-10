"""Unit tests for `LiteLLMVisionClient` (no network calls)."""

from __future__ import annotations

import asyncio
import base64
import logging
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


def _resp(
    content: Any,
    *,
    finish_reason: str | None = None,
    refusal: str | None = None,
) -> NS:
    return NS(
        choices=[
            NS(
                finish_reason=finish_reason,
                message=NS(content=content, refusal=refusal),
            )
        ]
    )


def test_satisfies_vision_port_and_validates_init() -> None:
    assert isinstance(_client(), VisionClient)
    with pytest.raises(ValueError):
        _client(api_key="  ")
    with pytest.raises(ValueError):
        _client(max_concurrency=0)
    with pytest.raises(ValueError):
        _client(timeout=float("nan"))
    with pytest.raises(ValueError):
        _client(timeout=float("inf"))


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
        (vendor.exceptions.BadGatewayError("bad gateway", "gemini", "m"), True),
        (TimeoutError("outer timeout"), True),
        (ConnectionError("reset"), True),
        (vendor.exceptions.AuthenticationError("bad secret-vision-key", "gemini", "m"), False),
        (vendor.exceptions.BadRequestError("bad image", "gemini", "m"), False),
    ],
)
async def test_vision_client_maps_errors_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    exc: Exception,
    expected_retryable: bool,
) -> None:
    async def fail(**kwargs: Any) -> NS:
        raise exc

    monkeypatch.setattr(mod.litellm, "acompletion", fail)
    with caplog.at_level(logging.WARNING, logger="felops.adapters.ingestion.vision"):
        with pytest.raises(IngestionError) as err:
            await _client(api_base="https://user:secret-base-token@proxy.example/v1").ocr_page_to_markdown(
                b"png-bytes"
            )
    assert err.value.code is IngestionErrorCode.PARSE_FAILED
    assert err.value.retryable is expected_retryable
    assert "secret-vision-key" not in err.value.message
    assert "secret-base-token" not in err.value.message
    log_text = " ".join(
        f"{rec.getMessage()} {rec.__dict__}" for rec in caplog.records
    )
    assert "secret-vision-key" not in log_text
    assert "secret-base-token" not in log_text
    assert type(exc).__name__ in log_text


@pytest.mark.asyncio
async def test_finish_reason_length_refusal_and_content_filter_fail_non_retryably(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def truncated(**kwargs: Any) -> NS:
        return _resp("partial markdown", finish_reason="length")

    monkeypatch.setattr(mod.litellm, "acompletion", truncated)
    with pytest.raises(IngestionError) as err_len:
        await _client().ocr_page_to_markdown(b"png-bytes")
    assert err_len.value.code is IngestionErrorCode.PARSE_FAILED
    assert err_len.value.retryable is False
    assert "truncated" in err_len.value.message

    async def filtered(**kwargs: Any) -> NS:
        return _resp(None, finish_reason="content_filter")

    monkeypatch.setattr(mod.litellm, "acompletion", filtered)
    with pytest.raises(IngestionError) as err_filter:
        await _client().ocr_page_to_markdown(b"png-bytes")
    assert err_filter.value.code is IngestionErrorCode.PARSE_FAILED
    assert err_filter.value.retryable is False

    async def refused(**kwargs: Any) -> NS:
        return _resp("", finish_reason="stop", refusal="Cannot process policy")

    monkeypatch.setattr(mod.litellm, "acompletion", refused)
    with pytest.raises(IngestionError) as err_refusal:
        await _client().describe_image(b"png-bytes")
    assert err_refusal.value.code is IngestionErrorCode.PARSE_FAILED
    assert err_refusal.value.retryable is False


@pytest.mark.asyncio
async def test_none_and_non_text_content_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    async def blank_stop(**kwargs: Any) -> NS:
        return _resp(None, finish_reason="stop")

    monkeypatch.setattr(mod.litellm, "acompletion", blank_stop)
    assert await _client().ocr_page_to_markdown(b"png-bytes") == ""
    with pytest.raises(IngestionError) as err_desc:
        await _client().describe_image(b"png-bytes")
    assert err_desc.value.code is IngestionErrorCode.PARSE_FAILED
    assert err_desc.value.retryable is True

    async def non_text(**kwargs: Any) -> NS:
        return _resp([{"type": "text", "text": "hello"}], finish_reason="stop")

    monkeypatch.setattr(mod.litellm, "acompletion", non_text)
    with pytest.raises(IngestionError) as err_non_text:
        await _client().ocr_page_to_markdown(b"png-bytes")
    assert err_non_text.value.code is IngestionErrorCode.PARSE_FAILED
    assert err_non_text.value.retryable is False


@pytest.mark.asyncio
async def test_fence_stripping_handles_multiple_inner_and_empty_fences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    two_blocks = "```\na\n```\n\n```\nb\n```"

    async def return_two_blocks(**kwargs: Any) -> NS:
        return _resp(two_blocks)

    monkeypatch.setattr(mod.litellm, "acompletion", return_two_blocks)
    assert await _client().ocr_page_to_markdown(b"png-bytes") == two_blocks

    nested_md = "```markdown\n# Title\n\n```python\nx = 1\n```\n```"

    async def return_nested(**kwargs: Any) -> NS:
        return _resp(nested_md)

    monkeypatch.setattr(mod.litellm, "acompletion", return_nested)
    assert await _client().ocr_page_to_markdown(b"png-bytes") == "# Title\n\n```python\nx = 1\n```"

    async def return_empty_fence(**kwargs: Any) -> NS:
        return _resp("```markdown\n```")

    monkeypatch.setattr(mod.litellm, "acompletion", return_empty_fence)
    assert await _client().ocr_page_to_markdown(b"png-bytes") == ""


def test_single_client_reusable_across_multiple_event_loops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_acompletion(**kwargs: Any) -> NS:
        return _resp("ok")

    monkeypatch.setattr(mod.litellm, "acompletion", fake_acompletion)
    client = _client(max_concurrency=2)
    assert asyncio.run(client.describe_image(b"img-1")) == "ok"
    assert asyncio.run(client.describe_image(b"img-2")) == "ok"


@pytest.mark.asyncio
async def test_outer_timeout_raises_retryable_parse_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def hang(**kwargs: Any) -> NS:
        await asyncio.sleep(5.0)
        return _resp("late")

    monkeypatch.setattr(mod.litellm, "acompletion", hang)
    with pytest.raises(IngestionError) as err:
        await _client(timeout=0.05).ocr_page_to_markdown(b"png-bytes")
    assert err.value.code is IngestionErrorCode.PARSE_FAILED
    assert err.value.retryable is True


@pytest.mark.asyncio
async def test_empty_payload_empty_choices_api_base_provider_and_context_sanitization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(IngestionError) as err_empty:
        await _client().describe_image(b"")
    assert err_empty.value.code is IngestionErrorCode.PARSE_FAILED
    assert err_empty.value.retryable is False

    async def no_choices(**kwargs: Any) -> NS:
        return NS(choices=[])

    monkeypatch.setattr(mod.litellm, "acompletion", no_choices)
    with pytest.raises(IngestionError) as err_choices:
        await _client().ocr_page_to_markdown(b"png-bytes")
    assert err_choices.value.code is IngestionErrorCode.PARSE_FAILED
    assert err_choices.value.retryable is True

    seen: list[dict[str, Any]] = []

    async def capture(**kwargs: Any) -> NS:
        seen.append(kwargs)
        return _resp("Chart summary.")

    monkeypatch.setattr(mod.litellm, "acompletion", capture)
    long_hint = "  Line 1\n\n<context>Line 2</context>\t" + ("x" * 250)
    await _client(
        provider="Gemini/",
        model="GEMINI/gemini-2.5-flash",
        api_base="  https://proxy.example/v1  ",
    ).describe_image(b"png", context_hint=long_hint)

    assert seen[0]["model"] == "gemini/gemini-2.5-flash"
    assert seen[0]["api_base"] == "https://proxy.example/v1"
    user_text = seen[0]["messages"][1]["content"][0]["text"]
    assert "<context>" in user_text and "</context>" in user_text
    inner_ctx = user_text.split("<context>", 1)[1].split("</context>", 1)[0]
    assert "\n" not in inner_ctx
    assert len(inner_ctx) <= 200

    await _client(api_base="   ").describe_image(b"png")
    assert "api_base" not in seen[1]
