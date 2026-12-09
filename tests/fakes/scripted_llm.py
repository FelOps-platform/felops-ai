"""Scripted LLM for Graph v2 tests: replays tool-call or JSON-answer steps in order."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from typing import Any

from felops.ports.llm import (
    LLMChunk,
    LLMRequest,
    LLMResponse,
    LLMToolCall,
    ProviderCaps,
)


def tool_step(
    name: str, arguments: Mapping[str, Any], *, call_id: str = "call-1"
) -> dict[str, Any]:
    return {"kind": "tool", "name": name, "arguments": dict(arguments), "id": call_id}


def answer_step(answer: str, *, confidence: float = 0.95, citations: list[Any] | None = None):
    return {
        "kind": "answer",
        "text": json.dumps(
            {"confidence": confidence, "citations": citations or [], "answer": answer},
            ensure_ascii=False,
        ),
    }


def raw_step(text: str, *, tool: dict[str, Any] | None = None) -> dict[str, Any]:
    """Free-form text, optionally followed by a tool call (prose-before-tool case)."""
    return {"kind": "raw", "text": text, "tool": tool}


class ScriptedLLM:
    def __init__(self, steps: list[dict[str, Any]], *, tools: bool = True) -> None:
        self.capabilities = ProviderCaps(tools=tools, json_mode=True, max_ctx=8192)
        self._steps = list(steps)
        self.requests: list[LLMRequest] = []

    def _next(self) -> dict[str, Any]:
        if not self._steps:
            raise AssertionError("ScriptedLLM has no more steps")
        return self._steps.pop(0)

    @staticmethod
    def _tool_call(step: Mapping[str, Any]) -> LLMToolCall:
        return LLMToolCall(id=step["id"], name=step["name"], arguments=step["arguments"])

    async def complete(self, req: LLMRequest) -> LLMResponse:
        self.requests.append(req)
        step = self._next()
        if step["kind"] == "tool":
            return LLMResponse(
                text="",
                model="scripted",
                finish_reason="tool_calls",
                tool_calls=(self._tool_call(step),),
            )
        return LLMResponse(text=step["text"], model="scripted")

    async def stream(self, req: LLMRequest) -> AsyncIterator[LLMChunk]:
        self.requests.append(req)
        step = self._next()
        if step["kind"] == "tool":
            yield LLMChunk(finish_reason="tool_calls", tool_calls=(self._tool_call(step),))
            return
        if step["kind"] == "raw":
            yield LLMChunk(delta=step["text"])
            tool = step.get("tool")
            if tool is not None:
                yield LLMChunk(finish_reason="tool_calls", tool_calls=(self._tool_call(tool),))
            else:
                yield LLMChunk(finish_reason="stop")
            return
        text = step["text"]
        midpoint = max(1, len(text) // 2)
        yield LLMChunk(delta=text[:midpoint])
        yield LLMChunk(delta=text[midpoint:])
        yield LLMChunk(finish_reason="stop")
