"""Retriever node — dense top-k retrieval through ``RetrievalStrategy``.

The node hides embeddings and vector-store details behind the retrieval port.
It reads the latest human turn, scopes the call with the run's trusted
workspace/agent ids, and writes ``retrieved_context`` plus one
``retrieval.completed`` trace event.

Failure policy: an adapter exception is logged by type only (never customer
text or secrets) and converted into an empty context with a low-confidence
handoff, so a retrieval outage degrades to escalation instead of fabricating
an answer or crashing the job.

Import rule: only felops.domain and felops.ports are imported here.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain_core.messages import HumanMessage

from felops.domain.agent import HandoffReason
from felops.domain.chunk import Chunk
from felops.domain.events import EventType
from felops.domain.state import AgentState, TraceEvent
from felops.ports.retrieval import RetrievalContext, RetrievalQuery, RetrievalStrategy

logger = logging.getLogger(__name__)


def _content_to_text(content: Any) -> str:
    """Flatten LangChain message content (string or content-block list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
            else:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return " ".join(parts)
    return ""


def _latest_human_text(state: AgentState) -> str:
    for message in reversed(state.messages):
        if isinstance(message, HumanMessage):
            return _content_to_text(message.content).strip()
    return ""


def _retrieval_event(sources: list[dict[str, str]], chunk_count: int) -> TraceEvent:
    """Trace payload with exactly ``sources`` and ``chunk_count``.

    Only citation summaries are recorded; raw chunk content never enters the
    trace.
    """
    return TraceEvent(
        event_type=EventType.RETRIEVAL_COMPLETED.value,
        data={"sources": sources, "chunk_count": chunk_count},
    )


def _dedupe_sources(chunks: Sequence[Chunk]) -> list[dict[str, str]]:
    """Unique ``{source_id, source_name}`` summaries in retrieval order."""
    seen: set[str] = set()
    sources: list[dict[str, str]] = []
    for chunk in chunks:
        if chunk.source_id in seen:
            continue
        seen.add(chunk.source_id)
        source_name = chunk.metadata.get("source_name") or chunk.source_id
        sources.append(
            {"source_id": chunk.source_id, "source_name": str(source_name)}
        )
    return sources


def _empty_update() -> dict[str, Any]:
    return {
        "retrieved_context": [],
        "execution_trace": [_retrieval_event([], 0)],
    }


def make_retriever_node(
    retriever: RetrievalStrategy | None = None, *, k: int = 5
) -> Callable[[AgentState], Awaitable[dict[str, Any]]]:
    """Build the retriever node around an optional ``RetrievalStrategy``.

    ``retriever=None`` is a supported no-op: empty context with a zero-count
    completion event, letting the reasoner/responder escalate safely.
    """

    async def retriever_node(state: AgentState) -> dict[str, Any]:
        query_text = _latest_human_text(state)
        if not query_text or retriever is None:
            return _empty_update()

        try:
            chunks = await retriever.retrieve(
                RetrievalQuery(text=query_text, k=k),
                RetrievalContext(
                    workspace_id=state.workspace_id,
                    agent_id=state.agent_id,
                ),
            )
        except Exception as exc:  # adapter transport failures must not crash the job
            logger.warning("retrieval failed: %s", type(exc).__name__)
            return {
                "retrieved_context": [],
                "handoff": HandoffReason.LOW_CONFIDENCE,
                "confidence": 0.0,
                "execution_trace": [_retrieval_event([], 0)],
            }

        return {
            "retrieved_context": list(chunks),
            "execution_trace": [
                _retrieval_event(_dedupe_sources(chunks), len(chunks))
            ],
        }

    return retriever_node


retriever = make_retriever_node(None)
