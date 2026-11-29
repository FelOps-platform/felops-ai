"""RetrievalStrategy protocol — §4 Retriever, §5.1.

The single swap point for retrieval.  Adapters/strategies: dense (P1),
hybrid RRF (P5), hybrid + rerank (P8), graph (later).

A strategy receives a ``Query`` scoped to one agent and the workspace
context, and returns the top chunks as citations.  Workspace scoping comes
from ``ctx`` and agent scoping from ``Query.agent_id``; the strategy never
trusts a workspace id from the query filter (§2.3).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from felops.domain.retrieval_types import Query
from felops.domain.workspace import WorkspaceContext

if TYPE_CHECKING:
    from felops.domain.retrieval_types import RetrievedChunk


@runtime_checkable
class RetrievalStrategy(Protocol):
    """Async retrieval port.

    Methods
    -------
    `retrieve`
        Return at most ``q.k`` chunks for ``q.text`` from the knowledge of
        ``q.agent_id`` in ``ctx.workspace_id``.  ``q.source_id`` narrows the
        search to one source; ``None`` searches every source of the agent.
        An empty list means the knowledge base has no match; it is not an
        error.
    """

    async def retrieve(self, q: Query, ctx: WorkspaceContext) -> list[RetrievedChunk]: ...
