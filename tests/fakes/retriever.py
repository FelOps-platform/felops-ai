"""In-memory ``RetrievalStrategy`` fake for graph-node tests.

Independent of PR #138's ``tests/fakes/retrieval.py`` (fake embedding and
vector stores): this fake speaks the graph-facing ``RetrievalStrategy`` port
and returns domain ``Chunk`` values directly, so retriever/reasoner node tests
need no vector store, embedding model, or Qdrant.

Chunks can be seeded per ``(workspace_id, agent_id)`` scope or as unscoped
defaults used when no scoped bucket exists.  Results are ordered by score
descending (optionally boosted by simple keyword overlap) with stable
insertion-order tie-breaking, then truncated to ``query.k``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from felops.domain.state import Chunk
from felops.ports.retrieval import RetrievalContext, RetrievalQuery

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

Scope = tuple[str, str]


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in _TOKEN_RE.findall(text)}


class FakeRetriever:
    """Deterministic in-memory ``RetrievalStrategy`` implementation.

    Parameters
    ----------
    chunks:
        Unscoped default chunks, returned when the call's scope has no seeded
        bucket of its own.
    keyword_matching:
        When true, add the fraction of query tokens present in a chunk to its
        score before ranking.  Off by default so ranking is plain score order.
    forced_exception:
        When set, every ``retrieve`` call records itself and then raises this
        exception; used to test node-level error handling.
    """

    def __init__(
        self,
        chunks: Sequence[Chunk] | None = None,
        *,
        keyword_matching: bool = False,
        forced_exception: Exception | None = None,
    ) -> None:
        self._scoped: dict[Scope, list[Chunk]] = {}
        self._default: list[Chunk] = list(chunks or [])
        self.keyword_matching = keyword_matching
        self.forced_exception = forced_exception
        self.calls: list[tuple[RetrievalQuery, RetrievalContext]] = []

    # ------------------------------------------------------------------
    # Seeding
    # ------------------------------------------------------------------

    def seed(
        self,
        chunks: Iterable[Chunk],
        *,
        workspace_id: str | None = None,
        agent_id: str | None = None,
    ) -> None:
        """Add chunks to a scope bucket, or to the unscoped defaults.

        Both ids must be given together; giving only one is a programming
        error, since a half-scoped bucket could leak across agents.
        """
        if (workspace_id is None) != (agent_id is None):
            raise ValueError("workspace_id and agent_id must be provided together")
        if workspace_id is None or agent_id is None:
            self._default.extend(chunks)
            return
        self._scoped.setdefault((workspace_id, agent_id), []).extend(chunks)

    def add(
        self,
        chunk: Chunk,
        *,
        workspace_id: str | None = None,
        agent_id: str | None = None,
    ) -> None:
        """Seed a single chunk (see ``seed``)."""
        self.seed([chunk], workspace_id=workspace_id, agent_id=agent_id)

    # ------------------------------------------------------------------
    # RetrievalStrategy
    # ------------------------------------------------------------------

    async def retrieve(self, query: RetrievalQuery, ctx: RetrievalContext) -> list[Chunk]:
        self.calls.append((query, ctx))
        if self.forced_exception is not None:
            raise self.forced_exception

        pool = self._scoped.get((ctx.workspace_id, ctx.agent_id), self._default)
        if not pool:
            return []

        query_tokens = _tokens(query.text)
        ranked = sorted(
            enumerate(pool),
            key=lambda pair: self._rank_key(pair[0], pair[1], query_tokens),
        )
        return [chunk for _, chunk in ranked[: query.k]]

    def _rank_key(
        self, index: int, chunk: Chunk, query_tokens: set[str]
    ) -> tuple[float, float, int]:
        overlap = 0.0
        if self.keyword_matching and query_tokens:
            matched = query_tokens & _tokens(chunk.content)
            overlap = len(matched) / len(query_tokens)
        # Negative score first (descending), then negative overlap, then
        # insertion order for a fully deterministic stable result.
        return (-(chunk.score + overlap), -overlap, index)
