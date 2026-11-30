"""In-memory ``RetrievalStrategy`` fake for graph-node tests.

Independent of PR #138's ``tests/fakes/retrieval.py`` (fake embedding and
vector stores): this fake speaks the graph-facing ``RetrievalStrategy`` port
and returns domain ``RetrievedChunk`` values directly, so retriever/reasoner
node tests need no vector store, embedding model, or Qdrant.

Chunks can be seeded per ``(workspace_id, agent_id)`` scope or as unscoped
defaults used when no scoped bucket exists.  Results are ordered by score
descending (optionally boosted by simple keyword overlap) with stable
insertion-order tie-breaking, then truncated to ``query.k``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from felops.domain.retrieval_types import Query, RetrievedChunk
from felops.domain.workspace import WorkspaceContext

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
        chunks: Sequence[RetrievedChunk] | None = None,
        *,
        keyword_matching: bool = False,
        forced_exception: Exception | None = None,
    ) -> None:
        self._scoped: dict[Scope, list[RetrievedChunk]] = {}
        self._default: list[RetrievedChunk] = list(chunks or [])
        self.keyword_matching = keyword_matching
        self.forced_exception = forced_exception
        self.calls: list[tuple[Query, WorkspaceContext]] = []

    # ------------------------------------------------------------------
    # Seeding
    # ------------------------------------------------------------------

    def seed(
        self,
        chunks: Iterable[RetrievedChunk],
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
        chunk: RetrievedChunk,
        *,
        workspace_id: str | None = None,
        agent_id: str | None = None,
    ) -> None:
        """Seed a single chunk (see ``seed``)."""
        self.seed([chunk], workspace_id=workspace_id, agent_id=agent_id)

    # ------------------------------------------------------------------
    # RetrievalStrategy
    # ------------------------------------------------------------------

    async def retrieve(self, q: Query, ctx: WorkspaceContext) -> list[RetrievedChunk]:
        self.calls.append((q, ctx))
        if self.forced_exception is not None:
            raise self.forced_exception

        pool = self._scoped.get((ctx.workspace_id, q.agent_id), self._default)
        if not pool:
            return []

        filtered = [chunk for chunk in pool if self._matches_query(chunk, q)]
        query_tokens = _tokens(q.text)
        ranked = sorted(
            enumerate(filtered),
            key=lambda pair: self._rank_key(pair[0], pair[1], query_tokens),
        )
        return [chunk for _, chunk in ranked[: q.k]]

    @staticmethod
    def _matches_query(chunk: RetrievedChunk, q: Query) -> bool:
        if q.source_id is not None and chunk.source_id != q.source_id:
            return False

        for condition in q.filter.must:
            key = condition.get("key")
            if key == "workspace_id":
                # Workspace scope always comes from ctx and the scoped bucket.
                continue
            match = condition.get("match")
            if not isinstance(key, str) or not isinstance(match, dict):
                return False
            if "value" not in match or chunk.metadata.get(key) != match["value"]:
                return False
        return True

    def _rank_key(
        self, index: int, chunk: RetrievedChunk, query_tokens: set[str]
    ) -> tuple[float, float, int]:
        overlap = 0.0
        if self.keyword_matching and query_tokens:
            matched = query_tokens & _tokens(chunk.content)
            overlap = len(matched) / len(query_tokens)
        # Negative score first (descending), then negative overlap, then
        # insertion order for a fully deterministic stable result.
        return (-(chunk.score + overlap), -overlap, index)
