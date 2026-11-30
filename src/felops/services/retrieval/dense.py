"""Dense retriever v0 — §4 Retriever, task 1.4.

Embeds the query with the active ``EmbeddingModel``, runs a dense top-k
search against the ``VectorStore``, and maps each ``Hit`` to a ``RetrievedChunk``
citation.  Retrieval is agent-scoped (§3.2): a query with
``source_id=None`` searches every source of that workspace and agent, while
a query with a source id narrows the search to one document.

Hybrid retrieval (sparse BM25 + RRF) and reranking are later upgrades behind
the same ``RetrievalStrategy`` port (P5, P8).
"""

from __future__ import annotations

from felops.domain.retrieval_types import Hit, HybridQuery, Query, RetrievedChunk
from felops.domain.workspace import NameSpace, WorkspaceContext
from felops.ports.embedding import EmbeddingModel
from felops.ports.vector import VectorStore

_CITATION_METADATA_FIELDS = ("source_name", "chunk_index", "total_chunks")


def _to_chunk(hit: Hit, ns: NameSpace) -> RetrievedChunk | None:
    """Build a citation from a hit, or ``None`` when it cannot be cited.

    The chunk text and source id are what the reasoner and the
    ``message.final`` citation need.  Ingestion writes both into the payload;
    the namespace source id is the fallback for stores that omit it.  A hit
    without either is dropped instead of producing an unciteable chunk.
    Citation metadata is restricted to the allowlisted source name and chunk
    position fields, with total chunk count included when available.
    """
    payload = hit.payload
    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        return None

    source_id = payload.get("source_id") or ns.source_id
    if not isinstance(source_id, str) or not source_id.strip():
        return None

    metadata = {
        key: value for key, value in payload.items() if key in _CITATION_METADATA_FIELDS
    }
    return RetrievedChunk(
        chunk_id=hit.id,
        source_id=source_id,
        content=text,
        score=hit.score,
        metadata=metadata,
    )


class DenseRetriever:
    """`RetrievalStrategy` backed by a dense embedding and a vector store."""

    def __init__(self, embedding_model: EmbeddingModel, vector_store: VectorStore) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    async def retrieve(self, q: Query, ctx: WorkspaceContext) -> list[RetrievedChunk]:
        """Return up to ``q.k`` citeable chunks for ``q.text``.

        The query is embedded once per call. If returned hits are unciteable,
        search with larger limits until enough citations are found or the store
        is exhausted or makes no progress. Chunks are ordered by descending
        score; hits that cannot be cited (no text or source id) are skipped.
        """
        vector = await self.embedding_model.embed_query(q.text)
        ns = NameSpace(
            workspace_id=ctx.workspace_id,
            agent_id=q.agent_id,
            source_id=q.source_id,
        )
        query = HybridQuery(text=q.text, vector=vector, filter=q.filter)
        limit = q.k
        seen_ids: set[str] = set()
        chunks: list[RetrievedChunk] = []

        while True:
            hits = await self.vector_store.search(ns, query, limit)
            new_ids = 0
            for hit in hits:
                if hit.id in seen_ids:
                    continue
                seen_ids.add(hit.id)
                new_ids += 1
                chunk = _to_chunk(hit, ns)
                if chunk is not None:
                    chunks.append(chunk)

            if len(chunks) >= q.k or len(hits) < limit or new_ids == 0:
                break
            next_limit = limit * 2
            if next_limit <= limit:
                break
            limit = next_limit

        chunks.sort(key=lambda chunk: chunk.score, reverse=True)
        return chunks[: q.k]
