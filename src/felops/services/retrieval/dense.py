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

from typing import Any

from felops.domain.retrieval_types import Hit, HybridQuery, Query, RetrievedChunk
from felops.domain.workspace import NameSpace, WorkspaceContext
from felops.ports.embedding import EmbeddingModel
from felops.ports.vector import VectorStore

_CITATION_METADATA_FIELDS = (
    "source_name",
    "chunk_index",
    "total_chunks",
    "heading",
    "heading_path",
)


def _to_chunk(hit: Hit, ns: NameSpace) -> RetrievedChunk | None:
    """Build a citation from a hit, or ``None`` when it cannot be cited.

    The chunk text and source id are what the reasoner and the
    ``message.final`` citation need.  Ingestion writes both into the payload;
    the namespace source id is the fallback for stores that omit it.  A hit
    without either is dropped instead of producing an unciteable chunk.
    Citation metadata is restricted to the allowlisted source name, chunk
    position, heading and heading path fields, with total chunk count included
    when available.
    """
    payload = hit.payload
    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        return None

    source_id = payload.get("source_id") or ns.source_id
    if not isinstance(source_id, str) or not source_id.strip():
        return None

    metadata: dict[str, Any] = {
        key: payload[key]
        for key in _CITATION_METADATA_FIELDS
        if key not in {"heading", "heading_path"} and key in payload
    }
    heading = payload.get("heading")
    if isinstance(heading, str) and heading.strip():
        metadata["heading"] = heading
    heading_path = payload.get("heading_path")
    if (
        isinstance(heading_path, (list, tuple))
        and heading_path
        and all(isinstance(item, str) and item.strip() for item in heading_path)
    ):
        metadata["heading_path"] = list(heading_path)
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
        """Return the top ``q.k`` chunks for ``q.text`` as citations.

        The query is embedded once per call.  Chunks are ordered by descending
        score; hits that cannot be cited (no text or source id) are skipped.
        """
        vector = await self.embedding_model.embed_query(q.text)
        ns = NameSpace(
            workspace_id=ctx.workspace_id,
            agent_id=q.agent_id,
            source_id=q.source_id,
        )
        hits = await self.vector_store.search(
            ns,
            HybridQuery(text=q.text, vector=vector, filter=q.filter),
            q.k,
        )
        chunks = [chunk for hit in hits if (chunk := _to_chunk(hit, ns)) is not None]
        chunks.sort(key=lambda chunk: chunk.score, reverse=True)
        return chunks[: q.k]
