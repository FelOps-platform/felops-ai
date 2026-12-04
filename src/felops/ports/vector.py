"""VectorStore protocol — §5.1.

The single swap point for vector storage.  Adapters: Qdrant (P1),
pgvector (P10), Weaviate, Pinecone.

Workspace scoping (§2.3): every ``search`` and ``delete`` is scoped by the
``NameSpace`` argument.  ``NameSpace.workspace_id`` is the single source of
truth; ``Filter`` carries payload conditions only, and a ``workspace_id``
key inside a filter is not part of the contract.

``NameSpace.source_id`` is required for ``upsert`` and ``delete``.  For
``search`` it may be ``None``, meaning every source of that workspace and
agent: chat retrieval is scoped by workspace + agent (§3.2), while a source
remains the unit of write ownership.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from felops.domain.retrieval_types import Filter, Hit, HybridQuery, VectorItem
from felops.domain.workspace import NameSpace


class VectorStoreError(RuntimeError):
    """Raised when a vector store operation fails."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


@runtime_checkable
class VectorStore(Protocol):
    """Async vector-store port.

    Methods
    -------
    `upsert`
        Store (or replace) items under the given namespace. Requires nonblank
        ``workspace_id``, ``agent_id``, and ``source_id``.
    `search`
        Hybrid search scoped to ``ns``, with payload filtering.  When
        ``ns.source_id`` is ``None``, search every source of that agent.
    `delete`
        Remove items matching *flt* under ``ns``; return how many were
        removed.  The count is scoped by both ``ns`` and ``flt`` and is
        ``0`` when nothing matches, so repeated deletes are idempotent.
        It is best-effort under concurrent writes; stores that cannot count
        synchronously may run a follow-up query, and callers must not use the
        value for exact accounting. Requires nonblank ``workspace_id``,
        ``agent_id``, and ``source_id``.

    ``search`` requires nonblank ``workspace_id`` and ``agent_id``; its
    ``source_id`` may be ``None`` to search every source of that agent.
    """

    async def upsert(self, ns: NameSpace, items: list[VectorItem]) -> None: ...

    async def search(self, ns: NameSpace, q: HybridQuery, k: int) -> list[Hit]: ...

    async def delete(self, ns: NameSpace, flt: Filter) -> int: ...
