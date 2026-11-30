"""In-memory retrieval fakes for unit and failure-path tests."""

from __future__ import annotations

import hashlib
import math
from typing import Any

from felops.domain.retrieval_types import Filter, Hit, HybridQuery, Vector, VectorItem
from felops.domain.workspace import NameSpace, validate_namespace
from felops.ports.embedding import EmbeddingModel
from felops.ports.vector import VectorStore


class FakeEmbeddingModel(EmbeddingModel):
    """Deterministic, text-sensitive embedding model for tests."""

    def __init__(
        self,
        model_id: str = "fake-bge-m3",
        dim: int = 16,
        *,
        forced_exception: Exception | None = None,
        wrong_dim: bool = False,
        wrong_count: bool = False,
        nan_vector: bool = False,
    ) -> None:
        if dim < 1:
            raise ValueError("dim must be positive")
        self.model_id = model_id
        self.dim = dim
        self.forced_exception = forced_exception
        self.wrong_dim = wrong_dim
        self.wrong_count = wrong_count
        self.nan_vector = nan_vector
        self.embed_documents_calls = 0
        self.embed_query_calls = 0

    def _vector(self, text: str) -> Vector:
        raw = b""
        counter = 0
        size = self.dim + int(self.wrong_dim)
        while len(raw) < size * 4:
            raw += hashlib.sha256(f"{text}\0{counter}".encode()).digest()
            counter += 1
        values = [int.from_bytes(raw[i : i + 4], "big") / 2**31 - 1 for i in range(0, size * 4, 4)]
        norm = math.sqrt(sum(value * value for value in values))
        if norm == 0:
            values[0] = 1.0
            norm = 1.0
        values = [value / norm for value in values]
        if self.nan_vector:
            values[0] = float("nan")
        return Vector(dense=values)

    async def embed_documents(self, texts: list[str]) -> list[Vector]:
        self.embed_documents_calls += 1
        if self.forced_exception is not None:
            raise self.forced_exception
        result = [self._vector(text) for text in texts]
        if self.wrong_count:
            result = result[:-1] if result else [self._vector("")]
        return result

    async def embed_query(self, text: str) -> Vector:
        self.embed_query_calls += 1
        if self.forced_exception is not None:
            raise self.forced_exception
        return self._vector(text)


def _matches(payload: dict[str, Any], flt: Filter) -> bool:
    for condition in flt.must:
        key = condition.get("key")
        if key == "workspace_id":
            continue
        match = condition.get("match")
        if not isinstance(match, dict) or "value" not in match:
            raise ValueError(f"unsupported filter condition: {condition!r}")
        if payload.get(key) != match["value"]:
            return False
    return True


class FakeVectorStore(VectorStore):
    """Namespace-scoped in-memory vector store with cosine search."""

    def __init__(self, forced_exception: Exception | None = None) -> None:
        self._data: dict[tuple[str, str, str | None], dict[str, VectorItem]] = {}
        self.forced_exception = forced_exception
        self.upsert_calls = 0
        self.search_calls = 0
        self.delete_calls = 0

    @staticmethod
    def _ns_key(ns: NameSpace) -> tuple[str, str, str | None]:
        return ns.workspace_id, ns.agent_id, ns.source_id

    def _read_buckets(self, ns: NameSpace) -> list[dict[str, VectorItem]]:
        """Return the buckets a read covers.

        ``source_id=None`` means every source of that workspace and agent, so
        an agent-wide search spans all of the agent's source buckets (§3.2).
        """
        if ns.source_id is not None:
            return [self._data.get(self._ns_key(ns), {})]
        return [
            bucket
            for (workspace_id, agent_id, _), bucket in self._data.items()
            if workspace_id == ns.workspace_id and agent_id == ns.agent_id
        ]

    def _raise_if_forced(self) -> None:
        if self.forced_exception is not None:
            raise self.forced_exception

    async def upsert(self, ns: NameSpace, items: list[VectorItem]) -> None:
        validate_namespace(ns, require_source=True)
        self.upsert_calls += 1
        self._raise_if_forced()
        bucket = self._data.setdefault(self._ns_key(ns), {})
        for item in items:
            bucket[item.id] = item

    async def search(self, ns: NameSpace, q: HybridQuery, k: int) -> list[Hit]:
        validate_namespace(ns, require_source=False)
        self.search_calls += 1
        self._raise_if_forced()
        query = q.vector.dense
        hits: list[Hit] = []
        for bucket in self._read_buckets(ns):
            for item in bucket.values():
                if not _matches(item.payload, q.filter):
                    continue
                dense = item.vector.dense
                if len(dense) != len(query):
                    continue
                denominator = math.sqrt(sum(v * v for v in dense) * sum(v * v for v in query))
                dot_product = sum(a * b for a, b in zip(dense, query, strict=True))
                score = dot_product / denominator if denominator else 0.0
                hits.append(Hit(id=item.id, score=score, payload=item.payload))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[: max(k, 0)]

    async def delete(self, ns: NameSpace, flt: Filter) -> int:
        validate_namespace(ns, require_source=True)
        self.delete_calls += 1
        self._raise_if_forced()
        key = self._ns_key(ns)
        bucket = self._data.get(key)
        if not bucket:
            return 0
        kept = {
            item_id: item
            for item_id, item in bucket.items()
            if not _matches(item.payload, flt)
        }
        deleted = len(bucket) - len(kept)
        if kept:
            self._data[key] = kept
        else:
            self._data.pop(key, None)
        return deleted
