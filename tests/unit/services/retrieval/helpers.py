"""Offline helpers for retriever tests: a lexical embedding and fixture loading.

The lexical model is a deterministic bag-of-words embedding.  Query and chunk
vectors share tokens, so the recall check exercises the retrieval pipeline
(embed → search → citations) without a live TEI service.  Semantic quality
against BGE-M3 is measured by the live eval seed (task 2.9).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from felops.domain.retrieval_types import Vector, VectorItem
from felops.domain.workspace import NameSpace
from felops.ports.embedding import EmbeddingModel
from felops.ports.vector import VectorStore

ROOT = Path(__file__).resolve().parents[4]

_TOKEN = re.compile(r"[0-9a-z]+", re.IGNORECASE)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "with",
        "you",
        "your",
    }
)


class LexicalEmbeddingModel:
    """Deterministic hashed bag-of-words `EmbeddingModel` for offline tests."""

    def __init__(self, dim: int = 256, model_id: str = "lexical-test") -> None:
        if dim < 1:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.model_id = model_id

    def _vector(self, text: str) -> Vector:
        values = [0.0] * self.dim
        for token in _TOKEN.findall(text.lower()):
            if token in _STOPWORDS:
                continue
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            values[bucket] += 1.0

        norm = math.sqrt(sum(value * value for value in values))
        if norm == 0.0:
            values[0] = 1.0
            norm = 1.0
        return Vector(dense=[value / norm for value in values])

    async def embed_documents(self, texts: list[str]) -> list[Vector]:
        return [self._vector(text) for text in texts]

    async def embed_query(self, text: str) -> Vector:
        return self._vector(text)


def load_document(doc_id: str) -> list[tuple[str, str]]:
    """Return ``(heading, body)`` pairs for a fixture document, one per ``##``."""
    path = ROOT / "fixtures/kb/en" / f"{doc_id}.txt"
    text = path.read_text(encoding="utf-8")

    sections: list[tuple[str, str]] = []
    heading: str | None = None
    body: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if heading is not None:
                sections.append((heading, "\n".join(body).strip()))
            heading = line[3:].strip()
            body = []
        elif heading is not None:
            body.append(line)
    if heading is not None:
        sections.append((heading, "\n".join(body).strip()))
    return sections


def load_qa(ids: list[str]) -> list[dict[str, Any]]:
    """Load the selected Q&A rows from ``fixtures/qa/qa_seed.jsonl``."""
    path = ROOT / "fixtures/qa/qa_seed.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    by_id = {row["id"]: row for row in rows}
    return [by_id[qa_id] for qa_id in ids]


async def seed_agent(
    store: VectorStore,
    embedding: EmbeddingModel,
    doc_ids: list[str],
    *,
    workspace_id: str,
    agent_id: str,
) -> None:
    """Upsert one source per fixture document, with heading-level chunks."""
    for doc_id in doc_ids:
        sections = load_document(doc_id)
        texts = [f"{heading}\n{body}" for heading, body in sections]
        vectors = await embedding.embed_documents(texts)
        items = [
            VectorItem(
                id=f"{doc_id}-{index}",
                vector=vector,
                payload={
                    "text": text,
                    "source_id": doc_id,
                    "source_name": f"{doc_id}.txt",
                    "chunk_index": index,
                    "total_chunks": len(texts),
                },
            )
            for index, (text, vector) in enumerate(zip(texts, vectors, strict=True))
        ]
        ns = NameSpace(workspace_id=workspace_id, agent_id=agent_id, source_id=doc_id)
        await store.upsert(ns, items)
