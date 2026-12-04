"""Recall check for the dense retriever on the P1 Q&A seed (task 1.4).

The offline lexical embedding shares tokens between the question and the
indexed chunks, so this exercises the full embed -> search -> citation
pipeline without a live TEI service.  Semantic quality against BGE-M3 is
measured by the live eval seed (task 2.9).
"""

from __future__ import annotations

import pytest

from felops.domain.retrieval_types import Query
from felops.domain.workspace import WorkspaceContext
from felops.services.retrieval import DenseRetriever
from tests.fakes.retrieval import FakeVectorStore
from tests.unit.services.retrieval.helpers import (
    LexicalEmbeddingModel,
    load_qa,
    seed_agent,
)

WORKSPACE_ID = "ws-1"
AGENT_ID = "support"
DOC_IDS = [
    "shipping-delivery",
    "returns-refunds",
    "payments-invoices",
    "orders-support",
    "warranty-repairs",
]
QA_IDS = [f"qa-{index:03d}" for index in range(1, 6)]


@pytest.mark.asyncio
async def test_recall_at_5_on_the_qa_seed() -> None:
    store = FakeVectorStore()
    embedding = LexicalEmbeddingModel()
    await seed_agent(
        store,
        embedding,
        DOC_IDS,
        workspace_id=WORKSPACE_ID,
        agent_id=AGENT_ID,
    )
    retriever = DenseRetriever(embedding, store)
    rows = load_qa(QA_IDS)

    recalled = 0
    for row in rows:
        chunks = await retriever.retrieve(
            Query(text=row["question"]["en"], agent_id=AGENT_ID, k=5),
            WorkspaceContext(workspace_id=WORKSPACE_ID),
        )
        if row["doc_id"] in {chunk.source_id for chunk in chunks}:
            recalled += 1

    assert recalled == len(rows)
