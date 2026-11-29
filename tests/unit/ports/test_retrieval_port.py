"""Tests for the retrieval port (``felops.ports.retrieval``) and its fake.

Covers the Pydantic query/context value objects, runtime protocol conformance,
and the deterministic behaviour of ``tests.fakes.retriever.FakeRetriever``:
scope isolation, top-k, score ordering, call capture, and forced failure.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from felops.domain.state import Chunk
from felops.ports.retrieval import RetrievalContext, RetrievalQuery, RetrievalStrategy
from tests.fakes.retriever import FakeRetriever


def _chunk(
    chunk_id: str,
    *,
    score: float = 0.0,
    content: str = "chunk text",
    source_id: str = "src-1",
) -> Chunk:
    return Chunk(chunk_id=chunk_id, source_id=source_id, content=content, score=score)


def _ctx(workspace_id: str = "ws-1", agent_id: str = "ag-1") -> RetrievalContext:
    return RetrievalContext(workspace_id=workspace_id, agent_id=agent_id)


# ---------------------------------------------------------------------------
# RetrievalQuery
# ---------------------------------------------------------------------------


class TestRetrievalQuery:
    def test_defaults(self) -> None:
        query = RetrievalQuery(text="shipping policy")
        assert query.text == "shipping policy"
        assert query.k == 5

    def test_explicit_k(self) -> None:
        assert RetrievalQuery(text="x", k=3).k == 3

    @pytest.mark.parametrize("text", ["", "   ", "\t\n", "\u00a0"])
    def test_blank_text_rejected(self, text: str) -> None:
        with pytest.raises(ValidationError):
            RetrievalQuery(text=text)

    @pytest.mark.parametrize("k", [0, -1, -100])
    def test_non_positive_k_rejected(self, k: int) -> None:
        with pytest.raises(ValidationError):
            RetrievalQuery(text="x", k=k)

    def test_frozen(self) -> None:
        query = RetrievalQuery(text="x")
        with pytest.raises(ValidationError):
            query.k = 9  # type: ignore[misc]

    def test_text_is_not_mutated(self) -> None:
        """Validation rejects blank text but preserves the caller's text."""
        query = RetrievalQuery(text="  padded question  ")
        assert query.text == "  padded question  "


# ---------------------------------------------------------------------------
# RetrievalContext
# ---------------------------------------------------------------------------


class TestRetrievalContext:
    def test_creation(self) -> None:
        ctx = _ctx("ws-9", "ag-9")
        assert ctx.workspace_id == "ws-9"
        assert ctx.agent_id == "ag-9"

    @pytest.mark.parametrize("field", ["workspace_id", "agent_id"])
    @pytest.mark.parametrize("value", ["", "   ", "\t"])
    def test_blank_ids_rejected(self, field: str, value: str) -> None:
        values = {"workspace_id": "ws-1", "agent_id": "ag-1"}
        values[field] = value
        with pytest.raises(ValidationError):
            RetrievalContext(**values)

    def test_missing_ids_rejected(self) -> None:
        with pytest.raises(ValidationError):
            RetrievalContext(workspace_id="ws-1")  # type: ignore[call-arg]

    def test_frozen(self) -> None:
        ctx = _ctx()
        with pytest.raises(ValidationError):
            ctx.workspace_id = "ws-2"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


class TestRetrievalStrategyProtocol:
    def test_fake_retriever_satisfies_protocol(self) -> None:
        assert isinstance(FakeRetriever(), RetrievalStrategy)

    def test_plain_object_does_not_satisfy_protocol(self) -> None:
        class NotARetriever:
            pass

        assert not isinstance(NotARetriever(), RetrievalStrategy)


# ---------------------------------------------------------------------------
# FakeRetriever behaviour
# ---------------------------------------------------------------------------


class TestFakeRetriever:
    @pytest.mark.asyncio
    async def test_empty_retriever_returns_empty(self) -> None:
        assert await FakeRetriever().retrieve(RetrievalQuery(text="q"), _ctx()) == []

    @pytest.mark.asyncio
    async def test_default_chunks_returned_for_any_scope(self) -> None:
        retriever = FakeRetriever([_chunk("c-1"), _chunk("c-2")])
        chunks = await retriever.retrieve(RetrievalQuery(text="q"), _ctx("ws-a", "ag-a"))
        assert [c.chunk_id for c in chunks] == ["c-1", "c-2"]

    @pytest.mark.asyncio
    async def test_top_k_truncates(self) -> None:
        retriever = FakeRetriever([_chunk(f"c-{i}", score=i / 10) for i in range(5)])
        chunks = await retriever.retrieve(RetrievalQuery(text="q", k=2), _ctx())
        assert len(chunks) == 2

    @pytest.mark.asyncio
    async def test_scores_ordered_descending(self) -> None:
        retriever = FakeRetriever(
            [
                _chunk("low", score=0.2),
                _chunk("high", score=0.9),
                _chunk("mid", score=0.5),
            ]
        )
        chunks = await retriever.retrieve(RetrievalQuery(text="q", k=5), _ctx())
        assert [c.chunk_id for c in chunks] == ["high", "mid", "low"]

    @pytest.mark.asyncio
    async def test_equal_scores_keep_insertion_order(self) -> None:
        retriever = FakeRetriever([_chunk("first"), _chunk("second"), _chunk("third")])
        chunks = await retriever.retrieve(RetrievalQuery(text="q"), _ctx())
        assert [c.chunk_id for c in chunks] == ["first", "second", "third"]

    @pytest.mark.asyncio
    async def test_scoped_chunks_are_isolated(self) -> None:
        retriever = FakeRetriever()
        retriever.seed([_chunk("a")], workspace_id="ws-1", agent_id="ag-1")
        retriever.seed([_chunk("b")], workspace_id="ws-1", agent_id="ag-2")
        retriever.seed([_chunk("c")], workspace_id="ws-2", agent_id="ag-1")

        query = RetrievalQuery(text="q")
        assert [c.chunk_id for c in await retriever.retrieve(query, _ctx("ws-1", "ag-1"))] == [
            "a"
        ]
        assert [c.chunk_id for c in await retriever.retrieve(query, _ctx("ws-1", "ag-2"))] == [
            "b"
        ]
        assert [c.chunk_id for c in await retriever.retrieve(query, _ctx("ws-2", "ag-1"))] == [
            "c"
        ]
        assert await retriever.retrieve(query, _ctx("ws-2", "ag-2")) == []

    @pytest.mark.asyncio
    async def test_scoped_chunks_shadow_defaults(self) -> None:
        retriever = FakeRetriever([_chunk("default")])
        retriever.add(_chunk("scoped"), workspace_id="ws-1", agent_id="ag-1")

        query = RetrievalQuery(text="q")
        assert [c.chunk_id for c in await retriever.retrieve(query, _ctx())] == ["scoped"]
        assert [c.chunk_id for c in await retriever.retrieve(query, _ctx("ws-2", "ag-2"))] == [
            "default"
        ]

    def test_seed_requires_both_scope_ids(self) -> None:
        with pytest.raises(ValueError):
            FakeRetriever().seed([_chunk("c")], workspace_id="ws-1")

    @pytest.mark.asyncio
    async def test_records_calls(self) -> None:
        retriever = FakeRetriever([_chunk("c-1")])
        query = RetrievalQuery(text="shipping", k=2)
        ctx = _ctx()
        await retriever.retrieve(query, ctx)

        assert retriever.calls == [(query, ctx)]

    @pytest.mark.asyncio
    async def test_records_calls_before_failure(self) -> None:
        retriever = FakeRetriever(forced_exception=RuntimeError("boom"))
        with pytest.raises(RuntimeError, match="boom"):
            await retriever.retrieve(RetrievalQuery(text="q"), _ctx())
        assert len(retriever.calls) == 1

    @pytest.mark.asyncio
    async def test_forced_exception_can_be_set_later(self) -> None:
        retriever = FakeRetriever([_chunk("c-1")])
        retriever.forced_exception = TimeoutError("vector store down")
        with pytest.raises(TimeoutError):
            await retriever.retrieve(RetrievalQuery(text="q"), _ctx())

    @pytest.mark.asyncio
    async def test_keyword_matching_boosts_overlap(self) -> None:
        retriever = FakeRetriever(
            [
                _chunk("unrelated", score=0.5, content="refund policy"),
                _chunk("related", score=0.5, content="shipping address update"),
            ],
            keyword_matching=True,
        )
        chunks = await retriever.retrieve(RetrievalQuery(text="shipping address"), _ctx())
        assert [c.chunk_id for c in chunks] == ["related", "unrelated"]

    @pytest.mark.asyncio
    async def test_keyword_matching_off_by_default(self) -> None:
        retriever = FakeRetriever(
            [
                _chunk("unrelated", score=0.5, content="refund policy"),
                _chunk("related", score=0.5, content="shipping address update"),
            ]
        )
        chunks = await retriever.retrieve(RetrievalQuery(text="shipping address"), _ctx())
        assert [c.chunk_id for c in chunks] == ["unrelated", "related"]
