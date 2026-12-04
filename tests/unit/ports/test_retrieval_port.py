"""Tests for the retrieval port and its deterministic in-memory fake."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from felops.domain.retrieval_types import Filter, Query, RetrievedChunk
from felops.domain.workspace import WorkspaceContext
from felops.ports.retrieval import RetrievalStrategy
from tests.fakes.retriever import FakeRetriever


def _chunk(
    chunk_id: str,
    *,
    score: float = 0.0,
    content: str = "chunk text",
    source_id: str = "src-1",
    metadata: dict[str, object] | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_id=source_id,
        content=content,
        score=score,
        metadata=metadata or {},
    )


def _query(**values: object) -> Query:
    return Query(**{"text": "q", "agent_id": "ag-1", **values})


def _ctx(workspace_id: str = "ws-1") -> WorkspaceContext:
    return WorkspaceContext(workspace_id=workspace_id)


class TestQuery:
    def test_defaults(self) -> None:
        query = Query(text="shipping policy", agent_id="agent-1")
        assert query.text == "shipping policy"
        assert query.agent_id == "agent-1"
        assert query.source_id is None
        assert query.k == 8
        assert query.filter == Filter()

    def test_explicit_k_source_and_filter(self) -> None:
        query_filter = Filter(must=[{"key": "language", "match": {"value": "en"}}])
        query = Query(
            text="shipping",
            agent_id="agent-1",
            source_id="source-1",
            k=3,
            filter=query_filter,
        )
        assert query.k == 3
        assert query.source_id == "source-1"
        assert query.filter == query_filter

    @pytest.mark.parametrize("text", ["", "   ", "\t\n", "\u00a0"])
    def test_blank_text_rejected(self, text: str) -> None:
        with pytest.raises(ValidationError):
            Query(text=text, agent_id="agent-1")

    @pytest.mark.parametrize("agent_id", ["", "   ", "\t\n", "\u00a0"])
    def test_blank_agent_id_rejected(self, agent_id: str) -> None:
        with pytest.raises(ValidationError):
            Query(text="q", agent_id=agent_id)

    def test_required_agent_id(self) -> None:
        with pytest.raises(ValidationError):
            Query(text="q")  # type: ignore[call-arg]

    @pytest.mark.parametrize("source_id", ["", "   ", "\t\n", "\u00a0"])
    def test_blank_source_id_rejected(self, source_id: str) -> None:
        with pytest.raises(ValidationError):
            Query(text="q", agent_id="agent-1", source_id=source_id)

    @pytest.mark.parametrize("k", [0, -1, -100])
    def test_non_positive_k_rejected(self, k: int) -> None:
        with pytest.raises(ValidationError):
            Query(text="q", agent_id="agent-1", k=k)

    def test_frozen(self) -> None:
        query = _query()
        with pytest.raises(ValidationError):
            query.k = 9  # type: ignore[misc]

    def test_text_is_not_mutated(self) -> None:
        query = Query(text="  padded question  ", agent_id="agent-1")
        assert query.text == "  padded question  "


class TestFilter:
    def test_defaults_to_no_conditions(self) -> None:
        assert Filter().must == []

    def test_accepts_must_conditions(self) -> None:
        condition = {"key": "language", "match": {"value": "en"}}
        assert Filter(must=[condition]).must == [condition]

    def test_frozen(self) -> None:
        query_filter = Filter()
        with pytest.raises(ValidationError):
            query_filter.must = [{"key": "language"}]  # type: ignore[misc]


class TestWorkspaceContext:
    def test_creation_has_workspace_only(self) -> None:
        ctx = _ctx("ws-9")
        assert ctx.workspace_id == "ws-9"
        assert set(WorkspaceContext.model_fields) == {"workspace_id"}

    @pytest.mark.parametrize("value", [""])
    def test_blank_workspace_id_rejected(self, value: str) -> None:
        with pytest.raises(ValidationError):
            WorkspaceContext(workspace_id=value)

    def test_workspace_id_required(self) -> None:
        with pytest.raises(ValidationError):
            WorkspaceContext()  # type: ignore[call-arg]

    def test_frozen(self) -> None:
        ctx = _ctx()
        with pytest.raises(ValidationError):
            ctx.workspace_id = "ws-2"  # type: ignore[misc]


class TestRetrievalStrategyProtocol:
    def test_fake_retriever_satisfies_protocol(self) -> None:
        assert isinstance(FakeRetriever(), RetrievalStrategy)

    def test_plain_object_does_not_satisfy_protocol(self) -> None:
        class NotARetriever:
            pass

        assert not isinstance(NotARetriever(), RetrievalStrategy)


class TestFakeRetriever:
    @pytest.mark.asyncio
    async def test_empty_retriever_returns_empty(self) -> None:
        assert await FakeRetriever().retrieve(_query(), _ctx()) == []

    @pytest.mark.asyncio
    async def test_default_chunks_returned_when_scope_is_unseeded(self) -> None:
        retriever = FakeRetriever([_chunk("c-1"), _chunk("c-2")])
        chunks = await retriever.retrieve(_query(), _ctx("ws-a"))
        assert [chunk.chunk_id for chunk in chunks] == ["c-1", "c-2"]

    @pytest.mark.asyncio
    async def test_top_k_truncates_after_score_ordering(self) -> None:
        retriever = FakeRetriever([_chunk(f"c-{i}", score=i / 10) for i in range(5)])
        chunks = await retriever.retrieve(_query(k=2), _ctx())
        assert [chunk.chunk_id for chunk in chunks] == ["c-4", "c-3"]

    @pytest.mark.asyncio
    async def test_scores_ordered_descending(self) -> None:
        retriever = FakeRetriever(
            [
                _chunk("low", score=0.2),
                _chunk("high", score=0.9),
                _chunk("mid", score=0.5),
            ]
        )
        chunks = await retriever.retrieve(_query(k=5), _ctx())
        assert [chunk.chunk_id for chunk in chunks] == ["high", "mid", "low"]

    @pytest.mark.asyncio
    async def test_equal_scores_keep_insertion_order(self) -> None:
        retriever = FakeRetriever([_chunk("first"), _chunk("second"), _chunk("third")])
        chunks = await retriever.retrieve(_query(), _ctx())
        assert [chunk.chunk_id for chunk in chunks] == ["first", "second", "third"]

    @pytest.mark.asyncio
    async def test_scoped_chunks_are_isolated_by_workspace_and_agent(self) -> None:
        retriever = FakeRetriever()
        retriever.seed([_chunk("ws1-agent1")], workspace_id="ws-1", agent_id="ag-1")
        retriever.seed([_chunk("ws1-agent2")], workspace_id="ws-1", agent_id="ag-2")
        retriever.seed([_chunk("ws2-agent1")], workspace_id="ws-2", agent_id="ag-1")

        assert [chunk.chunk_id for chunk in await retriever.retrieve(_query(), _ctx("ws-1"))] == [
            "ws1-agent1"
        ]
        assert [
            chunk.chunk_id
            for chunk in await retriever.retrieve(_query(agent_id="ag-2"), _ctx("ws-1"))
        ] == ["ws1-agent2"]
        assert [chunk.chunk_id for chunk in await retriever.retrieve(_query(), _ctx("ws-2"))] == [
            "ws2-agent1"
        ]
        assert await retriever.retrieve(_query(agent_id="ag-2"), _ctx("ws-2")) == []

    @pytest.mark.asyncio
    async def test_scoped_bucket_shadows_default_with_default_fallback_elsewhere(self) -> None:
        retriever = FakeRetriever([_chunk("default")])
        retriever.add(_chunk("scoped"), workspace_id="ws-1", agent_id="ag-1")

        assert [chunk.chunk_id for chunk in await retriever.retrieve(_query(), _ctx())] == [
            "scoped"
        ]
        assert [
            chunk.chunk_id
            for chunk in await retriever.retrieve(_query(), _ctx("ws-other"))
        ] == ["default"]

    def test_seed_requires_both_scope_ids(self) -> None:
        with pytest.raises(ValueError):
            FakeRetriever().seed([_chunk("c")], workspace_id="ws-1")

    @pytest.mark.asyncio
    async def test_source_id_narrows_results(self) -> None:
        retriever = FakeRetriever(
            [_chunk("a", source_id="src-a"), _chunk("b", source_id="src-b")]
        )
        chunks = await retriever.retrieve(_query(source_id="src-b"), _ctx())
        assert [chunk.chunk_id for chunk in chunks] == ["b"]

    @pytest.mark.asyncio
    async def test_filter_must_matches_metadata_conditions(self) -> None:
        retriever = FakeRetriever(
            [
                _chunk("english-public", metadata={"language": "en", "status": "public"}),
                _chunk("english-private", metadata={"language": "en", "status": "private"}),
                _chunk("arabic-public", metadata={"language": "ar", "status": "public"}),
            ]
        )
        chunks = await retriever.retrieve(
            _query(
                filter=Filter(
                    must=[
                        {"key": "language", "match": {"value": "en"}},
                        {"key": "status", "match": {"value": "public"}},
                    ]
                )
            ),
            _ctx(),
        )
        assert [chunk.chunk_id for chunk in chunks] == ["english-public"]

    @pytest.mark.asyncio
    async def test_workspace_filter_cannot_bypass_context_scope(self) -> None:
        retriever = FakeRetriever()
        retriever.seed(
            [_chunk("ws1", metadata={"workspace_id": "ws-1"})],
            workspace_id="ws-1",
            agent_id="ag-1",
        )
        retriever.seed(
            [_chunk("ws2", metadata={"workspace_id": "ws-2"})],
            workspace_id="ws-2",
            agent_id="ag-1",
        )

        chunks = await retriever.retrieve(
            _query(filter=Filter(must=[{"key": "workspace_id", "match": {"value": "ws-2"}}])),
            _ctx("ws-1"),
        )
        assert [chunk.chunk_id for chunk in chunks] == ["ws1"]

    @pytest.mark.asyncio
    async def test_records_query_and_workspace_context(self) -> None:
        retriever = FakeRetriever([_chunk("c-1")])
        query = Query(text="shipping", agent_id="ag-1", k=2)
        ctx = _ctx()
        await retriever.retrieve(query, ctx)

        assert retriever.calls == [(query, ctx)]

    @pytest.mark.asyncio
    async def test_records_calls_before_failure(self) -> None:
        retriever = FakeRetriever(forced_exception=RuntimeError("boom"))
        query, ctx = _query(), _ctx()
        with pytest.raises(RuntimeError, match="boom"):
            await retriever.retrieve(query, ctx)
        assert retriever.calls == [(query, ctx)]

    @pytest.mark.asyncio
    async def test_forced_exception_can_be_set_later(self) -> None:
        retriever = FakeRetriever([_chunk("c-1")])
        retriever.forced_exception = TimeoutError("vector store down")
        with pytest.raises(TimeoutError):
            await retriever.retrieve(_query(), _ctx())

    @pytest.mark.asyncio
    async def test_keyword_matching_boosts_overlap(self) -> None:
        retriever = FakeRetriever(
            [
                _chunk("unrelated", score=0.5, content="refund policy"),
                _chunk("related", score=0.5, content="shipping address update"),
            ],
            keyword_matching=True,
        )
        chunks = await retriever.retrieve(_query(text="shipping address"), _ctx())
        assert [chunk.chunk_id for chunk in chunks] == ["related", "unrelated"]

    @pytest.mark.asyncio
    async def test_keyword_matching_off_by_default(self) -> None:
        retriever = FakeRetriever(
            [
                _chunk("unrelated", score=0.5, content="refund policy"),
                _chunk("related", score=0.5, content="shipping address update"),
            ]
        )
        chunks = await retriever.retrieve(_query(text="shipping address"), _ctx())
        assert [chunk.chunk_id for chunk in chunks] == ["unrelated", "related"]
