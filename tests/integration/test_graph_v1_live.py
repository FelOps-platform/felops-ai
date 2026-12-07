"""Credentialed end-to-end Graph v1 coverage using real TEI and Qdrant services."""

from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import HumanMessage
from qdrant_client import AsyncQdrantClient, models

from felops.adapters.embedding import TeiEmbeddingModel
from felops.adapters.ingestion.chunker import FixedSizeChunker
from felops.adapters.llm import LiteLLMProvider
from felops.adapters.prompts import FilePromptStore
from felops.adapters.vector import QdrantConfig, QdrantVectorStore
from felops.app.settings import Settings
from felops.domain.ingestion import ChunkingConfig, IngestionSource, IngestionStatus, SourceType
from felops.domain.retrieval_types import Query, RetrievedChunk
from felops.domain.state import AgentConfig, AgentInstructions, AgentState
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import build_graph, make_thread_config
from felops.ports.llm import LLMChunk, LLMError, LLMRequest, ProviderCaps
from felops.services.ingestion import IngestionPipeline
from felops.services.retrieval import DenseRetriever

ROOT = Path(__file__).resolve().parents[2]
_ENV_FILE = ROOT / ".env"


def _has_valid_trailing(value: str, end: int) -> bool:
    trailing = value[end + 1 :].strip()
    return not trailing or trailing.startswith("#")


def _unquote_env_value(value: str) -> str | None:
    if len(value) < 2 or value[0] not in ('"', "'"):
        return None
    end = value.find(value[0], 1)
    if end == -1 or not _has_valid_trailing(value, end):
        return None
    return value[1:end]


def _parse_env_value(raw: str) -> str:
    value = raw.strip()
    unquoted = _unquote_env_value(value)
    if unquoted is not None:
        return unquoted
    return value.split("#", 1)[0].strip()


_EXPORT_PREFIX = re.compile(r"^export\s+(.*)$")


def _parse_env_line(raw: str) -> tuple[str, str] | None:
    line = raw.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    match = _EXPORT_PREFIX.match(line)
    if match is not None:
        line = match.group(1)
    key, _, value = line.partition("=")
    key, value = key.strip(), _parse_env_value(value)
    if not key or not value:
        return None
    return key, value


def _load_env_file(path: Path) -> None:
    """Load .env values only where the invoking shell left them unset."""
    if path.is_file():
        for raw in path.read_text(encoding="utf-8").splitlines():
            parsed = _parse_env_line(raw)
            if parsed is not None:
                os.environ.setdefault(*parsed)


_load_env_file(_ENV_FILE)


def _valid_api_key(value: str) -> bool:
    normalized = value.strip().casefold()
    if not normalized:
        return False
    placeholders = {"your_api_key_here", "changeme", "change_me", "placeholder", "api_key"}
    return not (
        normalized in placeholders
        or normalized.startswith(("your_", "replace_", "${", "<"))
        or normalized.endswith(">")
        or "placeholder" in normalized
    )


class _FixtureTextFetcher:
    async def fetch(self, ref: str) -> bytes:
        return Path(ref).read_bytes()


class _ObservedLLM:
    """Remember retryable rate limits swallowed by the graph's safe fallback."""

    def __init__(self, provider: LiteLLMProvider) -> None:
        self._provider = provider
        self.capabilities = provider.capabilities
        self.rate_limit_error: LLMError | None = None
        self.requests: list[LLMRequest] = []

    async def complete(self, request: LLMRequest) -> Any:
        self.requests.append(request)
        try:
            return await self._provider.complete(request)
        except LLMError as exc:
            detail = str(exc)
            if exc.retryable and ("RateLimitError" in detail or "status=429" in detail):
                self.rate_limit_error = exc
            raise

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        self.requests.append(request)
        try:
            async for chunk in self._provider.stream(request):
                yield chunk
        except LLMError as exc:
            detail = str(exc)
            if exc.retryable and ("RateLimitError" in detail or "status=429" in detail):
                self.rate_limit_error = exc
            raise


async def _probe_qdrant(url: str, *, api_key: str | None, timeout: int) -> None:
    client = AsyncQdrantClient(url=url, api_key=api_key, timeout=min(timeout, 5))
    try:
        await client.collection_exists("__felops_graph_v1_health__")
    except Exception as exc:  # pragma: no cover - external service availability
        pytest.skip(f"Qdrant is not reachable at {url}: {type(exc).__name__}")
    finally:
        await client.close()


async def _probe_tei(url: str) -> None:
    health_url = f"{url.rstrip('/')}/health"
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(health_url)
            response.raise_for_status()
    except Exception as exc:  # pragma: no cover - external service availability
        pytest.skip(f"TEI is not reachable at {health_url}: {type(exc).__name__}")


def _load_shipping_qa() -> dict[str, Any]:
    with (ROOT / "fixtures/qa/qa_seed.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("id") == "qa-001":
                assert record.get("doc_id") == "shipping-delivery"
                return record
    raise AssertionError("qa-001 was not found in fixtures/qa/qa_seed.jsonl")


def _source(locale: str, *, workspace_id: str, agent_id: str, source_id: str) -> IngestionSource:
    path = ROOT / (
        "fixtures/kb/en/shipping-delivery.txt"
        if locale == "en"
        else "fixtures/kb/ar/shipping-delivery.ar.txt"
    )
    if locale == "en":
        source_type = SourceType.TEXT
        ref = path.read_text(encoding="utf-8")
    else:
        source_type = SourceType.TXT
        ref = str(path)
    return IngestionSource(
        workspace_id=workspace_id,
        agent_id=agent_id,
        source_id=source_id,
        type=source_type,
        name=path.name,
        ref=ref,
    )


async def _ingested_chunk_ids(
    client: AsyncQdrantClient,
    collection: str,
    *,
    workspace_id: str,
    agent_id: str,
    source_id: str,
) -> set[str]:
    points, _ = await client.scroll(
        collection_name=collection,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="workspace_id", match=models.MatchValue(value=workspace_id)
                ),
                models.FieldCondition(key="agent_id", match=models.MatchValue(value=agent_id)),
                models.FieldCondition(key="source_id", match=models.MatchValue(value=source_id)),
            ]
        ),
        limit=1000,
        with_payload=True,
        with_vectors=False,
    )
    return {
        item_id
        for point in points
        if (item_id := (point.payload or {}).get("_felops_item_id")) is not None
    }


def _skip_if_rate_limited(provider: _ObservedLLM, provider_name: str) -> None:
    if provider.rate_limit_error is not None:
        pytest.skip(f"{provider_name} rate limit hit (free tier)")


pytestmark = pytest.mark.live


@pytest.mark.asyncio
async def test_graph_v1_answers_bilingual_shipping_questions_with_real_rag() -> None:
    api_key = os.getenv("LLM__API_KEY", "").strip()
    if not _valid_api_key(api_key):
        pytest.skip("LLM__API_KEY is missing or is a placeholder")

    embedding_url = os.getenv("EMBEDDING__URL", "http://localhost:8081").strip()
    embedding_url = embedding_url or "http://localhost:8081"
    qdrant_url = os.getenv("VECTOR__URL", "http://localhost:6333").strip()
    qdrant_url = qdrant_url or "http://localhost:6333"
    settings = Settings(
        embedding={"url": embedding_url},
        vector={"url": qdrant_url},
    )

    await _probe_qdrant(
        qdrant_url,
        api_key=settings.vector.api_key,
        timeout=settings.vector.timeout,
    )
    await _probe_tei(embedding_url)

    collection = f"felops_live_graph_v1_{uuid.uuid4().hex[:12]}"
    workspace_id = f"live-ws-{uuid.uuid4().hex}"
    agent_id = f"live-agent-{uuid.uuid4().hex}"
    sources = {
        locale: _source(
            locale,
            workspace_id=workspace_id,
            agent_id=agent_id,
            source_id=f"shipping-{locale}-{uuid.uuid4().hex}",
        )
        for locale in ("en", "ar")
    }
    embedding: TeiEmbeddingModel | None = None
    vector_store: QdrantVectorStore | None = None
    admin_client: AsyncQdrantClient | None = None
    collection_may_exist = False

    try:
        embedding = TeiEmbeddingModel(settings.embedding.to_tei_config())
        base_qdrant_config = settings.vector.to_qdrant_config()
        vector_store = QdrantVectorStore(
            QdrantConfig(
                url=qdrant_url,
                api_key=base_qdrant_config.api_key,
                collection_name=collection,
                timeout=settings.vector.timeout,
                distance=base_qdrant_config.distance,
            )
        )
        admin_client = AsyncQdrantClient(
            url=qdrant_url,
            api_key=settings.vector.api_key,
            timeout=settings.vector.timeout,
        )
        pipeline = IngestionPipeline(
            embedding,
            vector_store,
            text_fetcher=_FixtureTextFetcher(),
            chunker=FixedSizeChunker(ChunkingConfig(chunk_size=240, chunk_overlap=30)),
        )

        ingested_ids: dict[str, set[str]] = {}
        for locale in ("en", "ar"):
            source = sources[locale]
            collection_may_exist = True
            result = await pipeline.ingest(source)
            assert result.status is IngestionStatus.READY
            assert result.chunks > 0
            ingested_ids[locale] = await _ingested_chunk_ids(
                admin_client,
                collection,
                workspace_id=workspace_id,
                agent_id=agent_id,
                source_id=source.source_id,
            )
            assert len(ingested_ids[locale]) == result.chunks

        qa = _load_shipping_qa()
        retriever = DenseRetriever(embedding, vector_store)
        context = WorkspaceContext(workspace_id=workspace_id)
        for locale in ("en", "ar"):
            direct_chunks = await retriever.retrieve(
                Query(
                    text=qa["question"][locale],
                    agent_id=agent_id,
                    source_id=sources[locale].source_id,
                    k=5,
                ),
                context,
            )
            assert direct_chunks
            assert all(chunk.source_id == sources[locale].source_id for chunk in direct_chunks)
            assert all(chunk.content.strip() for chunk in direct_chunks)
            assert {chunk.chunk_id for chunk in direct_chunks} <= ingested_ids[locale]

        provider_name = os.getenv("LLM__PROVIDER", "groq").strip() or "groq"
        model = os.getenv("FELOPS_LIVE_LLM_MODEL", "openai/gpt-oss-20b").strip()
        model = model or "openai/gpt-oss-20b"
        llm = _ObservedLLM(
            LiteLLMProvider(
                provider=provider_name,
                capabilities=ProviderCaps(tools=False, json_mode=True, max_ctx=131_072),
                default_model=model,
                api_key=api_key,
            )
        )
        graph = build_graph(
            llm=llm,
            prompt_store=FilePromptStore(ROOT / "prompts"),
            retriever=retriever,
        )

        arabic_characters = re.compile(r"[\u0600-\u06FF]")
        for locale in ("en", "ar"):
            conversation_id = f"live-{locale}-{uuid.uuid4().hex}"
            state = AgentState(
                workspace_id=workspace_id,
                agent_id=agent_id,
                conversation_id=conversation_id,
                sub_agent_id="customer_support",
                agent_config=AgentConfig(
                    name="Mina Shipping Support",
                    instructions=AgentInstructions(
                        role="Answer shipping questions from verified business knowledge.",
                        language_constraints="Reply in English or Arabic to match the customer.",
                        response_format="Give a concise answer with a clear citation.",
                    ),
                ),
                messages=[HumanMessage(content=qa["question"][locale])],
            )
            request_start = len(llm.requests)
            result = await graph.ainvoke(
                state,
                config=make_thread_config(workspace_id, conversation_id),
            )
            _skip_if_rate_limited(llm, provider_name)

            turn_requests = llm.requests[request_start:]
            assert turn_requests
            reasoner_request = next(
                request
                for request in turn_requests
                if request.metadata.get("node") == "reasoner"
            )
            system_prompt = reasoner_request.messages[0].content
            assert "You are the customer support sub-agent for this business" in system_prompt
            rendered_fields = (
                "Agent name: Mina Shipping Support",
                "Configured role: Answer shipping questions from verified business knowledge.",
                "Language constraints: Reply in English or Arabic to match the customer.",
                "Response format: Give a concise answer with a clear citation.",
            )
            assert "<agent_config_data>" in system_prompt
            assert "</agent_config_data>" in system_prompt
            field_positions = [system_prompt.index(field) for field in rendered_fields]
            assert field_positions == sorted(field_positions)
            assert (
                system_prompt.index("You are the customer support sub-agent") < field_positions[0]
            )
            assert field_positions[-1] < system_prompt.index("Answer the customer")
            assert system_prompt.index("Answer the customer") < system_prompt.index("[1] chunk_id=")

            retrieved_context = result["retrieved_context"]
            assert retrieved_context
            assert all(isinstance(chunk, RetrievedChunk) for chunk in retrieved_context)
            events = result["execution_trace"]
            retrieval_event = next(
                event for event in events if event.event_type == "retrieval.completed"
            )
            assert retrieval_event.data["chunk_count"] >= 1
            final_event = next(event for event in events if event.event_type == "message.final")
            answer = final_event.data["text"]
            assert isinstance(answer, str) and answer.strip()
            assert "25" in answer
            if locale == "ar":
                assert arabic_characters.search(answer)

            context_citations = {(chunk.source_id, chunk.chunk_id) for chunk in retrieved_context}
            citations = final_event.data["citations"]
            assert citations
            assert all(
                (citation["source_id"], citation["chunk_id"]) in context_citations
                for citation in citations
            )
    finally:
        try:
            if collection_may_exist and admin_client is not None:
                if await admin_client.collection_exists(collection):
                    await admin_client.delete_collection(collection)
        finally:
            try:
                if admin_client is not None:
                    await admin_client.close()
            finally:
                try:
                    if vector_store is not None:
                        await vector_store.close()
                finally:
                    if embedding is not None:
                        await embedding.close()
