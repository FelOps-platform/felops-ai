from __future__ import annotations

import httpx
import pytest
from tests.fakes.retrieval import FakeEmbeddingModel, FakeVectorStore

from felops.domain.ingestion import (
    ChunkingConfig,
    IngestionErrorCode,
    IngestionSource,
    IngestionStatus,
    SourceType,
)
from felops.services.ingestion import FixedSizeChunker, HttpTextFetcher, IngestionPipeline

pytestmark = pytest.mark.asyncio


def source(kind: SourceType = SourceType.TEXT, ref: str = "hello world") -> IngestionSource:
    return IngestionSource(
        workspace_id="w", agent_id="a", source_id="s", type=kind, name="name", ref=ref
    )


def pipeline(*, model=None, store=None, **kwargs):
    return IngestionPipeline(
        model or FakeEmbeddingModel(),
        store or FakeVectorStore(),
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=5, chunk_overlap=0)),
        **kwargs,
    )


@pytest.mark.parametrize("text", ["hello world", "مرحبا بالعالم"])
async def test_text_happy_path(text):
    store = FakeVectorStore()
    result = await pipeline(store=store).ingest(source(ref=text))
    assert result.status is IngestionStatus.READY
    assert result.chunks >= 1 and result.content_hash
    assert store.upsert_calls == 1


async def test_txt_happy_path_with_fetcher():
    class Fetcher:
        async def fetch(self, ref):
            assert ref == "https://example.com/a.txt"
            return "hello file".encode()

    result = await pipeline(text_fetcher=Fetcher()).ingest(
        source(SourceType.TXT, "https://example.com/a.txt")
    )
    assert result.status is IngestionStatus.READY


@pytest.mark.parametrize("kind", [SourceType.PDF, SourceType.DOCX, SourceType.URL])
async def test_unsupported_type(kind):
    result = await pipeline().ingest(source(kind, "something"))
    assert result.status is IngestionStatus.FAILED
    assert result.error is IngestionErrorCode.UNSUPPORTED_TYPE


async def test_empty_text():
    result = await pipeline().ingest(source(ref="  \n "))
    assert result.error is IngestionErrorCode.EMPTY_CONTENT


@pytest.mark.parametrize("status,retryable", [(404, False), (500, True), (302, False)])
async def test_http_status_failures(status, retryable):
    def handler(request):
        return httpx.Response(status, headers={"content-type": "text/plain"})

    fetcher = HttpTextFetcher(
        transport=httpx.MockTransport(handler),
        resolver=lambda *a, **k: [(None, None, None, None, ("93.184.216.34", 0))],
    )
    with pytest.raises(Exception) as err:
        await fetcher.fetch("https://example.com/file")
    assert err.value.code is IngestionErrorCode.FETCH_FAILED
    assert err.value.retryable is retryable


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.2", "169.254.169.254", "::1"])
async def test_ssrf_rejected(ip):
    fetcher = HttpTextFetcher(resolver=lambda *a, **k: [(None, None, None, None, (ip, 0))])
    with pytest.raises(Exception) as err:
        await fetcher.fetch("https://example.com/file")
    assert err.value.code is IngestionErrorCode.FETCH_FAILED


async def test_html_and_oversized_rejected():
    def public(*args, **kwargs):
        return [(None, None, None, None, ("93.184.216.34", 0))]

    html = HttpTextFetcher(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, headers={"content-type": "text/html"}, content=b"x")
        ),
        resolver=public,
    )
    with pytest.raises(Exception):
        await html.fetch("https://example.com")
    big = HttpTextFetcher(
        max_bytes=3,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, headers={"content-type": "text/plain"}, content=b"four")
        ),
        resolver=public,
    )
    with pytest.raises(Exception) as err:
        await big.fetch("https://example.com")
    assert err.value.code is IngestionErrorCode.VALIDATION_ERROR


@pytest.mark.parametrize(
    "model",
    [
        FakeEmbeddingModel(forced_exception=RuntimeError()),
        FakeEmbeddingModel(wrong_count=True),
        FakeEmbeddingModel(wrong_dim=True),
        FakeEmbeddingModel(nan_vector=True),
    ],
)
async def test_embedding_failures_do_not_upsert(model):
    store = FakeVectorStore()
    result = await pipeline(model=model, store=store).ingest(source())
    assert result.error is IngestionErrorCode.EMBED_FAILED
    assert store.upsert_calls == 0


async def test_inf_embedding_rejected():
    class Model(FakeEmbeddingModel):
        async def embed_documents(self, texts):
            from felops.domain.retrieval_types import Vector

            return [Vector(dense=[float("inf")] + [0.0] * (self.dim - 1)) for _ in texts]

    store = FakeVectorStore()
    result = await pipeline(model=Model(), store=store).ingest(source())
    assert result.error is IngestionErrorCode.EMBED_FAILED and store.upsert_calls == 0


async def test_upsert_failure_and_batching_idempotency():
    bad = await pipeline(store=FakeVectorStore(forced_exception=RuntimeError())).ingest(source())
    assert bad.error is IngestionErrorCode.UPSERT_FAILED
    store = FakeVectorStore()
    p = IngestionPipeline(
        FakeEmbeddingModel(),
        store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=2, chunk_overlap=0)),
        embed_batch_size=2,
        upsert_batch_size=2,
    )
    src = source(ref="abcdefghij")
    first = await p.ingest(src)
    assert first.status is IngestionStatus.READY and store.upsert_calls == 3
    prior = len(store._data[("w", "a", "s")])
    second = await p.ingest(src)
    assert second.content_hash == first.content_hash
    assert len(store._data[("w", "a", "s")]) == prior


async def test_real_network_request_pins_ip_preserves_host_and_sni(monkeypatch):
    import felops.services.ingestion.fetcher as fetcher_module

    requests = []

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def build_request(self, method, url, *, headers, extensions):
            request = httpx.Request(method, url, headers=headers, extensions=extensions)
            requests.append(request)
            return request

        async def send(self, request, *, stream):
            return httpx.Response(
                200,
                headers={"content-type": "text/plain"},
                content=b"ok",
                request=request,
            )

    monkeypatch.setattr(fetcher_module.httpx, "AsyncClient", Client)
    fetcher = HttpTextFetcher(
        resolver=lambda *args, **kwargs: [(None, None, None, None, ("93.184.216.34", 443))]
    )
    assert await fetcher.fetch("https://Example.com:8443/document") == b"ok"
    request = requests[0]
    assert request.url.host == "93.184.216.34"
    assert request.url.port == 8443
    assert request.headers["host"] == "Example.com:8443"
    assert request.extensions["sni_hostname"] == "example.com"


async def test_custom_transport_keeps_original_request_url():
    requested = []

    def handler(request):
        requested.append(request)
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"ok")

    fetcher = HttpTextFetcher(
        transport=httpx.MockTransport(handler),
        resolver=lambda *args, **kwargs: [(None, None, None, None, ("93.184.216.34", 443))],
    )
    assert await fetcher.fetch("https://example.com/path") == b"ok"
    assert str(requested[0].url) == "https://example.com/path"


async def test_inline_text_enforces_utf8_byte_limit():
    store = FakeVectorStore()
    result = await pipeline(store=store, max_bytes=3).ingest(source(ref="مرحبا"))
    assert result.status is IngestionStatus.FAILED
    assert result.error is IngestionErrorCode.VALIDATION_ERROR
    assert store.upsert_calls == 0


async def test_dns_resolution_timeout_is_retryable_fetch_failure():
    import asyncio

    async def slow_resolver(*args, **kwargs):
        await asyncio.sleep(1)
        return [(None, None, None, None, ("93.184.216.34", 443))]

    fetcher = HttpTextFetcher(timeout_seconds=0.001, resolver=slow_resolver)
    with pytest.raises(Exception) as err:
        await fetcher.fetch("https://example.com/path")
    assert err.value.code is IngestionErrorCode.FETCH_FAILED
    assert err.value.message == "DNS resolution timed out"
    assert err.value.retryable is True
