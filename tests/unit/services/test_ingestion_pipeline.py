from __future__ import annotations

import httpx
import pytest

from felops.adapters.ingestion.chunker import FixedSizeChunker
from felops.adapters.ingestion.fetcher import HttpSourceFetcher, HttpTextFetcher
from felops.adapters.ingestion.heading_chunker import HeadingAwareChunker
from felops.domain.ingestion import (
    ChunkingConfig,
    IngestionError,
    IngestionErrorCode,
    IngestionSource,
    IngestionStatus,
    PageRoute,
    ParsedDocument,
    SourceType,
    TextChunk,
)
from felops.domain.retrieval_types import Vector
from felops.ports.embedding import EmbeddingError
from felops.ports.vector import VectorStoreError
from felops.services.ingestion import IngestionPipeline
from tests.fakes.retrieval import FakeEmbeddingModel, FakeVectorStore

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


async def test_chunk_heading_is_written_to_payload():
    class HeadingChunker:
        def chunk(self, text, *, source, content_hash):
            return [
                TextChunk(
                    id=f"{source.source_id}:0",
                    text=text,
                    chunk_index=0,
                    total_chunks=1,
                    char_start=0,
                    char_end=len(text),
                    heading="Delivery Rates",
                )
            ]

    store = FakeVectorStore()
    result = await IngestionPipeline(
        FakeEmbeddingModel(), store, chunker=HeadingChunker()
    ).ingest(source(ref="hello world"))

    assert result.status is IngestionStatus.READY
    item = next(iter(store._data[("w", "a", "s")].values()))
    assert item.payload["heading"] == "Delivery Rates"


@pytest.mark.parametrize("heading", [None, "", "   "])
async def test_absent_chunk_heading_omits_payload_key(heading):
    class HeadingChunker:
        def chunk(self, text, *, source, content_hash):
            return [
                TextChunk(
                    id=f"{source.source_id}:0",
                    text=text,
                    chunk_index=0,
                    total_chunks=1,
                    char_start=0,
                    char_end=len(text),
                    heading=heading,
                )
            ]

    store = FakeVectorStore()
    result = await IngestionPipeline(
        FakeEmbeddingModel(), store, chunker=HeadingChunker()
    ).ingest(source(ref="hello world"))

    assert result.status is IngestionStatus.READY
    item = next(iter(store._data[("w", "a", "s")].values()))
    assert "heading" not in item.payload


async def test_chunk_heading_path_is_written_to_payload_as_list():
    class HeadingChunker:
        def chunk(self, text, *, source, content_hash):
            return [
                TextChunk(
                    id=f"{source.source_id}:0",
                    text=text,
                    chunk_index=0,
                    total_chunks=1,
                    char_start=0,
                    char_end=len(text),
                    heading="Delivery Tiers",
                    heading_path=("Dar Nour Shipping Policy", "Delivery Tiers"),
                )
            ]

    store = FakeVectorStore()
    result = await IngestionPipeline(
        FakeEmbeddingModel(), store, chunker=HeadingChunker()
    ).ingest(source(ref="hello world"))

    assert result.status is IngestionStatus.READY
    item = next(iter(store._data[("w", "a", "s")].values()))
    assert item.payload["heading"] == "Delivery Tiers"
    assert item.payload["heading_path"] == ["Dar Nour Shipping Policy", "Delivery Tiers"]
    assert isinstance(item.payload["heading_path"], list)


async def test_absent_chunk_heading_path_omits_payload_key():
    class HeadingChunker:
        def chunk(self, text, *, source, content_hash):
            return [
                TextChunk(
                    id=f"{source.source_id}:0",
                    text=text,
                    chunk_index=0,
                    total_chunks=1,
                    char_start=0,
                    char_end=len(text),
                )
            ]

    store = FakeVectorStore()
    result = await IngestionPipeline(
        FakeEmbeddingModel(), store, chunker=HeadingChunker()
    ).ingest(source(ref="hello world"))

    assert result.status is IngestionStatus.READY
    item = next(iter(store._data[("w", "a", "s")].values()))
    assert "heading_path" not in item.payload


async def test_default_fingerprint_identity_reflects_heading_v1():
    from felops.services.ingestion import CHUNKER_VERSION, INGESTION_INDEX_VERSION
    from felops.services.ingestion.fingerprint import (
        DEFAULT_CHUNKER_IDENTITY,
        resolve_chunker_identity,
    )

    assert INGESTION_INDEX_VERSION == "heading-v1"
    assert CHUNKER_VERSION == "heading-v1"
    assert DEFAULT_CHUNKER_IDENTITY == "heading-v1:size=1000:overlap=100:ctx=1"
    assert resolve_chunker_identity(None) == DEFAULT_CHUNKER_IDENTITY


async def test_index_fingerprint_changes_with_heading_chunker_settings():
    model = FakeEmbeddingModel()
    store = FakeVectorStore()

    def fingerprint(chunker):
        return IngestionPipeline(model, store, chunker=chunker).index_fingerprint("hash-1")

    base = fingerprint(HeadingAwareChunker())
    assert base == fingerprint(HeadingAwareChunker())
    assert base != fingerprint(FixedSizeChunker())
    assert base != fingerprint(
        HeadingAwareChunker(ChunkingConfig(chunk_size=500, chunk_overlap=100))
    )
    assert base != fingerprint(
        HeadingAwareChunker(ChunkingConfig(chunk_size=1000, chunk_overlap=50))
    )
    assert base != fingerprint(HeadingAwareChunker(include_heading_context=False))


async def test_chunker_upgrade_invalidates_reuse_fingerprint_and_reindexes():
    embedding = FakeEmbeddingModel()
    store = FakeVectorStore()
    src = source(ref="# Policy\n\nBody text for indexing.")
    fixed_pipe = IngestionPipeline(embedding, store, chunker=FixedSizeChunker())
    first = await fixed_pipe.ingest(src)
    assert first.status is IngestionStatus.READY
    first_fingerprint = fixed_pipe.index_fingerprint(first.content_hash)
    embeds_after_first = embedding.embed_documents_calls
    upserts_after_first = store.upsert_calls

    heading_pipe = IngestionPipeline(embedding, store, chunker=HeadingAwareChunker())
    reindexed = await heading_pipe.ingest(
        src,
        reuse_if_fingerprint=first_fingerprint,
        existing_chunks=first.chunks,
    )
    assert reindexed.status is IngestionStatus.READY
    assert heading_pipe.index_fingerprint(reindexed.content_hash) != first_fingerprint
    assert embedding.embed_documents_calls > embeds_after_first
    assert store.upsert_calls > upserts_after_first
    payloads = [
        item.payload for item in store._data[("w", "a", "s")].values()
    ]
    assert any(
        payload["heading"] == "Policy" and payload["heading_path"] == ["Policy"]
        for payload in payloads
    )

    reuses = embedding.embed_documents_calls
    reused = await heading_pipe.ingest(
        src,
        reuse_if_fingerprint=heading_pipe.index_fingerprint(first.content_hash),
        existing_chunks=reindexed.chunks,
    )
    assert reused.status is IngestionStatus.READY
    assert reused.chunks == reindexed.chunks
    assert embedding.embed_documents_calls == reuses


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
    ("model", "raises"),
    [
        (FakeEmbeddingModel(forced_exception=RuntimeError()), RuntimeError),
        (FakeEmbeddingModel(wrong_count=True), None),
        (FakeEmbeddingModel(wrong_dim=True), None),
        (FakeEmbeddingModel(nan_vector=True), None),
    ],
)
async def test_embedding_failures_do_not_upsert(model, raises):
    store = FakeVectorStore()
    if raises is not None:
        with pytest.raises(raises):
            await pipeline(model=model, store=store).ingest(source())
    else:
        result = await pipeline(model=model, store=store).ingest(source())
        assert result.status is IngestionStatus.FAILED
        assert result.error is IngestionErrorCode.EMBED_FAILED
        assert result.retryable is False
    assert store.upsert_calls == 0


async def test_inf_embedding_rejected():
    class Model(FakeEmbeddingModel):
        async def embed_documents(self, texts):
            return [Vector(dense=[float("inf")] + [0.0] * (self.dim - 1)) for _ in texts]

    store = FakeVectorStore()
    result = await pipeline(model=Model(), store=store).ingest(source())
    assert result.status is IngestionStatus.FAILED
    assert result.error is IngestionErrorCode.EMBED_FAILED
    assert result.retryable is False
    assert store.upsert_calls == 0


@pytest.mark.parametrize("retryable", [True, False])
async def test_embedding_error_retryability_is_preserved(retryable):
    model = FakeEmbeddingModel(
        forced_exception=EmbeddingError("embedding unavailable", retryable=retryable)
    )
    store = FakeVectorStore()
    result = await pipeline(model=model, store=store).ingest(source())
    assert result.status is IngestionStatus.FAILED
    assert result.error is IngestionErrorCode.EMBED_FAILED
    assert result.retryable is retryable
    assert store.upsert_calls == 0


async def test_unexpected_embedding_runtime_error_propagates():
    model = FakeEmbeddingModel(forced_exception=RuntimeError("bug"))
    with pytest.raises(RuntimeError, match="bug"):
        await pipeline(model=model).ingest(source())


@pytest.mark.parametrize("failure_point", ["embedding", "chunker"])
async def test_unexpected_value_error_propagates(failure_point):
    class ValueErrorModel(FakeEmbeddingModel):
        async def embed_documents(self, texts):
            raise ValueError("unexpected value error")

    class ValueErrorChunker:
        def chunk(self, text, *, source, content_hash):
            raise ValueError("unexpected value error")

    model = ValueErrorModel() if failure_point == "embedding" else FakeEmbeddingModel()
    chunker = ValueErrorChunker() if failure_point == "chunker" else FixedSizeChunker(
        ChunkingConfig(chunk_size=5, chunk_overlap=0)
    )
    with pytest.raises(ValueError, match="unexpected value error"):
        await IngestionPipeline(model, FakeVectorStore(), chunker=chunker).ingest(source())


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


@pytest.mark.parametrize("operation", ["delete", "upsert"])
@pytest.mark.parametrize("retryable", [True, False])
async def test_vector_store_error_retryability_is_preserved(operation, retryable):
    class FailingStore(FakeVectorStore):
        async def delete(self, ns, flt):
            if operation == "delete":
                raise VectorStoreError("store unavailable", retryable=retryable)
            return await super().delete(ns, flt)

        async def upsert(self, ns, items):
            if operation == "upsert":
                raise VectorStoreError("store unavailable", retryable=retryable)
            return await super().upsert(ns, items)

    store = FailingStore()
    result = await pipeline(store=store).ingest(source())
    assert result.status is IngestionStatus.FAILED
    assert result.error is IngestionErrorCode.UPSERT_FAILED
    assert result.retryable is retryable


@pytest.mark.parametrize("operation", ["delete", "upsert"])
@pytest.mark.parametrize("exception", [ValueError("bad input"), TypeError("bad type")])
async def test_unexpected_vector_store_errors_propagate(operation, exception):
    class FailingStore(FakeVectorStore):
        async def delete(self, ns, flt):
            if operation == "delete":
                raise exception
            return await super().delete(ns, flt)

        async def upsert(self, ns, items):
            if operation == "upsert":
                raise exception
            return await super().upsert(ns, items)

    with pytest.raises(type(exception), match=str(exception)):
        await pipeline(store=FailingStore()).ingest(source())


async def test_real_network_request_pins_ip_preserves_host_and_sni(monkeypatch):
    import felops.adapters.ingestion.fetcher as fetcher_module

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
    assert request.headers["host"] == "example.com:8443"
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


def _public_resolver(*args, **kwargs):
    return [(None, None, None, None, ("93.184.216.34", 443))]


def _http_fetcher(handler, *, max_bytes=1_048_576, resolver=_public_resolver, **kwargs):
    return HttpTextFetcher(
        transport=httpx.MockTransport(handler),
        resolver=resolver,
        max_bytes=max_bytes,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("response", "expected_status", "expected_error", "retryable"),
    [
        (
            httpx.Response(
                200, headers={"content-type": "text/plain; charset=utf-8"}, content=b"fresh text"
            ),
            IngestionStatus.READY,
            None,
            False,
        ),
        (
            httpx.Response(500, headers={"content-type": "text/plain"}),
            IngestionStatus.FAILED,
            IngestionErrorCode.FETCH_FAILED,
            True,
        ),
        (
            httpx.Response(404, headers={"content-type": "text/plain"}),
            IngestionStatus.FAILED,
            IngestionErrorCode.FETCH_FAILED,
            False,
        ),
    ],
)
async def test_pipeline_with_http_fetcher_status_paths(
    response, expected_status, expected_error, retryable
):
    store = FakeVectorStore()
    fetcher = _http_fetcher(lambda request: response)
    result = await pipeline(store=store, text_fetcher=fetcher).ingest(
        source(SourceType.TXT, "https://example.com/page.txt")
    )
    assert result.status is expected_status
    assert result.error is expected_error
    assert result.retryable is retryable
    assert store.upsert_calls == (1 if expected_status is IngestionStatus.READY else 0)


@pytest.mark.parametrize(
    ("fetcher", "ref", "error"),
    [
        (
            _http_fetcher(
                lambda request: httpx.Response(
                    200, headers={"content-type": "text/plain"}, content=b"x"
                ),
                resolver=lambda *a, **k: [(None, None, None, None, ("127.0.0.1", 443))],
            ),
            "https://example.com/private.txt",
            IngestionErrorCode.FETCH_FAILED,
        ),
        (
            _http_fetcher(
                lambda request: httpx.Response(
                    200, headers={"content-type": "text/plain"}, content=b"four"
                ),
                max_bytes=3,
            ),
            "https://example.com/large.txt",
            IngestionErrorCode.VALIDATION_ERROR,
        ),
        (
            _http_fetcher(
                lambda request: httpx.Response(
                    200, headers={"content-type": "text/plain"}, content=b"\xff"
                ),
            ),
            "https://example.com/bad-utf8.txt",
            IngestionErrorCode.PARSE_FAILED,
        ),
    ],
)
async def test_pipeline_http_fetcher_errors_do_not_upsert(fetcher, ref, error):
    store = FakeVectorStore()
    result = await pipeline(store=store, text_fetcher=fetcher).ingest(source(SourceType.TXT, ref))
    assert result.status is IngestionStatus.FAILED
    assert result.error is error
    assert store.upsert_calls == 0


@pytest.mark.parametrize(
    ("locale", "filename"),
    [("en", "shipping-delivery.txt"), ("ar", "shipping-delivery.ar.txt")],
)
async def test_pipeline_fetches_mock_backend_files(locale, filename):
    from mocks.mock_backend.app import MockBackendConfig, create_app

    app = create_app(MockBackendConfig())
    transport = httpx.ASGITransport(app=app)
    fetcher = HttpTextFetcher(
        transport=transport,
        resolver=lambda *a, **k: [(None, None, None, None, ("127.0.0.1", 80))],
        require_https=False,
        allowed_hosts=frozenset({"mock-backend"}),
        allow_private_hosts=frozenset({"mock-backend"}),
    )
    result = await pipeline(text_fetcher=fetcher).ingest(
        source(SourceType.TXT, f"http://mock-backend/files/{locale}/{filename}")
    )
    assert result.status is IngestionStatus.READY
    assert result.chunks > 0


async def test_reingest_shorter_content_removes_old_chunks_and_updates_hash():
    store = FakeVectorStore()
    p = IngestionPipeline(
        FakeEmbeddingModel(),
        store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=5, chunk_overlap=0)),
    )
    original = await p.ingest(source(ref="abcdefghij"))
    old_hash = original.content_hash
    assert original.status is IngestionStatus.READY
    updated = await p.ingest(source(ref="short"))
    bucket = store._data[("w", "a", "s")]
    assert updated.status is IngestionStatus.READY
    assert updated.chunks == len(bucket) == 1
    assert updated.content_hash != old_hash
    assert {item.payload["content_hash"] for item in bucket.values()} == {updated.content_hash}


async def test_partial_upsert_failure_clears_old_chunks_and_retry_restores_all():
    class FailSecondUpsertStore(FakeVectorStore):
        fail_on_second = True
        failure_call = None

        async def upsert(self, ns, items):
            if self.fail_on_second and self.upsert_calls + 1 == self.failure_call:
                self.upsert_calls += 1
                raise RuntimeError("second batch failed")
            await super().upsert(ns, items)

    store = FailSecondUpsertStore()
    p = IngestionPipeline(
        FakeEmbeddingModel(),
        store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=2, chunk_overlap=0)),
        upsert_batch_size=2,
    )
    old = await p.ingest(source(ref="old"))
    assert old.status is IngestionStatus.READY
    old_ids = set(store._data[("w", "a", "s")])
    store.failure_call = store.upsert_calls + 2
    changed = source(ref="abcdefghij")
    failed = await p.ingest(changed)
    assert failed.status is IngestionStatus.FAILED
    assert failed.error is IngestionErrorCode.UPSERT_FAILED
    assert failed.retryable is True
    partial_bucket = store._data.get(("w", "a", "s"), {})
    assert len(partial_bucket) == 0
    assert not (old_ids & set(partial_bucket))
    store.fail_on_second = False
    retried = await p.ingest(changed)
    assert retried.status is IngestionStatus.READY
    assert retried.chunks == len(store._data[("w", "a", "s")])


@pytest.mark.parametrize(
    "ip",
    [
        "100.64.0.1",
        "100.127.255.254",
        "192.88.99.1",
        "224.0.0.1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "::ffff:100.64.0.1",
    ],
)
async def test_http_fetcher_rejects_special_and_mapped_addresses(ip):
    fetcher = HttpTextFetcher(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"ok")),
        resolver=lambda *a, **k: [(None, None, None, None, (ip, 443))],
    )
    with pytest.raises(Exception) as err:
        await fetcher.fetch("https://example.com/a.txt")
    assert err.value.code is IngestionErrorCode.FETCH_FAILED


async def test_http_fetcher_ignores_proxy_environment_and_sets_trust_env_false(monkeypatch):
    import felops.adapters.ingestion.fetcher as fetcher_module

    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:8888")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:8888")
    captured = {}
    real_client = fetcher_module.httpx.AsyncClient

    def client_factory(**kwargs):
        captured.update(kwargs)
        return real_client(**kwargs)

    monkeypatch.setattr(fetcher_module.httpx, "AsyncClient", client_factory)
    fetcher = _http_fetcher(
        lambda request: httpx.Response(200, headers={"content-type": "text/plain"}, content=b"ok")
    )
    assert await fetcher.fetch("https://example.com/a.txt") == b"ok"
    assert captured["trust_env"] is False


async def test_http_fetcher_allowed_hosts_are_normalized_and_enforced():
    requests = []
    fetcher = HttpTextFetcher(
        transport=httpx.MockTransport(
            lambda request: (
                requests.append(request)
                or httpx.Response(200, headers={"content-type": "text/plain"}, content=b"ok")
            )
        ),
        resolver=_public_resolver,
        allowed_hosts=frozenset({"example.com."}),
    )
    assert await fetcher.fetch("https://EXAMPLE.COM./a.txt") == b"ok"
    assert len(requests) == 1
    with pytest.raises(Exception) as err:
        await fetcher.fetch("https://other.example/a.txt")
    assert err.value.code is IngestionErrorCode.FETCH_FAILED
    assert len(requests) == 1


async def test_allow_private_hosts_must_be_allowed_and_only_bypasses_listed_host():
    with pytest.raises(ValueError, match="subset of allowed_hosts"):
        HttpTextFetcher(
            allowed_hosts=frozenset({"public.example"}),
            allow_private_hosts=frozenset({"private.example"}),
        )
    requests = []
    fetcher = HttpTextFetcher(
        transport=httpx.MockTransport(
            lambda request: (
                requests.append(request)
                or httpx.Response(200, headers={"content-type": "text/plain"}, content=b"ok")
            )
        ),
        resolver=lambda *a, **k: [(None, None, None, None, ("10.0.0.1", 443))],
        allowed_hosts=frozenset({"listed.example", "other.example"}),
        allow_private_hosts=frozenset({"listed.example"}),
    )
    assert await fetcher.fetch("https://listed.example/a.txt") == b"ok"
    with pytest.raises(Exception) as err:
        await fetcher.fetch("https://other.example/a.txt")
    assert err.value.code is IngestionErrorCode.FETCH_FAILED
    assert len(requests) == 1


@pytest.mark.parametrize("status", [301, 302, 307, 308])
async def test_http_fetcher_rejects_redirect_without_following(status):
    requests = []
    fetcher = HttpTextFetcher(
        transport=httpx.MockTransport(
            lambda request: (
                requests.append(request)
                or httpx.Response(status, headers={"location": "https://127.0.0.1/secret"})
            )
        ),
        resolver=_public_resolver,
    )
    with pytest.raises(Exception) as err:
        await fetcher.fetch("https://example.com/a.txt")
    assert err.value.code is IngestionErrorCode.FETCH_FAILED
    assert len(requests) == 1


@pytest.mark.parametrize(
    "ref",
    [
        "https://user:pass@example.com/a.txt",
        "https://example.com/\x00a.txt",
        "https://example.com/\ta.txt",
    ],
)
async def test_http_fetcher_rejects_credentials_and_invalid_urls(ref):
    fetcher = _http_fetcher(
        lambda request: httpx.Response(200, headers={"content-type": "text/plain"}, content=b"ok")
    )
    with pytest.raises(Exception) as err:
        await fetcher.fetch(ref)
    assert err.value.code is IngestionErrorCode.FETCH_FAILED


@pytest.mark.parametrize("charset", ["latin-1", "iso-8859-1"])
async def test_http_fetcher_rejects_non_utf8_charset(charset):
    fetcher = _http_fetcher(
        lambda request: httpx.Response(
            200, headers={"content-type": f"text/plain; charset={charset}"}, content=b"ok"
        )
    )
    with pytest.raises(Exception) as err:
        await fetcher.fetch("https://example.com/a.txt")
    assert err.value.code is IngestionErrorCode.FETCH_FAILED


@pytest.mark.parametrize("content_type", ["application/octet-stream", "binary/octet-stream"])
@pytest.mark.parametrize("path", ["/a.txt", "/a.md"])
async def test_http_fetcher_accepts_octet_stream_for_text_suffixes(content_type, path):
    fetcher = _http_fetcher(
        lambda request: httpx.Response(200, headers={"content-type": content_type}, content=b"text")
    )
    assert await fetcher.fetch(f"https://example.com{path}") == b"text"


@pytest.mark.parametrize("path", ["/a.bin", "/no-suffix"])
@pytest.mark.parametrize("content_type", ["application/octet-stream", "binary/octet-stream"])
async def test_http_fetcher_rejects_octet_stream_without_text_suffix_even_when_allowlisted(
    content_type, path
):
    fetcher = _http_fetcher(
        lambda request: httpx.Response(
            200, headers={"content-type": content_type}, content=b"text"
        ),
        allowed_content_types=frozenset({content_type}),
    )
    with pytest.raises(Exception) as err:
        await fetcher.fetch(f"https://example.com{path}")
    assert err.value.code is IngestionErrorCode.FETCH_FAILED


@pytest.mark.parametrize(
    ("content_type", "path"),
    [
        ("application/pdf", "/policy.pdf"),
        ("application/octet-stream", "/policy.pdf"),
        ("binary/octet-stream", "/policy.PDF"),
    ],
)
async def test_http_source_fetcher_accepts_pdf_and_ignores_charset(content_type, path):
    pdf_bytes = b"%PDF-1.4\n\xff\xfe\xfd"
    fetcher = HttpSourceFetcher(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, headers={"content-type": content_type}, content=pdf_bytes
            )
        ),
        resolver=_public_resolver,
    )
    fetched = await fetcher.fetch(f"https://example.com{path}", source_type=SourceType.PDF)
    assert fetched == pdf_bytes


@pytest.mark.parametrize(
    ("content_type", "path", "payload"),
    [
        ("text/plain", "/policy.pdf", b"%PDF-1.4"),
        ("text/html", "/policy.pdf", b"%PDF-1.4"),
        ("text/markdown", "/policy.pdf", b"%PDF-1.4"),
        ("application/octet-stream", "/policy.bin", b"not-a-pdf"),
    ],
)
async def test_http_source_fetcher_rejects_non_pdf_content_types(content_type, path, payload):
    fetcher = HttpSourceFetcher(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, headers={"content-type": content_type}, content=payload
            )
        ),
        resolver=_public_resolver,
        allowed_content_types=frozenset({"application/octet-stream", "text/markdown"}),
    )
    with pytest.raises(IngestionError) as err:
        await fetcher.fetch(f"https://example.com{path}", source_type=SourceType.PDF)
    assert err.value.code is IngestionErrorCode.FETCH_FAILED


async def test_http_source_fetcher_enforces_max_pdf_bytes_and_ssrf():
    big_pdf = HttpSourceFetcher(
        max_bytes=2,
        max_pdf_bytes=5,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, headers={"content-type": "application/pdf"}, content=b"%PDF-1.4"
            )
        ),
        resolver=_public_resolver,
    )
    with pytest.raises(IngestionError) as size_err:
        await big_pdf.fetch("https://example.com/big.pdf", source_type=SourceType.PDF)
    assert size_err.value.code is IngestionErrorCode.VALIDATION_ERROR

    ssrf_pdf = HttpSourceFetcher(
        resolver=lambda *a, **k: [(None, None, None, None, ("127.0.0.1", 443))],
    )
    with pytest.raises(IngestionError) as ssrf_err:
        await ssrf_pdf.fetch("https://example.com/secret.pdf", source_type=SourceType.PDF)
    assert ssrf_err.value.code is IngestionErrorCode.FETCH_FAILED


async def test_pipeline_dispatches_to_registered_parser_and_indexes_markdown():
    class FakePdfParser:
        async def parse(self, raw: bytes, *, source: IngestionSource) -> ParsedDocument:
            assert raw == b"%PDF-1.4"
            assert source.type is SourceType.PDF
            return ParsedDocument(
                text="# Heading\n\nParsed body text",
                page_count=1,
                page_routes=(PageRoute.DIGITAL,),
            )

    store = FakeVectorStore()
    fetcher = HttpSourceFetcher(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, headers={"content-type": "application/pdf"}, content=b"%PDF-1.4"
            )
        ),
        resolver=_public_resolver,
    )
    p = IngestionPipeline(
        FakeEmbeddingModel(),
        store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=100, chunk_overlap=0)),
        source_fetcher=fetcher,
        parsers={SourceType.PDF: FakePdfParser()},
        max_bytes=5,
        max_extracted_chars=500,
    )
    result = await p.ingest(source(SourceType.PDF, "https://example.com/doc.pdf"))
    assert result.status is IngestionStatus.READY
    assert result.chunks == 1
    assert store.upsert_calls == 1


async def test_pipeline_parser_error_and_missing_fetcher_paths():
    class FailingParser:
        async def parse(self, raw: bytes, *, source: IngestionSource) -> ParsedDocument:
            raise IngestionError(IngestionErrorCode.PARSE_FAILED, "transient ocr", retryable=True)

    missing_fetcher = await pipeline(parsers={SourceType.PDF: FailingParser()}).ingest(
        source(SourceType.PDF, "https://example.com/doc.pdf")
    )
    assert missing_fetcher.status is IngestionStatus.FAILED
    assert missing_fetcher.error is IngestionErrorCode.FETCH_FAILED

    class TextOnlyFetcher:
        async def fetch(self, ref: str) -> bytes:
            return ref.encode()

    text_only_result = await pipeline(
        text_fetcher=TextOnlyFetcher(),
        parsers={SourceType.PDF: FailingParser()},
    ).ingest(source(SourceType.PDF, "https://example.com/doc.pdf"))
    assert text_only_result.status is IngestionStatus.FAILED
    assert text_only_result.error is IngestionErrorCode.FETCH_FAILED

    fetcher = HttpSourceFetcher(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, headers={"content-type": "application/pdf"}, content=b"%PDF-1.4"
            )
        ),
        resolver=_public_resolver,
    )
    parse_err = await pipeline(
        source_fetcher=fetcher,
        parsers={SourceType.PDF: FailingParser()},
    ).ingest(source(SourceType.PDF, "https://example.com/doc.pdf"))
    assert parse_err.status is IngestionStatus.FAILED
    assert parse_err.error is IngestionErrorCode.PARSE_FAILED
    assert parse_err.retryable is True


async def test_http_source_fetcher_sends_identity_and_rejects_compressed_responses():
    import gzip

    seen_headers: list[httpx.Headers] = []
    bomb_reads = 0

    class BombStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal bomb_reads
            bomb_reads += 1
            yield gzip.compress(b"A" * 4096)

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers)
        encoding = request.url.params.get("enc", "identity")
        if encoding == "gzip":
            return httpx.Response(
                200,
                headers={"content-type": "text/plain", "content-encoding": "gzip"},
                stream=BombStream(),
            )
        if encoding == "deflate":
            return httpx.Response(
                200,
                headers={"content-type": "text/plain", "content-encoding": "deflate"},
                content=b"compressed",
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/plain", "content-encoding": "identity"},
            content=b"plain-ok",
        )

    fetcher = HttpSourceFetcher(
        max_bytes=64,
        transport=httpx.MockTransport(handler),
        resolver=_public_resolver,
    )
    assert await fetcher.fetch("https://example.com/a.txt?enc=identity") == b"plain-ok"
    assert seen_headers[0]["accept-encoding"] == "identity"

    for enc in ("gzip", "deflate"):
        with pytest.raises(IngestionError) as err:
            await fetcher.fetch(f"https://example.com/a.txt?enc={enc}")
        assert err.value.code is IngestionErrorCode.FETCH_FAILED
        assert err.value.retryable is False
    assert bomb_reads == 0


@pytest.mark.parametrize(
    ("exc_factory", "expected_retryable"),
    [
        (lambda req: httpx.DecodingError("decode failed", request=req), False),
        (lambda _req: httpx.StreamClosed(), True),
        (lambda req: httpx.RequestError("generic request error", request=req), True),
    ],
)
async def test_http_source_fetcher_maps_stream_and_decoding_errors_without_leaking_ref(
    exc_factory, expected_retryable
):
    secret_url = "https://s3.example.com/bucket/doc.pdf?X-Amz-Signature=SUPERSECRET123"

    def handler(request: httpx.Request) -> httpx.Response:
        raise exc_factory(request)

    fetcher = HttpSourceFetcher(
        transport=httpx.MockTransport(handler),
        resolver=_public_resolver,
    )
    with pytest.raises(IngestionError) as err:
        await fetcher.fetch(secret_url, source_type=SourceType.PDF)
    assert err.value.code is IngestionErrorCode.FETCH_FAILED
    assert err.value.retryable is expected_retryable
    assert "SUPERSECRET123" not in str(err.value)
    assert err.value.__cause__ is None
    assert err.value.__context__ is None


@pytest.mark.parametrize(
    "ip",
    [
        "::127.0.0.1",
        "::ffff:0:127.0.0.1",
        "100::1",
        "2001::1",
        "2002:7f00:1::1",
        "64:ff9b::127.0.0.1",
    ],
)
async def test_http_source_fetcher_blocks_ipv6_ssrf_special_ranges(ip):
    fetcher = HttpSourceFetcher(resolver=lambda *a, **k: [(None, None, None, None, (ip, 443))])
    with pytest.raises(IngestionError) as err:
        await fetcher.fetch("https://example.com/file.txt")
    assert err.value.code is IngestionErrorCode.FETCH_FAILED


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout_seconds": 0},
        {"timeout_seconds": -1.0},
        {"timeout_seconds": float("nan")},
        {"total_timeout_seconds": 0},
        {"total_timeout_seconds": float("inf")},
    ],
)
async def test_http_source_fetcher_validates_timeout_arguments(kwargs):
    with pytest.raises(ValueError):
        HttpSourceFetcher(**kwargs)


async def test_http_source_fetcher_enforces_total_timeout_on_slowloris_stream():
    import asyncio

    class SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(10):
                await asyncio.sleep(0.05)
                yield b"chunk"

    fetcher = HttpSourceFetcher(
        timeout_seconds=1.0,
        total_timeout_seconds=0.08,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "text/plain"},
                stream=SlowStream(),
            )
        ),
        resolver=_public_resolver,
    )
    with pytest.raises(IngestionError) as err:
        await fetcher.fetch("https://example.com/slow.txt")
    assert err.value.code is IngestionErrorCode.FETCH_FAILED
    assert err.value.retryable is True


@pytest.mark.parametrize("kind", [SourceType.TEXT])
async def test_http_source_fetcher_rejects_unsupported_source_type_before_network(kind):
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        return _public_resolver()

    fetcher = HttpSourceFetcher(
        transport=httpx.MockTransport(fail_if_called),
        resolver=fail_if_called,
    )
    with pytest.raises(IngestionError) as err:
        await fetcher.fetch("https://example.com/doc", source_type=kind)
    assert err.value.code is IngestionErrorCode.UNSUPPORTED_TYPE
    assert called is False


async def test_http_source_fetcher_supports_opaque_s3_octet_stream_pdfs_and_magic_fast_fail():
    pdf_payload = b"%PDF-1.4\nbody"

    # 1. Opaque S3 presigned URL without .pdf suffix succeeds when body starts with %PDF-
    opaque_fetcher = HttpSourceFetcher(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "application/octet-stream"},
                content=pdf_payload,
            )
        ),
        resolver=_public_resolver,
    )
    assert (
        await opaque_fetcher.fetch(
            "https://s3.example.com/objects/abc123?X-Amz-Signature=sig",
            source_type=SourceType.PDF,
        )
        == pdf_payload
    )

    # 2. Content-Disposition filename / filename* .pdf hints with %PDF- succeed;
    #    invalid body bytes fail with PARSE_FAILED.
    for disp in (
        'attachment; filename="guide.pdf"',
        "attachment; filename*=UTF-8''my%20guide.pdf",
    ):
        disp_ok = HttpSourceFetcher(
            transport=httpx.MockTransport(
                lambda request, d=disp: httpx.Response(
                    200,
                    headers={"content-type": "binary/octet-stream", "content-disposition": d},
                    content=pdf_payload,
                )
            ),
            resolver=_public_resolver,
        )
        assert (
            await disp_ok.fetch("https://s3.example.com/objects/abc123", source_type=SourceType.PDF)
            == pdf_payload
        )

    disp_bad = HttpSourceFetcher(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={
                    "content-type": "application/octet-stream",
                    "content-disposition": 'attachment; filename="guide.pdf"',
                },
                content=b"not-pdf",
            )
        ),
        resolver=_public_resolver,
    )
    with pytest.raises(IngestionError) as parse_err:
        await disp_bad.fetch("https://s3.example.com/objects/abc123", source_type=SourceType.PDF)
    assert parse_err.value.code is IngestionErrorCode.PARSE_FAILED
    assert parse_err.value.retryable is False

    # 3. Non-PDF streams fast-fail after <= 1024 bytes without buffering 20 MB
    chunks_read = 0

    class HugeNonPdfStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal chunks_read
            for _ in range(100):
                chunks_read += 1
                yield b"X" * 1024

    for content_type, expected_code in (
        ("application/octet-stream", IngestionErrorCode.FETCH_FAILED),
        ("application/pdf", IngestionErrorCode.PARSE_FAILED),
    ):
        chunks_read = 0
        fast_fail_fetcher = HttpSourceFetcher(
            transport=httpx.MockTransport(
                lambda request, ct=content_type: httpx.Response(
                    200,
                    headers={"content-type": ct},
                    stream=HugeNonPdfStream(),
                )
            ),
            resolver=_public_resolver,
        )
        with pytest.raises(IngestionError) as err:
            await fast_fail_fetcher.fetch(
                "https://s3.example.com/objects/abc123",
                source_type=SourceType.PDF,
            )
        assert err.value.code is expected_code
        assert chunks_read == 1


@pytest.mark.asyncio
async def test_http_source_fetcher_supports_docx_and_enforces_limits():
    docx_ct = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    docx_payload = b"PK\x03\x04fake-docx-payload"

    for content_type, path in (
        (docx_ct, "/objects/abc"),
        ("application/octet-stream", "/policy.docx"),
        ("application/zip", "/policy.docx"),
    ):
        fetcher = HttpSourceFetcher(
            transport=httpx.MockTransport(
                lambda request, ct=content_type: httpx.Response(
                    200, headers={"content-type": ct}, content=docx_payload
                )
            ),
            resolver=_public_resolver,
        )
        fetched = await fetcher.fetch(
            f"https://s3.example.com{path}", source_type=SourceType.DOCX
        )
        assert fetched == docx_payload

    # Opaque application/zip URLs are accepted when their body has DOCX ZIP magic.
    for content_type in ("application/octet-stream", "application/zip"):
        opaque_fetcher = HttpSourceFetcher(
            transport=httpx.MockTransport(
                lambda request, ct=content_type: httpx.Response(
                    200,
                    headers={"content-type": ct},
                    content=docx_payload,
                )
            ),
            resolver=_public_resolver,
        )
        assert (
            await opaque_fetcher.fetch(
                "https://s3.example.com/objects/abc?X-Amz-Signature=sig",
                source_type=SourceType.DOCX,
            )
            == docx_payload
        )

    # PDF payload cross-rejected when fetching DOCX
    pdf_for_docx = HttpSourceFetcher(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, headers={"content-type": "application/pdf"}, content=b"%PDF-1.4"
            )
        ),
        resolver=_public_resolver,
    )
    with pytest.raises(IngestionError) as err2:
        await pdf_for_docx.fetch("https://s3.example.com/doc.pdf", source_type=SourceType.DOCX)
    assert err2.value.code is IngestionErrorCode.FETCH_FAILED

    # max_docx_bytes enforced
    capped = HttpSourceFetcher(
        max_docx_bytes=10,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, headers={"content-type": docx_ct}, content=docx_payload
            )
        ),
        resolver=_public_resolver,
    )
    with pytest.raises(IngestionError) as cap_err:
        await capped.fetch("https://s3.example.com/doc.docx", source_type=SourceType.DOCX)
    assert cap_err.value.code is IngestionErrorCode.VALIDATION_ERROR


@pytest.mark.parametrize("content_type", ["application/octet-stream", "application/zip"])
async def test_opaque_docx_non_zip_body_fast_fails_without_buffering(content_type):
    chunks_read = 0

    class HugeNonZipStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal chunks_read
            for _ in range(20_000):
                chunks_read += 1
                yield b"X" * 1024

    fetcher = HttpSourceFetcher(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": content_type},
                stream=HugeNonZipStream(),
            )
        ),
        resolver=_public_resolver,
    )

    with pytest.raises(IngestionError) as err:
        await fetcher.fetch(
            "https://s3.example.com/objects/abc?X-Amz-Signature=sig",
            source_type=SourceType.DOCX,
        )
    assert err.value.code is IngestionErrorCode.FETCH_FAILED
    assert chunks_read == 1


async def test_docx_disposition_hint_makes_non_zip_body_parse_failure():
    fetcher = HttpSourceFetcher(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={
                    "content-type": "application/octet-stream",
                    "content-disposition": 'attachment; filename="policy.docx"',
                },
                content=b"not a zip archive",
            )
        ),
        resolver=_public_resolver,
    )

    with pytest.raises(IngestionError) as err:
        await fetcher.fetch(
            "https://s3.example.com/objects/abc?X-Amz-Signature=sig",
            source_type=SourceType.DOCX,
        )
    assert err.value.code is IngestionErrorCode.PARSE_FAILED


async def test_http_source_fetcher_rejects_honest_oversized_content_length_before_streaming():
    stream_started = False

    class NeverReadStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal stream_started
            stream_started = True
            yield b"a" * 100

    fetcher = HttpSourceFetcher(
        max_bytes=10,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "text/plain", "content-length": "500"},
                stream=NeverReadStream(),
            )
        ),
        resolver=_public_resolver,
    )
    with pytest.raises(IngestionError) as err:
        await fetcher.fetch("https://example.com/big.txt")
    assert err.value.code is IngestionErrorCode.VALIDATION_ERROR
    assert stream_started is False


@pytest.mark.parametrize(
    "bad_ref",
    [
        " https://example.com/a.txt",
        "https://example.com/a.txt ",
        "https://example.com:0/a.txt",
    ],
)
async def test_http_source_fetcher_rejects_whitespace_and_port_zero(bad_ref):
    fetcher = HttpSourceFetcher(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, headers={"content-type": "text/plain"}, content=b"ok"
            )
        ),
        resolver=_public_resolver,
    )
    with pytest.raises(IngestionError) as err:
        await fetcher.fetch(bad_ref)
    assert err.value.code is IngestionErrorCode.FETCH_FAILED


async def test_http_source_fetcher_punycode_sni_and_multi_ip_fallback(monkeypatch):
    import felops.adapters.ingestion.fetcher as fetcher_module

    attempts: list[tuple[str, str]] = []

    class MultiIpClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def build_request(self, method, url, *, headers, extensions):
            return httpx.Request(method, url, headers=headers, extensions=extensions)

        async def send(self, request, *, stream):
            attempts.append((request.url.host, request.extensions["sni_hostname"]))
            if len(attempts) == 1:
                raise httpx.ConnectError("first ip down", request=request)
            return httpx.Response(
                200,
                headers={"content-type": "text/plain"},
                content=b"ok",
                request=request,
            )

    monkeypatch.setattr(fetcher_module.httpx, "AsyncClient", MultiIpClient)
    fetcher = HttpSourceFetcher(
        resolver=lambda *a, **k: [
            (None, None, None, None, ("93.184.216.34", 443)),
            (None, None, None, None, ("93.184.216.35", 443)),
        ]
    )
    assert await fetcher.fetch("https://bücher.example/a.txt") == b"ok"
    assert attempts == [
        ("93.184.216.34", "xn--bcher-kva.example"),
        ("93.184.216.35", "xn--bcher-kva.example"),
    ]


async def test_http_source_fetcher_primary_class_and_legacy_alias():
    assert HttpSourceFetcher.__name__ == "HttpSourceFetcher"
    assert HttpTextFetcher is HttpSourceFetcher


@pytest.mark.parametrize("bad_size", [0, -1])
async def test_pipeline_validates_positive_byte_limits(bad_size):
    with pytest.raises(ValueError, match="max_bytes"):
        pipeline(max_bytes=bad_size)
    with pytest.raises(ValueError, match="max_binary_bytes"):
        pipeline(max_binary_bytes=bad_size)


async def test_pipeline_rejects_positional_only_source_type_and_passes_txt_source_type():
    from felops.services.ingestion.pipeline import _supports_source_type

    class PositionalOnlyFetcher:
        async def fetch(self, ref: str, source_type: SourceType = SourceType.TXT, /) -> bytes:
            return ref.encode()

    pos_only = PositionalOnlyFetcher()
    assert _supports_source_type(pos_only) is False

    class FailingParser:
        async def parse(self, raw: bytes, *, source: IngestionSource) -> ParsedDocument:
            raise AssertionError("should not parse")

    pos_result = await pipeline(
        text_fetcher=pos_only,
        parsers={SourceType.PDF: FailingParser()},
    ).ingest(source(SourceType.PDF, "https://example.com/doc.pdf"))
    assert pos_result.status is IngestionStatus.FAILED
    assert pos_result.error is IngestionErrorCode.FETCH_FAILED

    seen_calls: list[tuple[str, SourceType]] = []

    class RecordingSourceFetcher:
        async def fetch(self, ref: str, *, source_type: SourceType = SourceType.TXT) -> bytes:
            seen_calls.append((ref, source_type))
            return b"hello from source fetcher"

    txt_result = await pipeline(source_fetcher=RecordingSourceFetcher()).ingest(
        source(SourceType.TXT, "https://example.com/notes.txt")
    )
    assert txt_result.status is IngestionStatus.READY
    assert seen_calls == [("https://example.com/notes.txt", SourceType.TXT)]


async def test_pipeline_cleans_up_parsed_images_on_post_parse_failures():
    from felops.domain.ingestion import ExtractedImageRef

    image_ref = ExtractedImageRef(
        image_id="p1_img1",
        page_number=1,
        storage_key="local:///w/s/p1_img1.png",
        sha256="deadbeef",
    )

    class StubSourceFetcher:
        async def fetch(self, ref: str, *, source_type: SourceType = SourceType.TXT) -> bytes:
            return b"%PDF-1.4"

    class ImageProducingParser:
        def __init__(self, text: str = "parsed body") -> None:
            self._text = text

        async def parse(self, raw: bytes, *, source: IngestionSource) -> ParsedDocument:
            return ParsedDocument(
                text=self._text,
                page_count=1,
                page_routes=(PageRoute.DIGITAL,),
                images=(image_ref,),
            )

    class RecordingImageStore:
        def __init__(self, *, fail_delete: bool = False) -> None:
            self.deleted: list[tuple[str, str]] = []
            self._fail_delete = fail_delete

        async def save(
            self,
            *,
            workspace_id: str,
            source_id: str,
            image_id: str,
            data: bytes,
            mime_type: str = "image/png",
        ) -> str:
            return f"local:///{workspace_id}/{source_id}/{image_id}.png"

        async def delete_source(self, *, workspace_id: str, source_id: str) -> int:
            self.deleted.append((workspace_id, source_id))
            if self._fail_delete:
                raise RuntimeError("cleanup disk failure")
            return 1

    # 1. max_extracted_chars failure cleans up images.
    img_store_chars = RecordingImageStore()
    chars_result = await pipeline(
        source_fetcher=StubSourceFetcher(),
        parsers={SourceType.PDF: ImageProducingParser(text="x" * 20)},
        image_store=img_store_chars,
        max_extracted_chars=10,
    ).ingest(source(SourceType.PDF, "https://example.com/doc.pdf"))
    assert chars_result.status is IngestionStatus.FAILED
    assert chars_result.error is IngestionErrorCode.VALIDATION_ERROR
    assert img_store_chars.deleted == [("w", "s")]

    # 2. EMBED_FAILED cleans up images and suppresses cleanup errors.
    img_store_embed = RecordingImageStore(fail_delete=True)
    embed_result = await pipeline(
        model=FakeEmbeddingModel(forced_exception=EmbeddingError("embed down", retryable=True)),
        source_fetcher=StubSourceFetcher(),
        parsers={SourceType.PDF: ImageProducingParser()},
        image_store=img_store_embed,
    ).ingest(source(SourceType.PDF, "https://example.com/doc.pdf"))
    assert embed_result.status is IngestionStatus.FAILED
    assert embed_result.error is IngestionErrorCode.EMBED_FAILED
    assert embed_result.retryable is True
    assert img_store_embed.deleted == [("w", "s")]

    # 3. UPSERT_FAILED cleans up images.
    img_store_upsert = RecordingImageStore()
    upsert_result = await pipeline(
        store=FakeVectorStore(forced_exception=VectorStoreError("qdrant down", retryable=True)),
        source_fetcher=StubSourceFetcher(),
        parsers={SourceType.PDF: ImageProducingParser()},
        image_store=img_store_upsert,
    ).ingest(source(SourceType.PDF, "https://example.com/doc.pdf"))
    assert upsert_result.status is IngestionStatus.FAILED
    assert upsert_result.error is IngestionErrorCode.UPSERT_FAILED
    assert img_store_upsert.deleted == [("w", "s")]

    # 4. Unexpected non-IngestionError cleans up images and re-raises original exception.
    img_store_unexpected = RecordingImageStore(fail_delete=True)
    with pytest.raises(RuntimeError, match="boom"):
        await pipeline(
            model=FakeEmbeddingModel(forced_exception=RuntimeError("boom")),
            source_fetcher=StubSourceFetcher(),
            parsers={SourceType.PDF: ImageProducingParser()},
            image_store=img_store_unexpected,
        ).ingest(source(SourceType.PDF, "https://example.com/doc.pdf"))
    assert img_store_unexpected.deleted == [("w", "s")]


async def test_pipeline_docx_unsupported_type_and_large_text_offload_and_control_chars():
    from felops.services.ingestion.text import normalize_and_validate_text

    docx_result = await pipeline(
        source_fetcher=HttpSourceFetcher(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=b"")),
            resolver=_public_resolver,
        )
    ).ingest(source(SourceType.DOCX, "https://example.com/file.docx"))
    assert docx_result.status is IngestionStatus.FAILED
    assert docx_result.error is IngestionErrorCode.UNSUPPORTED_TYPE

    for bad_char, expected_hex in [("\x00", "U+0000"), ("\x7f", "U+007F"), ("\x85", "U+0085")]:
        with pytest.raises(IngestionError) as err:
            normalize_and_validate_text(f"ok{bad_char}bad")
        assert err.value.code is IngestionErrorCode.PARSE_FAILED
        assert expected_hex in str(err.value)

    large_text = "word " * 25_000  # 125,000 chars > 100,000 offload threshold
    store = FakeVectorStore()
    p = IngestionPipeline(
        FakeEmbeddingModel(),
        store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=10_000, chunk_overlap=0)),
        max_bytes=200_000,
    )
    result = await p.ingest(source(SourceType.TEXT, large_text))
    assert result.status is IngestionStatus.READY
    assert result.chunks == 13
    assert store.upsert_calls == 1


def _chunked_stream(payload: bytes, chunk_size: int = 16) -> httpx.AsyncByteStream:
    class _Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for offset in range(0, len(payload), chunk_size):
                yield payload[offset : offset + chunk_size]

    return _Stream()


@pytest.mark.parametrize("content_type", ["text/html; charset=utf-8", "application/xhtml+xml"])
async def test_http_source_fetcher_url_happy_path_strips_fragment_and_sends_headers(
    content_type,
):
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": content_type},
            content=b"<html><body><h1>Policy</h1></body></html>",
        )

    fetcher = HttpSourceFetcher(
        transport=httpx.MockTransport(handler),
        resolver=_public_resolver,
        url_user_agent="CustomAgent/2.0",
    )
    fetched = await fetcher.fetch(
        "https://docs.example.com/policy#refunds", source_type=SourceType.URL
    )
    assert b"<h1>Policy</h1>" in fetched
    assert len(seen_requests) == 1
    req = seen_requests[0]
    assert "#" not in str(req.url)
    assert req.headers["user-agent"] == "CustomAgent/2.0"
    assert req.headers["accept-encoding"] == "gzip, deflate"
    assert "text/html" in req.headers["accept"]


async def test_http_source_fetcher_url_allows_non_utf8_and_rejects_non_html():
    ar_cp1256 = "<html><body><h1>سياسة</h1></body></html>".encode("windows-1256")
    fetcher = HttpSourceFetcher(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200,
                headers={"content-type": "text/html; charset=windows-1256"},
                content=ar_cp1256,
            )
        ),
        resolver=_public_resolver,
    )
    assert await fetcher.fetch("https://example.com/ar", source_type=SourceType.URL) == ar_cp1256

    for bad_ct in ("application/pdf", "application/json", "text/plain", "application/octet-stream"):
        bad_fetcher = HttpSourceFetcher(
            allowed_content_types=frozenset({bad_ct}),
            transport=httpx.MockTransport(
                lambda r, ct=bad_ct: httpx.Response(
                    200, headers={"content-type": ct}, content=b"<html></html>"
                )
            ),
            resolver=_public_resolver,
        )
        with pytest.raises(IngestionError) as err:
            await bad_fetcher.fetch("https://example.com/page", source_type=SourceType.URL)
        assert err.value.code is IngestionErrorCode.FETCH_FAILED


async def test_http_source_fetcher_separates_url_and_file_host_policies():
    # File allowlist + file private override do not block public URLs or unlock private IPs for URL.
    def resolver(host, port, **kwargs):
        if host == "s3.internal":
            return [(None, None, None, None, ("10.0.0.5", port))]
        return [(None, None, None, None, ("93.184.216.34", port))]

    fetcher = HttpSourceFetcher(
        allowed_hosts=frozenset({"s3.internal"}),
        allow_private_hosts=frozenset({"s3.internal"}),
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200, headers={"content-type": "text/html"}, content=b"<p>ok</p>"
            )
        ),
        resolver=resolver,
    )
    assert await fetcher.fetch("https://public.example.org/docs", source_type=SourceType.URL)
    with pytest.raises(IngestionError) as err:
        await fetcher.fetch("https://s3.internal/docs", source_type=SourceType.URL)
    assert err.value.code is IngestionErrorCode.FETCH_FAILED
    with pytest.raises(IngestionError) as file_err:
        await fetcher.fetch("https://public.example.org/a.txt", source_type=SourceType.TXT)
    assert file_err.value.code is IngestionErrorCode.FETCH_FAILED

    # url_allowed_hosts and url_allow_private_hosts govern URL only.
    url_locked = HttpSourceFetcher(
        url_allowed_hosts=frozenset({"allowed.example."}),
        url_allow_private_hosts=frozenset({"allowed.example"}),
        url_require_https=False,
        require_https=True,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200, headers={"content-type": "text/html"}, content=b"<p>ok</p>"
            )
        ),
        resolver=lambda *a, **k: [(None, None, None, None, ("10.0.0.9", 80))],
    )
    assert await url_locked.fetch("http://ALLOWED.EXAMPLE./help", source_type=SourceType.URL)
    with pytest.raises(IngestionError) as blocked_url:
        await url_locked.fetch("http://other.example/help", source_type=SourceType.URL)
    assert blocked_url.value.code is IngestionErrorCode.FETCH_FAILED
    with pytest.raises(IngestionError) as blocked_txt:
        await url_locked.fetch("http://allowed.example/a.txt", source_type=SourceType.TXT)
    assert blocked_txt.value.code is IngestionErrorCode.FETCH_FAILED

    with pytest.raises(ValueError, match="url_allow_private_hosts"):
        HttpSourceFetcher(
            url_allowed_hosts=frozenset({"only.example"}),
            url_allow_private_hosts=frozenset({"other.example"}),
        )
    with pytest.raises(ValueError, match="max_url_bytes"):
        HttpSourceFetcher(max_url_bytes=True)
    with pytest.raises(ValueError, match="url_max_redirects"):
        HttpSourceFetcher(url_max_redirects=-1)
    with pytest.raises(ValueError, match="url_user_agent"):
        HttpSourceFetcher(url_user_agent="   ")


async def test_http_source_fetcher_url_follows_relative_and_multi_hop_redirects():
    hops: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hops.append(str(request.url))
        if request.url.path == "/start":
            return httpx.Response(301, headers={"location": "/middle?a=1#frag"})
        if request.url.path == "/middle":
            return httpx.Response(308, headers={"location": "https://www.example.com/final"})
        return httpx.Response(
            200,
            headers={"content-type": "text/html"},
            content=b"<html><body><h1>Done</h1></body></html>",
        )

    fetcher = HttpSourceFetcher(
        transport=httpx.MockTransport(handler),
        resolver=_public_resolver,
    )
    body = await fetcher.fetch("https://example.com/start", source_type=SourceType.URL)
    assert b"<h1>Done</h1>" in body
    assert hops == [
        "https://example.com/start",
        "https://example.com/middle?a=1",
        "https://www.example.com/final",
    ]


@pytest.mark.parametrize(
    ("setup_mode", "url_require_https"),
    [
        ("private_ip", True),
        ("dns_private", True),
        ("loop", True),
        ("too_many", True),
        ("missing_location", True),
        ("unsupported_304", True),
        ("downgrade_http", False),
    ],
)
async def test_http_source_fetcher_url_rejects_unsafe_and_invalid_redirects(
    setup_mode, url_require_https
):
    called_hosts: list[str] = []

    def resolver(host, port, **kwargs):
        if host == "rebind.example":
            return [(None, None, None, None, ("10.0.0.4", port))]
        return [(None, None, None, None, ("93.184.216.34", port))]

    def handler(request: httpx.Request) -> httpx.Response:
        called_hosts.append(request.url.host)
        path = request.url.path
        if setup_mode == "private_ip":
            return httpx.Response(
                302, headers={"location": "https://127.0.0.1/admin?token=SECRET_LOC"}
            )
        if setup_mode == "dns_private":
            return httpx.Response(302, headers={"location": "https://rebind.example/secret"})
        if setup_mode == "loop":
            target = "/b" if path == "/a" else "/a"
            return httpx.Response(302, headers={"location": target})
        if setup_mode == "too_many":
            step = int(path.strip("/") or "0") + 1
            return httpx.Response(302, headers={"location": f"/{step}"})
        if setup_mode == "missing_location":
            return httpx.Response(302, headers={"location": "   "})
        if setup_mode == "unsupported_304":
            return httpx.Response(304)
        if setup_mode == "downgrade_http":
            return httpx.Response(301, headers={"location": "http://example.com/insecure"})
        raise AssertionError("unexpected mode")

    fetcher = HttpSourceFetcher(
        url_require_https=url_require_https,
        url_max_redirects=2,
        transport=httpx.MockTransport(handler),
        resolver=resolver,
    )
    start = "https://example.com/a" if setup_mode == "loop" else "https://example.com/0"
    with pytest.raises(IngestionError) as err:
        await fetcher.fetch(start, source_type=SourceType.URL)
    assert err.value.code is IngestionErrorCode.FETCH_FAILED
    assert err.value.retryable is False
    assert "SECRET_LOC" not in str(err.value)
    assert "127.0.0.1" not in called_hosts
    assert "rebind.example" not in called_hosts


async def test_http_source_fetcher_url_allows_http_to_https_upgrade_when_http_enabled():
    hops: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hops.append(str(request.url))
        if request.url.scheme == "http":
            return httpx.Response(301, headers={"location": "https://example.com/secure"})
        return httpx.Response(200, headers={"content-type": "text/html"}, content=b"<p>ok</p>")

    fetcher = HttpSourceFetcher(
        url_require_https=False,
        transport=httpx.MockTransport(handler),
        resolver=_public_resolver,
    )
    fetched = await fetcher.fetch("http://example.com/start", source_type=SourceType.URL)
    assert fetched == b"<p>ok</p>"
    assert hops == ["http://example.com/start", "https://example.com/secure"]


async def test_http_source_fetcher_url_streaming_gzip_and_deflate_and_bomb_protection():
    import gzip
    import zlib

    plain = b"<html><body><h1>Help</h1><p>" + (b"policy " * 20) + b"</p></body></html>"
    gz = gzip.compress(plain)
    zl = zlib.compress(plain)
    raw_comp = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    raw_df = raw_comp.compress(plain) + raw_comp.flush()

    for encoding, wire in [("gzip", gz), ("x-gzip", gz), ("deflate", zl), ("deflate", raw_df)]:
        fetcher = HttpSourceFetcher(
            max_url_bytes=1024,
            transport=httpx.MockTransport(
                lambda r, enc=encoding, data=wire: httpx.Response(
                    200,
                    headers={"content-type": "text/html", "content-encoding": enc},
                    stream=_chunked_stream(data, chunk_size=11),
                )
            ),
            resolver=_public_resolver,
        )
        assert await fetcher.fetch("https://example.com/doc", source_type=SourceType.URL) == plain

    # Gzip decompression bomb: small compressed wire bytes expanding beyond max_url_bytes.
    bomb_wire = gzip.compress(b"A" * 5000)
    assert len(bomb_wire) < 200
    bomb_fetcher = HttpSourceFetcher(
        max_url_bytes=200,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200,
                headers={"content-type": "text/html", "content-encoding": "gzip"},
                stream=_chunked_stream(bomb_wire, chunk_size=16),
            )
        ),
        resolver=_public_resolver,
    )
    with pytest.raises(IngestionError) as bomb_err:
        await bomb_fetcher.fetch("https://example.com/bomb", source_type=SourceType.URL)
    assert bomb_err.value.code is IngestionErrorCode.VALIDATION_ERROR

    # Truncated/corrupt gzip stream -> FETCH_FAILED (retryable=False).
    for bad_wire in (b"not-gzip", gz[:-4]):
        corrupt_fetcher = HttpSourceFetcher(
            max_url_bytes=1024,
            transport=httpx.MockTransport(
                lambda r, data=bad_wire: httpx.Response(
                    200,
                    headers={"content-type": "text/html", "content-encoding": "gzip"},
                    stream=_chunked_stream(data, chunk_size=8),
                )
            ),
            resolver=_public_resolver,
        )
        with pytest.raises(IngestionError) as bad_err:
            await corrupt_fetcher.fetch("https://example.com/corrupt", source_type=SourceType.URL)
        assert bad_err.value.code is IngestionErrorCode.FETCH_FAILED
        assert bad_err.value.retryable is False

    # Chained or unsupported encodings are rejected before streaming.
    for bad_enc in ("gzip, gzip", "br", "zstd"):
        enc_fetcher = HttpSourceFetcher(
            transport=httpx.MockTransport(
                lambda r, enc=bad_enc: httpx.Response(
                    200,
                    headers={"content-type": "text/html", "content-encoding": enc},
                    content=b"unused",
                )
            ),
            resolver=_public_resolver,
        )
        with pytest.raises(IngestionError) as enc_err:
            await enc_fetcher.fetch("https://example.com/enc", source_type=SourceType.URL)
        assert enc_err.value.code is IngestionErrorCode.FETCH_FAILED
        assert enc_err.value.retryable is False


async def test_http_source_fetcher_url_dns_total_timeout_failover_and_compression_edge_cases():
    import asyncio
    import gzip
    import zlib

    # 1. Initial slow DNS is bounded by total_timeout_seconds.
    async def slow_dns(host, port, **kwargs):
        await asyncio.sleep(0.2)
        return [(None, None, None, None, ("93.184.216.34", port))]

    dns_fetcher = HttpSourceFetcher(
        timeout_seconds=1.0,
        total_timeout_seconds=0.05,
        resolver=slow_dns,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200, headers={"content-type": "text/html"}, content=b"<p>ok</p>"
            )
        ),
    )
    with pytest.raises(IngestionError) as dns_err:
        await dns_fetcher.fetch("https://example.com/", source_type=SourceType.URL)
    assert dns_err.value.code is IngestionErrorCode.FETCH_FAILED
    assert dns_err.value.retryable is True

    # 2. Dual-stack failover continues past httpx.ConnectTimeout on the first IP.
    class _FailoverClient:
        attempts: list[str] = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def build_request(self, method, url, headers=None, extensions=None):
            return httpx.Request(method, url, headers=headers, extensions=extensions)

        async def send(self, request, stream=True):
            _FailoverClient.attempts.append(request.url.host)
            if len(_FailoverClient.attempts) == 1:
                raise httpx.ConnectTimeout("v6 timeout")
            return httpx.Response(
                200, headers={"content-type": "text/html"}, content=b"<p>v4 ok</p>"
            )

    import felops.adapters.ingestion.fetcher as fetcher_mod

    orig_async_client = fetcher_mod.httpx.AsyncClient
    fetcher_mod.httpx.AsyncClient = lambda *a, **kw: _FailoverClient()  # type: ignore[assignment]
    try:
        failover_fetcher = HttpSourceFetcher(
            resolver=lambda *a, **k: [
                (None, None, None, None, ("2606:2800:220:1:248:1893:25c8:1946", 443)),
                (None, None, None, None, ("93.184.216.34", 443)),
            ],
        )
        assert (
            await failover_fetcher.fetch("https://example.com/", source_type=SourceType.URL)
            == b"<p>v4 ok</p>"
        )
        assert len(_FailoverClient.attempts) == 2
    finally:
        fetcher_mod.httpx.AsyncClient = orig_async_client

    # 3. 200 OK + Content-Encoding: gzip with 0-byte body -> FETCH_FAILED (not empty_content).
    empty_gz_fetcher = HttpSourceFetcher(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200,
                headers={"content-type": "text/html", "content-encoding": "gzip"},
                stream=_chunked_stream(b"", chunk_size=1),
            )
        ),
        resolver=_public_resolver,
    )
    with pytest.raises(IngestionError) as empty_gz_err:
        await empty_gz_fetcher.fetch("https://example.com/empty-gz", source_type=SourceType.URL)
    assert empty_gz_err.value.code is IngestionErrorCode.FETCH_FAILED
    assert empty_gz_err.value.retryable is False

    # 4. Concatenated multi-member gzip decodes every member and enforces total cap.
    part1, part2 = b"<h1>Part1</h1>", b"<p>Part2</p>"
    multi_gz = gzip.compress(part1) + gzip.compress(part2)
    for split_size in (len(multi_gz), len(gzip.compress(part1)), 7):
        multi_fetcher = HttpSourceFetcher(
            max_url_bytes=1024,
            transport=httpx.MockTransport(
                lambda r, sz=split_size: httpx.Response(
                    200,
                    headers={"content-type": "text/html", "content-encoding": "gzip"},
                    stream=_chunked_stream(multi_gz, chunk_size=sz),
                )
            ),
            resolver=_public_resolver,
        )
        assert (
            await multi_fetcher.fetch("https://example.com/multi", source_type=SourceType.URL)
            == part1 + part2
        )

    multi_bomb = gzip.compress(b"A" * 150) + gzip.compress(b"B" * 150)
    bomb_multi_fetcher = HttpSourceFetcher(
        max_url_bytes=200,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200,
                headers={"content-type": "text/html", "content-encoding": "gzip"},
                stream=_chunked_stream(multi_bomb, chunk_size=32),
            )
        ),
        resolver=_public_resolver,
    )
    with pytest.raises(IngestionError) as multi_bomb_err:
        await bomb_multi_fetcher.fetch("https://example.com/multi-bomb", source_type=SourceType.URL)
    assert multi_bomb_err.value.code is IngestionErrorCode.VALIDATION_ERROR

    # 5. Raw deflate split with a 1-byte first chunk still succeeds.
    raw_plain = b"<html><body><h1>Split</h1><p>Raw deflate 1-byte chunk.</p></body></html>"
    raw_comp = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    raw_df = raw_comp.compress(raw_plain) + raw_comp.flush()
    df_fetcher = HttpSourceFetcher(
        max_url_bytes=1024,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200,
                headers={"content-type": "text/html", "content-encoding": "deflate"},
                stream=_chunked_stream(raw_df, chunk_size=1),
            )
        ),
        resolver=_public_resolver,
    )
    fetched_df = await df_fetcher.fetch("https://example.com/raw-df", source_type=SourceType.URL)
    assert fetched_df == raw_plain

    # 6. Eager pre-expanded compressed MockTransport responses are rejected.
    eager_gz_fetcher = HttpSourceFetcher(
        max_url_bytes=1024,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200,
                headers={"content-type": "text/html", "content-encoding": "gzip"},
                content=gzip.compress(b"<html><body>ok</body></html>"),
            )
        ),
        resolver=_public_resolver,
    )
    with pytest.raises(IngestionError) as eager_err:
        await eager_gz_fetcher.fetch("https://example.com/eager", source_type=SourceType.URL)
    assert eager_err.value.code is IngestionErrorCode.FETCH_FAILED

    # 7. E2E pipeline rejects un-headered raw gzip body as parse_failed (no 20MB load_html bypass).
    from felops.adapters.ingestion import TrafilaturaUrlParser

    raw_gz_html = gzip.compress(
        b"<html><body><main><h1>Bypass</h1>" + (b"<p>text</p>" * 300) + b"</main></body></html>"
    )
    bypass_fetcher = HttpSourceFetcher(
        max_url_bytes=512,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200, headers={"content-type": "text/html"}, content=raw_gz_html
            )
        ),
        resolver=_public_resolver,
    )
    pipe = pipeline(
        text_fetcher=bypass_fetcher,
        source_fetcher=bypass_fetcher,
        parsers={SourceType.URL: TrafilaturaUrlParser()},
        max_binary_bytes_by_type={SourceType.URL: 512},
    )
    res = await pipe.ingest(source(SourceType.URL, ref="https://example.com/bypass"))
    assert res.status is IngestionStatus.FAILED
    assert res.error is IngestionErrorCode.PARSE_FAILED


async def test_dedupe_skips_embed_delete_and_upsert_on_matching_fingerprint():
    embedding = FakeEmbeddingModel()
    store = FakeVectorStore()
    pipe = pipeline(model=embedding, store=store)
    first = await pipe.ingest(source(ref="hello world"))
    assert first.status is IngestionStatus.READY
    first_upserts = store.upsert_calls
    first_deletes = store.delete_calls
    first_embeds = embedding.embed_documents_calls
    fingerprint = pipe.index_fingerprint(first.content_hash)

    second = await pipe.ingest(
        source(ref="hello world"), reuse_if_fingerprint=fingerprint
    )
    assert second.status is IngestionStatus.READY
    assert second.chunks == first.chunks
    assert second.content_hash == first.content_hash
    assert embedding.embed_documents_calls == first_embeds
    assert store.delete_calls == first_deletes
    assert store.upsert_calls == first_upserts


async def test_dedupe_runs_when_content_or_embedding_model_changes():
    embedding = FakeEmbeddingModel()
    store = FakeVectorStore()
    pipe = pipeline(model=embedding, store=store)
    first = await pipe.ingest(source(ref="hello world"))
    assert first.status is IngestionStatus.READY
    first_embeds = embedding.embed_documents_calls
    first_upserts = store.upsert_calls
    first_fingerprint = pipe.index_fingerprint(first.content_hash)

    changed = await pipe.ingest(
        source(ref="goodbye world"), reuse_if_fingerprint=first_fingerprint
    )
    assert changed.status is IngestionStatus.READY
    assert changed.content_hash != first.content_hash
    assert embedding.embed_documents_calls > first_embeds
    assert store.upsert_calls > first_upserts

    other = FakeEmbeddingModel(model_id="other-model")
    other_pipe = pipeline(model=other, store=store)
    changed_embeds = embedding.embed_documents_calls
    changed_upserts = store.upsert_calls
    model_changed = await other_pipe.ingest(
        source(ref="goodbye world"), reuse_if_fingerprint=first_fingerprint
    )
    assert model_changed.status is IngestionStatus.READY
    assert other.embed_documents_calls >= 1
    assert store.upsert_calls > changed_upserts
    assert embedding.embed_documents_calls == changed_embeds


async def test_dedupe_never_skips_a_failing_parse():
    pipe = pipeline()
    failed = await pipe.ingest(source(ref="   "))
    assert failed.status is IngestionStatus.FAILED
    assert failed.error is IngestionErrorCode.EMPTY_CONTENT

    good = await pipe.ingest(source(ref="hello world"))
    fingerprint = pipe.index_fingerprint(good.content_hash)
    still_failed = await pipe.ingest(
        source(ref="   "), reuse_if_fingerprint=fingerprint
    )
    assert still_failed.status is IngestionStatus.FAILED
    assert still_failed.error is IngestionErrorCode.EMPTY_CONTENT


async def test_dedupe_invalidated_when_chunker_config_changes():
    embedding = FakeEmbeddingModel()
    store = FakeVectorStore()
    pipe1 = IngestionPipeline(
        embedding,
        store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=10, chunk_overlap=0)),
    )
    pipe2 = IngestionPipeline(
        embedding,
        store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=4, chunk_overlap=1)),
    )
    src = source(ref="0123456789abcdefghij")

    res1 = await pipe1.ingest(src)
    assert res1.status is IngestionStatus.READY
    assert res1.chunks == 2
    fp1 = pipe1.index_fingerprint(res1.content_hash)
    embeds1 = embedding.embed_documents_calls
    deletes1 = store.delete_calls
    upserts1 = store.upsert_calls

    res2 = await pipe2.ingest(src, reuse_if_fingerprint=fp1)
    assert res2.status is IngestionStatus.READY
    assert res2.content_hash == res1.content_hash
    assert pipe2.index_fingerprint(res2.content_hash) != fp1
    assert embedding.embed_documents_calls > embeds1
    assert store.delete_calls > deletes1
    assert store.upsert_calls > upserts1
    assert res2.chunks != res1.chunks
    assert len(store._data[("w", "a", "s")]) == res2.chunks


async def test_dedupe_preserves_existing_chunks_count():
    embedding = FakeEmbeddingModel()
    store = FakeVectorStore()
    pipe = pipeline(model=embedding, store=store)

    first = await pipe.ingest(source(ref="hello world"))
    assert first.status is IngestionStatus.READY
    assert first.chunks == 3
    fp = pipe.index_fingerprint(first.content_hash)
    embeds = embedding.embed_documents_calls
    upserts = store.upsert_calls
    deletes = store.delete_calls

    second = await pipe.ingest(
        source(ref="hello world"),
        reuse_if_fingerprint=fp,
        existing_chunks=7,
    )
    assert second.status is IngestionStatus.READY
    assert second.chunks == 7
    assert second.content_hash == first.content_hash
    assert embedding.embed_documents_calls == embeds
    assert store.upsert_calls == upserts
    assert store.delete_calls == deletes


async def test_partial_upsert_vector_store_error_rolls_back_and_preserves_retryable():
    class FailSecondUpsertStore(FakeVectorStore):
        async def upsert(self, ns, items):
            if self.upsert_calls == 1:
                self.upsert_calls += 1
                raise VectorStoreError("quota exceeded", retryable=False)
            await super().upsert(ns, items)

    store = FailSecondUpsertStore()
    pipe = IngestionPipeline(
        FakeEmbeddingModel(),
        store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=2, chunk_overlap=0)),
        upsert_batch_size=2,
    )
    res = await pipe.ingest(source(ref="abcdefghij"))
    assert res.status is IngestionStatus.FAILED
    assert res.error is IngestionErrorCode.UPSERT_FAILED
    assert res.retryable is False
    assert store.delete_calls == 2
    assert ("w", "a", "s") not in store._data


async def test_partial_upsert_rollback_delete_failure_logs_warning_and_returns_failed(caplog):
    class RollbackFailStore(FakeVectorStore):
        async def delete(self, ns, flt):
            if self.delete_calls >= 1:
                self.delete_calls += 1
                raise VectorStoreError("rollback delete down")
            return await super().delete(ns, flt)

        async def upsert(self, ns, items):
            if self.upsert_calls == 1:
                self.upsert_calls += 1
                raise VectorStoreError("second batch down", retryable=True)
            await super().upsert(ns, items)

    store = RollbackFailStore()
    pipe = IngestionPipeline(
        FakeEmbeddingModel(),
        store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=2, chunk_overlap=0)),
        upsert_batch_size=2,
    )
    with caplog.at_level("WARNING"):
        res = await pipe.ingest(source(ref="abcdefghij"))
    assert res.status is IngestionStatus.FAILED
    assert res.error is IngestionErrorCode.UPSERT_FAILED
    assert res.retryable is True
    assert store.delete_calls == 3
    assert any("Failed to clean up partial vectors" in msg for msg in caplog.messages)


async def test_partial_upsert_rollback_retries_once_on_transient_delete_failure(caplog):
    class TransientRollbackDeleteStore(FakeVectorStore):
        async def delete(self, ns, flt):
            if self.delete_calls == 1:
                self.delete_calls += 1
                raise VectorStoreError("transient rollback failure")
            return await super().delete(ns, flt)

        async def upsert(self, ns, items):
            if self.upsert_calls == 1:
                self.upsert_calls += 1
                raise VectorStoreError("second batch down", retryable=True)
            await super().upsert(ns, items)

    store = TransientRollbackDeleteStore()
    pipe = IngestionPipeline(
        FakeEmbeddingModel(),
        store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=2, chunk_overlap=0)),
        upsert_batch_size=2,
    )
    with caplog.at_level("WARNING"):
        res = await pipe.ingest(source(ref="abcdefghij"))
    assert res.status is IngestionStatus.FAILED
    assert res.error is IngestionErrorCode.UPSERT_FAILED
    assert res.retryable is True
    assert store.delete_calls == 3
    assert store._data.get(("w", "a", "s"), {}) == {}
    assert not any("Failed to clean up partial vectors" in msg for msg in caplog.messages)


async def test_binary_raw_bytes_parsed_cache_skips_parser_on_unchanged_resubmit():
    class CountingSourceFetcher:
        def __init__(self, payload: bytes) -> None:
            self.payload = payload
            self.calls = 0

        async def fetch(self, ref: str, *, source_type: SourceType) -> bytes:
            assert source_type is SourceType.PDF
            self.calls += 1
            return self.payload

    class CountingPdfParser:
        def __init__(self) -> None:
            self.calls = 0

        async def parse(self, raw: bytes, *, source: IngestionSource) -> ParsedDocument:
            self.calls += 1
            return ParsedDocument(
                text=f"parsed:{raw.decode('utf-8')}",
                page_count=1,
                page_routes=(PageRoute.DIGITAL,),
            )

    embedding = FakeEmbeddingModel()
    store = FakeVectorStore()
    fetcher = CountingSourceFetcher(b"%PDF-1.4-version-1")
    parser = CountingPdfParser()
    pipe = pipeline(
        model=embedding,
        store=store,
        source_fetcher=fetcher,
        parsers={SourceType.PDF: parser},
    )
    pdf_src = source(SourceType.PDF, "https://files.example/doc.pdf")

    res1 = await pipe.ingest(pdf_src)
    assert res1.status is IngestionStatus.READY
    assert parser.calls == 1
    assert embedding.embed_documents_calls == 1
    assert store.upsert_calls == 1
    assert store.delete_calls == 1
    fp = pipe.index_fingerprint(res1.content_hash)

    res2 = await pipe.ingest(pdf_src, reuse_if_fingerprint=fp)
    assert res2.status is IngestionStatus.READY
    assert res2.content_hash == res1.content_hash
    assert res2.chunks == res1.chunks
    assert parser.calls == 1
    assert embedding.embed_documents_calls == 1
    assert store.upsert_calls == 1
    assert store.delete_calls == 1

    fetcher.payload = b"%PDF-1.4-version-2"
    res3 = await pipe.ingest(pdf_src, reuse_if_fingerprint=fp)
    assert res3.status is IngestionStatus.READY
    assert parser.calls == 2
    assert embedding.embed_documents_calls == 2
    assert store.upsert_calls == 2
    assert res3.content_hash != res1.content_hash
