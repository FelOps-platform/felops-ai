from __future__ import annotations

import asyncio
from itertools import count

import pytest
from pydantic import ValidationError

from felops.adapters.ingestion.chunker import FixedSizeChunker
from felops.domain.ingestion import (
    ChunkingConfig,
    IngestionErrorCode,
    IngestionStatus,
    SourceType,
)
from felops.domain.knowledge_source import KnowledgeSource
from felops.services.ingestion import IngestionPipeline
from felops.services.knowledge_sources import (
    DuplicateSourceError,
    InMemorySourceStore,
    KnowledgeSourceService,
)
from tests.fakes.ingestion import FakePipeline
from tests.fakes.retrieval import FakeEmbeddingModel, FakeVectorStore

pytestmark = pytest.mark.asyncio

ARABIC = "الشحن يستغرق ٣ أيام"
_SOURCE_IDS = count(100)


def make_service(pipeline, **kwargs) -> KnowledgeSourceService:
    return KnowledgeSourceService(store=InMemorySourceStore(), pipeline=pipeline, **kwargs)


async def submit(
    service,
    *,
    source_id=None,
    source_type=SourceType.TEXT,
    ref=ARABIC,
    workspace_id="w1",
):
    return await service.submit(
        workspace_id=workspace_id,
        agent_id="12",
        source_id=str(next(_SOURCE_IDS) if source_id is None else source_id),
        source_type=source_type,
        name="faq",
        ref=ref,
    )


async def finished(service, workspace_id, source_id):
    for _ in range(200):
        record = await service.get(workspace_id, source_id)
        if record.status is not IngestionStatus.PROCESSING:
            return record
        await asyncio.sleep(0.01)
    raise AssertionError("source still processing")


async def test_text_source_becomes_ready():
    pipeline = FakePipeline(chunks=3)
    service = make_service(pipeline)
    record = await submit(service, source_id=123)
    assert record.status is IngestionStatus.PROCESSING and record.chunks == 0
    assert record.source_id == "123"
    done = await finished(service, "w1", record.source_id)
    assert (done.status, done.chunks, done.error) == (IngestionStatus.READY, 3, None)
    source = pipeline.sources[0]
    assert (source.workspace_id, source.agent_id, source.source_id) == (
        "w1",
        "12",
        record.source_id,
    )
    assert (source.type, source.name, source.ref) == (SourceType.TEXT, "faq", ARABIC)


async def test_failed_pipeline_result_is_stored_with_its_code():
    service = make_service(FakePipeline(error_code=IngestionErrorCode.FETCH_FAILED))
    record = await submit(service, source_type=SourceType.TXT, ref="https://files.example/a.txt")
    done = await finished(service, "w1", record.source_id)
    assert (done.status, done.chunks, done.error) == (IngestionStatus.FAILED, 0, "fetch_failed")


async def test_pipeline_crash_marks_failed_internal_error():
    service = make_service(FakePipeline(raises=RuntimeError("boom")))
    record = await submit(service)
    done = await finished(service, "w1", record.source_id)
    assert (done.status, done.error) == (IngestionStatus.FAILED, "internal_error")


@pytest.mark.parametrize(
    ("source_type", "name", "ref"),
    [
        (SourceType.TEXT, "   ", "hello"),
        (SourceType.TXT, "faq", "   "),
        (SourceType.URL, "faq", "   "),
    ],
)
async def test_blank_name_or_file_ref_is_rejected_at_submit(source_type, name, ref):
    pipeline = FakePipeline()
    service = make_service(pipeline)
    with pytest.raises(ValidationError):
        await service.submit(
            workspace_id="w1",
            agent_id="12",
            source_id="123",
            source_type=source_type,
            name=name,
            ref=ref,
        )
    assert pipeline.sources == []


async def test_workspace_isolation_with_shared_numeric_source_id():
    service = make_service(FakePipeline())
    a = await submit(service, workspace_id="w1", source_id=101)
    b = await submit(service, workspace_id="w2", source_id=101)
    done_a = await finished(service, "w1", a.source_id)
    done_b = await finished(service, "w2", b.source_id)
    assert done_a.workspace_id == "w1" and done_a.source_id == "101"
    assert done_b.workspace_id == "w2" and done_b.source_id == "101"
    assert await service.get("w3", "101") is None


async def test_duplicate_source_id_in_same_workspace_is_rejected():
    pipeline = FakePipeline()
    service = make_service(pipeline)
    record = await submit(service, workspace_id="w1", source_id=101)
    with pytest.raises(DuplicateSourceError):
        await submit(service, workspace_id="w1", source_id=101)
    done = await finished(service, "w1", record.source_id)
    assert done.status is IngestionStatus.READY
    assert len(pipeline.sources) == 1


async def test_blank_source_id_is_rejected_and_whitespace_is_stripped():
    pipeline = FakePipeline()
    service = make_service(pipeline)
    for invalid_id in ("", "   "):
        with pytest.raises(ValidationError):
            await service.submit(
                workspace_id="w1",
                agent_id="12",
                source_id=invalid_id,
                source_type=SourceType.TEXT,
                name="faq",
                ref=ARABIC,
            )
    assert pipeline.sources == []

    record = await service.submit(
        workspace_id="w1",
        agent_id="12",
        source_id=" 123 ",
        source_type=SourceType.TEXT,
        name="faq",
        ref=ARABIC,
    )
    assert record.source_id == "123"
    done = await finished(service, "w1", "123")
    assert done.source_id == "123"
    assert pipeline.sources[0].source_id == "123"


async def test_ingestion_concurrency_is_capped():
    pipeline = FakePipeline(delay=0.02)
    service = make_service(pipeline, max_concurrency=2)
    records = [await submit(service) for _ in range(6)]
    for record in records:
        await finished(service, "w1", record.source_id)
    assert pipeline.peak == 2


async def test_max_concurrency_must_be_positive():
    with pytest.raises(ValueError):
        make_service(FakePipeline(), max_concurrency=0)


async def test_close_cancels_running_ingestion():
    pipeline = FakePipeline(delay=30)
    service = make_service(pipeline)
    await submit(service)
    await asyncio.sleep(0.01)  # let the background task start
    assert pipeline.active == 1
    await asyncio.wait_for(service.close(), timeout=1)
    assert pipeline.active == 0


async def test_store_update_ignores_a_deleted_record():
    store = InMemorySourceStore()
    await store.update("w1", "src_missing", status=IngestionStatus.READY)  # must not raise
    assert await store.get("w1", "src_missing") is None


async def test_store_update_validates_changes():
    store = InMemorySourceStore()
    record = KnowledgeSource(
        source_id="s", workspace_id="w1", agent_id="12", type=SourceType.TEXT, name="n"
    )
    await store.add(record)
    with pytest.raises(ValidationError):
        await store.update("w1", "s", chunks=-1)


def real_service():
    store = FakeVectorStore()
    pipeline = IngestionPipeline(
        FakeEmbeddingModel(),
        store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=5, chunk_overlap=0)),
    )
    return make_service(pipeline), store


async def test_real_pipeline_text_source_is_ready_and_scoped():
    service, store = real_service()
    record = await submit(service)
    done = await finished(service, "w1", record.source_id)
    assert done.status is IngestionStatus.READY and done.chunks >= 1
    assert len(store._data[("w1", "12", record.source_id)]) == done.chunks


async def test_real_pipeline_pdf_is_unsupported():
    service, store = real_service()
    record = await submit(service, source_type=SourceType.PDF, ref="https://files.example/a.pdf")
    done = await finished(service, "w1", record.source_id)
    assert (done.status, done.error) == (IngestionStatus.FAILED, "unsupported_type")
    assert store.upsert_calls == 0
