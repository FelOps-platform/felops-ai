from __future__ import annotations

import asyncio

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
from felops.services.knowledge_sources import InMemorySourceStore, KnowledgeSourceService
from tests.fakes.ingestion import FakePipeline
from tests.fakes.retrieval import FakeEmbeddingModel, FakeVectorStore

pytestmark = pytest.mark.asyncio

ARABIC = "الشحن يستغرق ٣ أيام"


def make_service(pipeline, **kwargs) -> KnowledgeSourceService:
    return KnowledgeSourceService(store=InMemorySourceStore(), pipeline=pipeline, **kwargs)


async def submit(
    service, *, source_id="101", source_type=SourceType.TEXT, ref=ARABIC, workspace_id="w1"
):
    return await service.submit(
        workspace_id=workspace_id,
        source_id=source_id,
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
    record = await submit(service)
    assert record.source_id == "101" and record.status is IngestionStatus.PROCESSING
    assert record.chunks == 0
    done = await finished(service, "w1", "101")
    assert (done.status, done.chunks, done.error) == (IngestionStatus.READY, 3, None)
    source = pipeline.sources[0]
    assert (source.workspace_id, source.source_id) == ("w1", "101")
    assert (source.type, source.name, source.ref) == (SourceType.TEXT, "faq", ARABIC)


async def test_failed_pipeline_result_is_stored_with_its_code():
    service = make_service(FakePipeline(error_code=IngestionErrorCode.FETCH_FAILED))
    await submit(service, source_type=SourceType.TXT, ref="https://files.example/a.txt")
    done = await finished(service, "w1", "101")
    assert (done.status, done.chunks, done.error) == (IngestionStatus.FAILED, 0, "fetch_failed")


async def test_pipeline_crash_marks_failed_internal_error():
    service = make_service(FakePipeline(raises=RuntimeError("boom")))
    await submit(service)
    done = await finished(service, "w1", "101")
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
            workspace_id="w1", source_id="101", source_type=source_type, name=name, ref=ref
        )
    assert pipeline.sources == []
    assert await service.get("w1", "101") is None


async def test_duplicate_submit_returns_the_existing_record_and_ingests_once():
    pipeline = FakePipeline()
    service = make_service(pipeline)
    await submit(service)
    await finished(service, "w1", "101")
    again = await submit(service, ref="a different body is ignored")
    assert (again.status, again.chunks) == (IngestionStatus.READY, 3)
    assert len(pipeline.sources) == 1


async def test_same_source_id_in_another_workspace_is_a_separate_source():
    pipeline = FakePipeline()
    service = make_service(pipeline)
    await submit(service, workspace_id="w1")
    await submit(service, workspace_id="w2")
    await finished(service, "w1", "101")
    await finished(service, "w2", "101")
    assert len(pipeline.sources) == 2
    assert await service.get("w3", "101") is None


async def test_ingestion_concurrency_is_capped():
    pipeline = FakePipeline(delay=0.02)
    service = make_service(pipeline, max_concurrency=2)
    ids = [str(n) for n in range(1, 7)]
    for source_id in ids:
        await submit(service, source_id=source_id)
    for source_id in ids:
        await finished(service, "w1", source_id)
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
    await store.update("w1", "999", status=IngestionStatus.READY)  # must not raise
    assert await store.get("w1", "999") is None


async def test_store_update_validates_changes():
    store = InMemorySourceStore()
    await store.add(
        KnowledgeSource(source_id="101", workspace_id="w1", type=SourceType.TEXT, name="n")
    )
    with pytest.raises(ValidationError):
        await store.update("w1", "101", chunks=-1)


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
    await submit(service)
    done = await finished(service, "w1", "101")
    assert done.status is IngestionStatus.READY and done.chunks >= 1
    assert len(store._data[("w1", "101")]) == done.chunks


async def test_real_pipeline_pdf_is_unsupported():
    service, store = real_service()
    await submit(service, source_type=SourceType.PDF, ref="https://files.example/a.pdf")
    done = await finished(service, "w1", "101")
    assert (done.status, done.error) == (IngestionStatus.FAILED, "unsupported_type")
    assert store.upsert_calls == 0
