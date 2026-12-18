from __future__ import annotations

import asyncio
import time
from itertools import count

import pytest
from pydantic import ValidationError

from felops.adapters.ingestion.chunker import FixedSizeChunker
from felops.domain.events import EventType
from felops.domain.ingestion import (
    ChunkingConfig,
    IngestionErrorCode,
    IngestionStatus,
    SourceType,
)
from felops.domain.job import JobStatus, JobType
from felops.domain.knowledge_source import KnowledgeSource
from felops.domain.retrieval_types import Vector, VectorItem
from felops.domain.workspace import NameSpace, WorkspaceContext
from felops.ports.vector import VectorStoreError
from felops.services.ingestion import IngestionPipeline, compute_index_fingerprint
from felops.services.jobs import InMemoryJobRepository
from felops.services.knowledge_sources import (
    InMemoryKnowledgeSourceRepository,
    KnowledgeSourceService,
    SourceAgentMismatch,
    SourceMetadataMismatch,
    SourceNotFailed,
    SourceNotFound,
    VectorStoreUnavailable,
)
from tests.fakes.ingestion import FakePipeline
from tests.fakes.knowledge_sources import FakeImageStore, RecordingSender
from tests.fakes.retrieval import FakeEmbeddingModel, FakeVectorStore

pytestmark = pytest.mark.asyncio

ARABIC = "الشحن يستغرق ٣ أيام"
_SOURCE_IDS = count(100)


def make_service(pipeline, **kwargs) -> KnowledgeSourceService:
    defaults = {
        "repository": InMemoryKnowledgeSourceRepository(),
        "jobs": InMemoryJobRepository(),
        "vector_store": FakeVectorStore(),
        "image_store": FakeImageStore(),
        "sender": RecordingSender(),
    }
    defaults.update(kwargs)
    return KnowledgeSourceService(pipeline=pipeline, **defaults)


async def submit(
    service,
    *,
    source_id=None,
    source_type=SourceType.TEXT,
    ref=ARABIC,
    workspace_id="w1",
    agent_id="12",
    name="faq",
):
    return await service.submit(
        workspace_id=workspace_id,
        agent_id=agent_id,
        source_id=str(next(_SOURCE_IDS) if source_id is None else source_id),
        source_type=source_type,
        name=name,
        ref=ref,
    )


async def finished(service, workspace_id, source_id):
    for _ in range(200):
        record = await service.get(workspace_id, source_id)
        if record.status is not IngestionStatus.PROCESSING:
            return record
        await asyncio.sleep(0.01)
    raise AssertionError("source still processing")


def jobs_for(jobs: InMemoryJobRepository, workspace_id: str) -> list:
    return [job for (ws, _), job in jobs._jobs.items() if ws == workspace_id]


async def test_text_source_becomes_ready_and_records_job():
    pipeline = FakePipeline(chunks=3)
    jobs = InMemoryJobRepository()
    sender = RecordingSender()
    service = make_service(pipeline, jobs=jobs, sender=sender)
    record = await submit(service, source_id=123)
    assert record.status is IngestionStatus.PROCESSING and record.chunks == 0
    assert record.source_id == "123"
    assert record.job_id is not None
    done = await finished(service, "w1", record.source_id)
    assert (done.status, done.chunks, done.error) == (IngestionStatus.READY, 3, None)
    assert done.job_id == record.job_id
    assert done.content_hash == "fake-content-hash"
    assert done.index_fingerprint == compute_index_fingerprint(
        content_hash="fake-content-hash", model_id="fake-bge-m3"
    )
    source = pipeline.sources[0]
    assert (source.workspace_id, source.agent_id, source.source_id) == (
        "w1",
        "12",
        record.source_id,
    )
    assert (source.type, source.name, source.ref) == (SourceType.TEXT, "faq", ARABIC)

    stored_jobs = jobs_for(jobs, "w1")
    assert len(stored_jobs) == 1
    job = stored_jobs[0]
    assert job.job_id == done.job_id
    assert job.job_type is JobType.INGEST
    assert job.conversation_id == ""
    assert job.request == {"source_id": "123", "type": "text", "name": "faq"}
    assert "ref" not in job.request
    assert job.status is JobStatus.DONE
    assert job.agent_id == "12"

    assert [event.type for event in sender.events] == [
        EventType.INGESTION_STATUS,
        EventType.INGESTION_STATUS,
    ]
    processing, ready = sender.events
    for event in (processing, ready):
        assert event.seq == 0
        assert event.conversation_id == ""
        assert event.job_id == done.job_id
        assert event.workspace_id == "w1"
        assert event.agent_id == "12"
    assert processing.data == {
        "source_id": 123,
        "agent_id": 12,
        "status": "processing",
        "chunks": 0,
        "error": None,
    }
    assert ready.data == {
        "source_id": 123,
        "agent_id": 12,
        "status": "ready",
        "chunks": 3,
        "error": None,
    }


@pytest.mark.parametrize("operation", ["submit", "retry"])
async def test_processing_webhook_does_not_block_submit_or_retry(operation: str):
    class _SlowProcessingSender:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.events = []

        async def send(self, event):
            if event.data["status"] == "processing":
                self.started.set()
                await asyncio.sleep(1.55)
            self.events.append(event)

    pipeline = (
        FakePipeline(error_code=IngestionErrorCode.FETCH_FAILED)
        if operation == "retry"
        else FakePipeline()
    )
    service = make_service(pipeline)
    source_id = "901" if operation == "retry" else "900"
    if operation == "retry":
        failed = await submit(service, source_id=source_id)
        assert (await finished(service, "w1", failed.source_id)).status is IngestionStatus.FAILED
        service._pipeline = FakePipeline()

    sender = _SlowProcessingSender()
    service._sender = sender
    started_at = time.monotonic()
    if operation == "retry":
        record = await service.retry(
            workspace_id="w1", source_id=source_id, ref="updated content"
        )
    else:
        record = await submit(service, source_id=source_id)
    elapsed = time.monotonic() - started_at

    assert elapsed < 0.5
    assert record.status is IngestionStatus.PROCESSING
    await asyncio.wait_for(sender.started.wait(), timeout=1)
    ready = await finished(service, "w1", source_id)
    assert ready.status is IngestionStatus.READY
    assert [event.data["status"] for event in sender.events] == ["processing", "ready"]


async def test_cancelling_submit_does_not_cancel_background_processing_webhook():
    class _BlockingSender:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.events = []

        async def send(self, event):
            if event.data["status"] == "processing":
                self.started.set()
                await self.release.wait()
            self.events.append(event)

    sender = _BlockingSender()
    service = make_service(FakePipeline(), sender=sender)
    request = asyncio.create_task(submit(service, source_id="902"))

    await asyncio.wait_for(sender.started.wait(), timeout=1)
    assert request.done()
    request.cancel()
    record = await request
    assert record.status is IngestionStatus.PROCESSING
    assert service._tasks
    sender.release.set()

    ready = await finished(service, "w1", record.source_id)
    assert ready.status is IngestionStatus.READY
    assert [event.data["status"] for event in sender.events] == ["processing", "ready"]


async def test_failed_pipeline_result_is_stored_with_its_code_and_job_error():
    jobs = InMemoryJobRepository()
    service = make_service(
        FakePipeline(error_code=IngestionErrorCode.FETCH_FAILED), jobs=jobs
    )
    record = await submit(service, source_type=SourceType.TXT, ref="https://files.example/a.txt")
    done = await finished(service, "w1", record.source_id)
    assert (done.status, done.chunks, done.error) == (IngestionStatus.FAILED, 0, "fetch_failed")
    [job] = jobs_for(jobs, "w1")
    assert job.status is JobStatus.FAILED
    assert job.error == "fetch_failed"


async def test_pipeline_crash_marks_failed_internal_error_and_failed_job():
    jobs = InMemoryJobRepository()
    service = make_service(FakePipeline(raises=RuntimeError("boom")), jobs=jobs)
    record = await submit(service)
    done = await finished(service, "w1", record.source_id)
    assert (done.status, done.error) == (IngestionStatus.FAILED, "internal_error")
    [job] = jobs_for(jobs, "w1")
    assert (job.status, job.error) == (JobStatus.FAILED, "internal_error")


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


async def test_resubmit_while_processing_is_idempotent_and_creates_no_second_job():
    started = asyncio.Event()
    release = asyncio.Event()
    pipeline = FakePipeline(started=started, release=release)
    jobs = InMemoryJobRepository()
    service = make_service(pipeline, jobs=jobs)
    record = await submit(service, workspace_id="w1", source_id=101)
    await asyncio.wait_for(started.wait(), timeout=1)
    again = await submit(service, workspace_id="w1", source_id=101)
    assert again.status is IngestionStatus.PROCESSING
    assert again.job_id == record.job_id
    assert len(jobs_for(jobs, "w1")) == 1
    assert len(pipeline.sources) == 1
    release.set()
    done = await finished(service, "w1", "101")
    assert done.status is IngestionStatus.READY
    assert len(pipeline.sources) == 1


async def test_resubmit_ready_starts_fresh_attempt_and_passes_stored_fingerprint():
    pipeline = FakePipeline()
    jobs = InMemoryJobRepository()
    service = make_service(pipeline, jobs=jobs)
    record = await submit(service, workspace_id="w1", source_id=101)
    first_done = await finished(service, "w1", "101")
    assert first_done.index_fingerprint is not None

    second = await submit(service, workspace_id="w1", source_id=101)
    assert second.status is IngestionStatus.PROCESSING
    assert second.job_id != record.job_id
    second_done = await finished(service, "w1", "101")
    assert second_done.status is IngestionStatus.READY
    assert pipeline.reuse_fingerprints == [None, first_done.index_fingerprint]
    stored_jobs = jobs_for(jobs, "w1")
    assert len(stored_jobs) == 2
    assert all(job.status is JobStatus.DONE for job in stored_jobs)
    assert second_done.job_id == second.job_id


async def test_resubmit_failed_always_reruns_without_reuse():
    pipeline = FakePipeline(error_code=IngestionErrorCode.FETCH_FAILED)
    jobs = InMemoryJobRepository()
    service = make_service(pipeline, jobs=jobs)
    record = await submit(service, workspace_id="w1", source_id=101)
    await finished(service, "w1", "101")

    pipeline.error_code = None
    second = await submit(service, workspace_id="w1", source_id=101)
    assert second.job_id != record.job_id
    done = await finished(service, "w1", "101")
    assert done.status is IngestionStatus.READY
    assert pipeline.reuse_fingerprints == [None, None]
    assert len(jobs_for(jobs, "w1")) == 2


async def test_resubmit_identity_and_metadata_mismatches():
    pipeline = FakePipeline()
    service = make_service(pipeline)
    await submit(service, workspace_id="w1", source_id=101, agent_id="12", name="faq")
    await finished(service, "w1", "101")

    with pytest.raises(SourceAgentMismatch):
        await submit(
            service, workspace_id="w1", source_id=101, agent_id="99", name="faq"
        )
    with pytest.raises(SourceMetadataMismatch):
        await submit(
            service,
            workspace_id="w1",
            source_id=101,
            agent_id="12",
            source_type=SourceType.TXT,
            name="faq",
        )
    with pytest.raises(SourceMetadataMismatch):
        await submit(
            service, workspace_id="w1", source_id=101, agent_id="12", name="other"
        )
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


async def test_retry_requires_failed_source_and_nonblank_ref():
    pipeline = FakePipeline(error_code=IngestionErrorCode.FETCH_FAILED)
    jobs = InMemoryJobRepository()
    images = FakeImageStore()
    vector_store = FakeVectorStore()
    service = make_service(
        pipeline, jobs=jobs, image_store=images, vector_store=vector_store
    )
    with pytest.raises(SourceNotFound):
        await service.retry(workspace_id="w1", source_id="404", ref="fresh")

    record = await submit(service, workspace_id="w1", source_id=101)
    failed = await finished(service, "w1", "101")
    assert failed.status is IngestionStatus.FAILED
    assert record.job_id == failed.job_id
    assert failed.content_hash == "fake-content-hash"

    for blank in ("", "   "):
        with pytest.raises(ValidationError):
            await service.retry(workspace_id="w1", source_id="101", ref=blank)
    assert vector_store.delete_calls == 0
    assert images.deleted == []
    assert len(jobs_for(jobs, "w1")) == 1

    started = asyncio.Event()
    release = asyncio.Event()
    processing_service = make_service(
        FakePipeline(started=started, release=release)
    )
    await submit(processing_service, workspace_id="w1", source_id=101)
    await asyncio.wait_for(started.wait(), timeout=1)
    with pytest.raises(SourceNotFailed):
        await processing_service.retry(
            workspace_id="w1", source_id="101", ref="fresh"
        )
    release.set()
    await finished(processing_service, "w1", "101")

    ready_service = make_service(FakePipeline())
    await submit(ready_service, workspace_id="w1", source_id=102)
    await finished(ready_service, "w1", "102")
    with pytest.raises(SourceNotFailed):
        await ready_service.retry(workspace_id="w1", source_id="102", ref="fresh")


async def test_retry_cleans_images_and_vectors_and_records_new_job():
    pipeline = FakePipeline(error_code=IngestionErrorCode.FETCH_FAILED)
    jobs = InMemoryJobRepository()
    images = FakeImageStore()
    vector_store = FakeVectorStore()
    sender = RecordingSender()
    service = make_service(
        pipeline,
        jobs=jobs,
        image_store=images,
        vector_store=vector_store,
        sender=sender,
    )
    record = await submit(service, workspace_id="w1", source_id=101)
    failed = await finished(service, "w1", "101")
    assert failed.status is IngestionStatus.FAILED

    pipeline.error_code = None
    retried = await service.retry(workspace_id="w1", source_id="101", ref="fresh ref")
    assert retried.status is IngestionStatus.PROCESSING
    assert retried.chunks == 0 and retried.error is None
    assert retried.job_id != record.job_id
    assert images.deleted == [("w1", "101")]
    assert vector_store.delete_calls == 1
    done = await finished(service, "w1", "101")
    assert done.status is IngestionStatus.READY
    assert done.job_id == retried.job_id
    assert pipeline.sources[-1].ref == "fresh ref"
    stored_jobs = {job.job_id: job for job in jobs_for(jobs, "w1")}
    assert len(stored_jobs) == 2
    assert stored_jobs[record.job_id].status is JobStatus.FAILED
    assert stored_jobs[retried.job_id].status is JobStatus.DONE
    assert [event.data["status"] for event in sender.events][-2:] == ["processing", "ready"]


async def test_retry_vector_failure_keeps_failed_row_and_can_be_repeated():
    pipeline = FakePipeline(error_code=IngestionErrorCode.FETCH_FAILED)
    jobs = InMemoryJobRepository()
    images = FakeImageStore()
    vector_store = FakeVectorStore()
    service = make_service(
        pipeline, jobs=jobs, image_store=images, vector_store=vector_store
    )
    record = await submit(service, workspace_id="w1", source_id=101)
    await finished(service, "w1", "101")

    pipeline.error_code = None
    vector_store.forced_exception = VectorStoreError("vector store down")
    with pytest.raises(VectorStoreUnavailable):
        await service.retry(workspace_id="w1", source_id="101", ref="fresh")
    still_failed = await service.get("w1", "101")
    assert still_failed is not None
    assert still_failed.status is IngestionStatus.FAILED
    assert still_failed.job_id == record.job_id
    assert len(jobs_for(jobs, "w1")) == 1

    vector_store.forced_exception = None
    await service.retry(workspace_id="w1", source_id="101", ref="fresh")
    done = await finished(service, "w1", "101")
    assert done.status is IngestionStatus.READY


async def test_delete_removes_row_vectors_images_and_is_idempotent():
    pipeline = FakePipeline()
    repository = InMemoryKnowledgeSourceRepository()
    images = FakeImageStore()
    vector_store = FakeVectorStore()
    service = make_service(
        pipeline, repository=repository, image_store=images, vector_store=vector_store
    )
    await submit(service, workspace_id="w1", source_id=101)
    await finished(service, "w1", "101")

    await service.delete(workspace_id="w1", source_id="101")
    assert await repository.get("w1", "101") is None
    assert vector_store.delete_calls == 1
    assert images.deleted == [("w1", "101")]
    await service.delete(workspace_id="w1", source_id="101")
    assert vector_store.delete_calls == 1
    assert images.deleted == [("w1", "101")]


async def test_delete_vector_failure_keeps_row_for_retry():
    vector_store = FakeVectorStore()
    service = make_service(FakePipeline(), vector_store=vector_store)
    await submit(service, workspace_id="w1", source_id=101)
    await finished(service, "w1", "101")
    vector_store.forced_exception = VectorStoreError("vector store down")
    with pytest.raises(VectorStoreUnavailable):
        await service.delete(workspace_id="w1", source_id="101")
    assert await service.get("w1", "101") is not None

    vector_store.forced_exception = None
    await service.delete(workspace_id="w1", source_id="101")
    assert await service.get("w1", "101") is None


async def test_delete_cancels_inflight_ingestion_and_prevents_recreation():
    started = asyncio.Event()
    release = asyncio.Event()
    pipeline = FakePipeline(started=started, release=release)
    jobs = InMemoryJobRepository()
    repository = InMemoryKnowledgeSourceRepository()
    vector_store = FakeVectorStore()
    images = FakeImageStore()
    service = make_service(
        pipeline,
        jobs=jobs,
        repository=repository,
        vector_store=vector_store,
        image_store=images,
    )
    record = await submit(service, workspace_id="w1", source_id=101)
    await asyncio.wait_for(started.wait(), timeout=1)
    assert pipeline.active == 1

    await asyncio.wait_for(
        service.delete(workspace_id="w1", source_id="101"), timeout=1
    )
    assert pipeline.active == 0
    assert await repository.get("w1", "101") is None
    assert vector_store.delete_calls == 1
    assert images.deleted == [("w1", "101")]
    [job] = jobs_for(jobs, "w1")
    assert job.job_id == record.job_id
    assert job.status is JobStatus.FAILED
    assert job.error == "cancelled"

    release.set()
    await asyncio.sleep(0.02)
    assert await repository.get("w1", "101") is None
    assert await service.get("w1", "101") is None


async def test_delete_during_ingestion_best_effort_image_failure():
    started = asyncio.Event()
    release = asyncio.Event()
    pipeline = FakePipeline(started=started, release=release)
    images = FakeImageStore(raises=OSError("disk gone"))
    service = make_service(pipeline, image_store=images)
    await submit(service, workspace_id="w1", source_id=101)
    await asyncio.wait_for(started.wait(), timeout=1)
    await service.delete(workspace_id="w1", source_id="101")
    assert await service.get("w1", "101") is None
    assert images.deleted == [("w1", "101")]


async def test_agent_purge_is_scoped_and_idempotent():
    pipeline = FakePipeline()
    repository = InMemoryKnowledgeSourceRepository()
    images = FakeImageStore()
    vector_store = FakeVectorStore()
    service = make_service(
        pipeline,
        repository=repository,
        image_store=images,
        vector_store=vector_store,
    )
    for ws, source_id, agent_id in (
        ("w1", "101", "12"),
        ("w1", "103", "12"),
        ("w1", "102", "99"),
        ("w2", "101", "12"),
    ):
        await submit(
            service, workspace_id=ws, source_id=source_id, agent_id=agent_id
        )
        await finished(service, ws, source_id)

    await service.purge_agent(workspace_id="w1", agent_id="12")
    assert await repository.get("w1", "101") is None
    assert await repository.get("w1", "103") is None
    assert await repository.get("w1", "102") is not None
    assert await repository.get("w2", "101") is not None
    assert images.deleted == [("w1", "101"), ("w1", "103")]
    assert vector_store.delete_calls == 2

    await service.purge_agent(workspace_id="w1", agent_id="12")
    assert vector_store.delete_calls == 2


async def test_agent_purge_reports_vector_failure_after_attempting_remaining_sources():
    class FailFirstDeleteStore(FakeVectorStore):
        def __init__(self) -> None:
            super().__init__()
            self.failed_once = False

        async def delete(self, ns, flt):
            if ns.source_id == "101" and not self.failed_once:
                self.failed_once = True
                raise VectorStoreError("down")
            return await super().delete(ns, flt)

    pipeline = FakePipeline()
    repository = InMemoryKnowledgeSourceRepository()
    vector_store = FailFirstDeleteStore()
    service = make_service(pipeline, repository=repository, vector_store=vector_store)
    for source_id in ("101", "102"):
        await submit(service, workspace_id="w1", source_id=source_id)
        await finished(service, "w1", source_id)
    with pytest.raises(VectorStoreUnavailable) as exc:
        await service.purge_agent(workspace_id="w1", agent_id="12")
    assert exc.value.source_id == "101"
    assert await repository.get("w1", "101") is not None
    assert await repository.get("w1", "102") is None

    await service.purge_agent(workspace_id="w1", agent_id="12")
    assert await repository.get("w1", "101") is None


async def test_sender_failure_is_logged_and_does_not_change_durable_status(caplog):
    sender = RecordingSender(fail=True)
    service = make_service(FakePipeline(chunks=2), sender=sender)
    record = await submit(service, workspace_id="w1", source_id=101)
    done = await finished(service, "w1", "101")
    assert record.status is IngestionStatus.PROCESSING
    assert done.status is IngestionStatus.READY
    assert done.chunks == 2
    assert sender.calls == 2
    assert sender.events == []
    assert any(
        "Failed to send ingestion.status" in message for message in caplog.messages
    )


async def test_non_numeric_ids_skip_contract_violating_event(caplog):
    sender = RecordingSender()
    service = make_service(FakePipeline(), sender=sender)
    record = await submit(service, workspace_id="w1", source_id="src_abc")
    done = await finished(service, "w1", "src_abc")
    assert record.source_id == "src_abc"
    assert done.status is IngestionStatus.READY
    assert sender.calls == 0
    assert any("non-numeric" in message for message in caplog.messages)


async def test_ingest_jobs_do_not_take_conversation_locks():
    started = asyncio.Event()
    release = asyncio.Event()
    pipeline = FakePipeline(started=started, release=release)
    jobs = InMemoryJobRepository()
    service = make_service(pipeline, jobs=jobs)
    await submit(service, workspace_id="w1", source_id=101)
    await submit(service, workspace_id="w1", source_id=102)
    await asyncio.wait_for(started.wait(), timeout=1)
    stored_jobs = jobs_for(jobs, "w1")
    assert len(stored_jobs) == 2
    assert all(job.job_type is JobType.INGEST for job in stored_jobs)
    assert all(job.conversation_id == "" for job in stored_jobs)
    release.set()
    assert (await finished(service, "w1", "101")).status is IngestionStatus.READY
    assert (await finished(service, "w1", "102")).status is IngestionStatus.READY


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


def real_service():
    store = FakeVectorStore()
    embedding = FakeEmbeddingModel()
    pipeline = IngestionPipeline(
        embedding,
        store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=5, chunk_overlap=0)),
    )
    jobs = InMemoryJobRepository()
    return make_service(pipeline, vector_store=store, jobs=jobs), store, embedding, jobs


async def test_real_pipeline_text_source_is_ready_and_scoped():
    service, store, _, _ = real_service()
    record = await submit(service)
    done = await finished(service, "w1", record.source_id)
    assert done.status is IngestionStatus.READY and done.chunks >= 1
    assert len(store._data[("w1", "12", record.source_id)]) == done.chunks
    assert done.content_hash is not None
    assert done.index_fingerprint == compute_index_fingerprint(
        content_hash=done.content_hash,
        model_id="fake-bge-m3",
        chunker_identity="fixed-v0:size=5:overlap=0",
    )


async def test_real_pipeline_same_source_unchanged_content_skips_embed_and_upsert():
    service, store, embedding, _ = real_service()
    await submit(service, workspace_id="w1", source_id=101, ref=ARABIC)
    first = await finished(service, "w1", "101")
    assert first.status is IngestionStatus.READY
    first_upserts = store.upsert_calls
    first_embeds = embedding.embed_documents_calls
    first_deletes = store.delete_calls
    first_chunks = first.chunks

    await submit(service, workspace_id="w1", source_id=101, ref=ARABIC)
    second = await finished(service, "w1", "101")
    assert second.status is IngestionStatus.READY
    assert second.chunks == first_chunks
    assert second.content_hash == first.content_hash
    assert store.upsert_calls == first_upserts
    assert store.delete_calls == first_deletes
    assert embedding.embed_documents_calls == first_embeds
    assert len(store._data[("w1", "12", "101")]) == first_chunks


async def test_real_pipeline_changed_content_replaces_vectors():
    service, store, embedding, _ = real_service()
    await submit(service, workspace_id="w1", source_id=101, ref=ARABIC)
    first = await finished(service, "w1", "101")
    assert first.status is IngestionStatus.READY
    first_embeds = embedding.embed_documents_calls

    await submit(service, workspace_id="w1", source_id=101, ref="Different content entirely")
    second = await finished(service, "w1", "101")
    assert second.status is IngestionStatus.READY
    assert second.content_hash != first.content_hash
    assert second.index_fingerprint != first.index_fingerprint
    assert embedding.embed_documents_calls > first_embeds
    assert store.delete_calls >= 1
    assert store._data[("w1", "12", "101")]
    assert {
        item.payload["content_hash"] for item in store._data[("w1", "12", "101")].values()
    } == {second.content_hash}


async def test_real_pipeline_changed_embedding_model_replaces_vectors():
    repository = InMemoryKnowledgeSourceRepository()
    jobs = InMemoryJobRepository()
    store = FakeVectorStore()
    pipeline = IngestionPipeline(
        FakeEmbeddingModel(),
        store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=5, chunk_overlap=0)),
    )
    service = make_service(
        pipeline, repository=repository, jobs=jobs, vector_store=store
    )
    await submit(service, workspace_id="w1", source_id=101, ref=ARABIC)
    first = await finished(service, "w1", "101")
    assert first.status is IngestionStatus.READY
    first_upserts = store.upsert_calls

    new_embedding = FakeEmbeddingModel(model_id="other-model")
    new_pipeline = IngestionPipeline(
        new_embedding,
        store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=5, chunk_overlap=0)),
    )
    service2 = make_service(
        new_pipeline, repository=repository, jobs=jobs, vector_store=store
    )
    await submit(service2, workspace_id="w1", source_id=101, ref=ARABIC)
    second = await finished(service2, "w1", "101")
    assert second.status is IngestionStatus.READY
    assert second.index_fingerprint != first.index_fingerprint
    assert store.upsert_calls > first_upserts
    assert new_embedding.embed_documents_calls >= 1


async def test_real_pipeline_pdf_is_unsupported():
    service, store, _, _ = real_service()
    record = await submit(service, source_type=SourceType.PDF, ref="https://files.example/a.pdf")
    done = await finished(service, "w1", record.source_id)
    assert (done.status, done.error) == (IngestionStatus.FAILED, "unsupported_type")
    assert store.upsert_calls == 0


async def test_resubmit_ready_to_failed_cleans_prior_vectors_and_images():
    class SwitchableTextFetcher:
        def __init__(self) -> None:
            self.fail = False

        async def fetch(self, ref: str) -> bytes:
            if self.fail:
                raise OSError("network down")
            return b"hello world"

    store = FakeVectorStore()
    images = FakeImageStore()
    fetcher = SwitchableTextFetcher()
    pipeline = IngestionPipeline(
        FakeEmbeddingModel(),
        store,
        text_fetcher=fetcher,
        image_store=images,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=5, chunk_overlap=0)),
    )
    service = make_service(pipeline, vector_store=store, image_store=images)

    await submit(
        service,
        workspace_id="w1",
        agent_id="12",
        source_id=101,
        source_type=SourceType.TXT,
        name="faq",
        ref="https://files.example/doc.txt",
    )
    ready = await finished(service, "w1", "101")
    assert ready.status is IngestionStatus.READY
    assert len(store._data[("w1", "12", "101")]) > 0

    await images.save(workspace_id="w1", source_id="101", image_id="p1", data=b"png")
    fetcher.fail = True

    await submit(
        service,
        workspace_id="w1",
        agent_id="12",
        source_id=101,
        source_type=SourceType.TXT,
        name="faq",
        ref="https://files.example/doc.txt",
    )
    failed = await finished(service, "w1", "101")
    assert (failed.status, failed.chunks, failed.error) == (
        IngestionStatus.FAILED,
        0,
        "fetch_failed",
    )
    assert store._data.get(("w1", "12", "101"), {}) == {}
    assert images.deleted == [("w1", "101")]


async def test_submit_on_failed_source_cleans_stale_vectors_and_images_and_handles_outage():
    pipeline = FakePipeline(error_code=IngestionErrorCode.FETCH_FAILED)
    jobs = InMemoryJobRepository()
    vector_store = FakeVectorStore()
    images = FakeImageStore()
    service = make_service(
        pipeline, jobs=jobs, vector_store=vector_store, image_store=images
    )

    await submit(service, workspace_id="w1", source_id=101)
    failed = await finished(service, "w1", "101")
    assert failed.status is IngestionStatus.FAILED

    ns = NameSpace(workspace_id="w1", agent_id="12", source_id="101")
    await vector_store.upsert(
        ns,
        [VectorItem(id="stale-1", vector=Vector(dense=[0.1] * 16), payload={"text": "stale"})],
    )
    await images.save(workspace_id="w1", source_id="101", image_id="p1", data=b"png")

    vector_store.forced_exception = VectorStoreError("down")
    with pytest.raises(VectorStoreUnavailable):
        await submit(service, workspace_id="w1", source_id=101)
    assert len(jobs_for(jobs, "w1")) == 1
    still_failed = await service.get("w1", "101")
    assert still_failed is not None and still_failed.status is IngestionStatus.FAILED

    vector_store.forced_exception = None
    images.deleted.clear()
    started = asyncio.Event()
    release = asyncio.Event()
    pipeline.error_code = None
    pipeline.started = started
    pipeline.release = release

    second = await submit(service, workspace_id="w1", source_id=101)
    await asyncio.wait_for(started.wait(), timeout=1)
    assert vector_store._data.get(("w1", "12", "101"), {}) == {}
    assert vector_store.delete_calls >= 2
    assert images.deleted == [("w1", "101")]

    release.set()
    done = await finished(service, "w1", "101")
    assert done.status is IngestionStatus.READY
    assert done.job_id == second.job_id


async def test_inflight_delete_vector_failure_marks_failed_and_allows_recovery():
    started = asyncio.Event()
    release = asyncio.Event()
    pipeline = FakePipeline(started=started, release=release)
    jobs = InMemoryJobRepository()
    vector_store = FakeVectorStore()
    sender = RecordingSender()
    service = make_service(
        pipeline, jobs=jobs, vector_store=vector_store, sender=sender
    )

    rec1 = await submit(service, workspace_id="w1", source_id=101)
    await asyncio.wait_for(started.wait(), timeout=1)
    vector_store.forced_exception = VectorStoreError("down")
    with pytest.raises(VectorStoreUnavailable):
        await service.delete(workspace_id="w1", source_id="101")

    after1 = await service.get("w1", "101")
    assert after1 is not None
    assert after1.status is IngestionStatus.FAILED
    assert after1.chunks == 0
    assert after1.error == "vector_store_unavailable"
    job1 = await jobs.get(WorkspaceContext(workspace_id="w1"), rec1.job_id)
    assert job1 is not None and job1.status is JobStatus.FAILED and job1.error == "cancelled"
    assert sender.events[-1].data["status"] == "failed"
    assert sender.events[-1].data["error"] == "vector_store_unavailable"

    vector_store.forced_exception = None
    pipeline.started = None
    pipeline.release = None
    retried = await service.retry(workspace_id="w1", source_id="101", ref="fresh")
    assert retried.status is IngestionStatus.PROCESSING
    done1 = await finished(service, "w1", "101")
    assert done1.status is IngestionStatus.READY

    started2 = asyncio.Event()
    release2 = asyncio.Event()
    pipeline.started = started2
    pipeline.release = release2
    rec2 = await submit(service, workspace_id="w1", source_id=102)
    await asyncio.wait_for(started2.wait(), timeout=1)
    vector_store.forced_exception = VectorStoreError("down")
    with pytest.raises(VectorStoreUnavailable):
        await service.delete(workspace_id="w1", source_id="102")

    after2 = await service.get("w1", "102")
    assert after2 is not None and after2.status is IngestionStatus.FAILED
    assert after2.error == "vector_store_unavailable"
    job2 = await jobs.get(WorkspaceContext(workspace_id="w1"), rec2.job_id)
    assert job2 is not None and job2.status is JobStatus.FAILED and job2.error == "cancelled"

    vector_store.forced_exception = None
    pipeline.started = None
    pipeline.release = None
    resubmitted = await submit(service, workspace_id="w1", source_id=102)
    assert resubmitted.status is IngestionStatus.PROCESSING
    done2 = await finished(service, "w1", "102")
    assert done2.status is IngestionStatus.READY


@pytest.mark.parametrize("race", ["deleted", "superseded"])
async def test_finish_attempt_skips_webhook_when_source_deleted_or_superseded(race):
    repo = InMemoryKnowledgeSourceRepository()
    sender = RecordingSender()

    class RacingJobRepository(InMemoryJobRepository):
        async def transition(self, ctx, job_id, to, *, error=None, approval_id=None):
            ok = await super().transition(
                ctx, job_id, to, error=error, approval_id=approval_id
            )
            if ok and to is JobStatus.DONE:
                if race == "deleted":
                    await repo.delete("w1", "101")
                else:
                    await repo.begin_attempt("w1", "101", job_id="job-newer")
            return ok

    jobs = RacingJobRepository()
    ctx = WorkspaceContext(workspace_id="w1")
    job, _ = await jobs.create(
        ctx,
        job_type=JobType.INGEST,
        conversation_id="",
        agent_id="12",
        request={"source_id": "101", "type": "text", "name": "faq"},
        idempotency_key=None,
    )
    assert await jobs.transition(ctx, job.job_id, JobStatus.RUNNING)

    record = KnowledgeSource(
        source_id="101",
        workspace_id="w1",
        agent_id="12",
        type=SourceType.TEXT,
        name="faq",
        status=IngestionStatus.PROCESSING,
        job_id=job.job_id,
    )
    await repo.add(record)
    service = make_service(FakePipeline(), repository=repo, jobs=jobs, sender=sender)

    await service._finish_attempt(
        ctx=ctx,
        record=record,
        job_id=job.job_id,
        status=IngestionStatus.READY,
        chunks=3,
        error=None,
        content_hash="hash-1",
        index_fingerprint="fp-1",
    )
    assert sender.calls == 0
    assert sender.events == []


async def test_aborted_running_transition_skips_pipeline_and_repo_errors_fail_job():
    class RejectRunningJobRepo(InMemoryJobRepository):
        async def transition(self, ctx, job_id, to, *, error=None, approval_id=None):
            if to is JobStatus.RUNNING:
                return False
            return await super().transition(
                ctx, job_id, to, error=error, approval_id=approval_id
            )

    pipeline = FakePipeline()
    service = make_service(pipeline, jobs=RejectRunningJobRepo())
    await submit(service, workspace_id="w1", source_id=101)
    task = service._tasks.get(("w1", "101"))
    if task is not None:
        await task
    assert pipeline.sources == []

    class FailingRepo(InMemoryKnowledgeSourceRepository):
        def __init__(self) -> None:
            super().__init__()
            self.fail_add = False
            self.fail_begin_attempt = False

        async def add(self, source):
            if self.fail_add:
                raise RuntimeError("db down")
            return await super().add(source)

        async def begin_attempt(self, workspace_id, source_id, *, job_id):
            if self.fail_begin_attempt:
                raise RuntimeError("db down")
            return await super().begin_attempt(workspace_id, source_id, job_id=job_id)

    failing_repo = FailingRepo()
    jobs = InMemoryJobRepository()
    pipeline2 = FakePipeline()
    service2 = make_service(pipeline2, repository=failing_repo, jobs=jobs)

    failing_repo.fail_add = True
    with pytest.raises(RuntimeError, match="db down"):
        await submit(service2, workspace_id="w1", source_id=101)
    [add_failed_job] = jobs_for(jobs, "w1")
    assert add_failed_job.status is JobStatus.FAILED
    assert add_failed_job.error == "internal_error"
    assert pipeline2.sources == []

    failing_repo.fail_add = False
    await submit(service2, workspace_id="w1", source_id=102)
    done = await finished(service2, "w1", "102")
    assert done.status is IngestionStatus.READY

    failing_repo.fail_begin_attempt = True
    with pytest.raises(RuntimeError, match="db down"):
        await submit(service2, workspace_id="w1", source_id=102)
    jobs_102 = sorted(
        (j for j in jobs_for(jobs, "w1") if j.request.get("source_id") == "102"),
        key=lambda j: j.created_at,
    )
    assert len(jobs_102) == 2
    assert jobs_102[0].status is JobStatus.DONE
    assert jobs_102[1].status is JobStatus.FAILED
    assert jobs_102[1].error == "internal_error"


async def test_per_source_locks_are_cleaned_up_after_operations_and_close():
    service = make_service(FakePipeline())
    await submit(service, workspace_id="w1", source_id=101)
    await finished(service, "w1", "101")
    assert service._locks == {}

    await service.delete(workspace_id="w1", source_id="101")
    assert service._locks == {}

    await submit(service, workspace_id="w1", source_id=102)
    await finished(service, "w1", "102")
    await service.purge_agent(workspace_id="w1", agent_id="12")
    assert service._locks == {}

    slow_service = make_service(FakePipeline(delay=10))
    await submit(slow_service, workspace_id="w1", source_id=103)
    await asyncio.sleep(0.01)
    await slow_service.close()
    assert slow_service._locks == {}


async def test_resubmit_ready_to_failed_retries_transient_vector_delete_and_preserves_error():
    class SwitchableTextFetcher:
        def __init__(self) -> None:
            self.fail = False

        async def fetch(self, ref: str) -> bytes:
            if self.fail:
                raise OSError("network down")
            return b"hello world"

    class FlakyDeleteStore(FakeVectorStore):
        def __init__(self) -> None:
            super().__init__()
            self.fail_remaining = 0

        async def delete(self, ns, flt):
            if self.fail_remaining > 0:
                self.fail_remaining -= 1
                self.delete_calls += 1
                raise VectorStoreError("transient delete failure")
            return await super().delete(ns, flt)

    store = FlakyDeleteStore()
    images = FakeImageStore()
    fetcher = SwitchableTextFetcher()
    pipeline = IngestionPipeline(
        FakeEmbeddingModel(),
        store,
        text_fetcher=fetcher,
        image_store=images,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=5, chunk_overlap=0)),
    )
    service = make_service(pipeline, vector_store=store, image_store=images)

    await submit(
        service,
        workspace_id="w1",
        agent_id="12",
        source_id=101,
        source_type=SourceType.TXT,
        name="faq",
        ref="https://files.example/doc.txt",
    )
    ready = await finished(service, "w1", "101")
    assert ready.status is IngestionStatus.READY
    assert len(store._data[("w1", "12", "101")]) > 0

    fetcher.fail = True
    store.fail_remaining = 1
    await submit(
        service,
        workspace_id="w1",
        agent_id="12",
        source_id=101,
        source_type=SourceType.TXT,
        name="faq",
        ref="https://files.example/doc.txt",
    )
    failed = await finished(service, "w1", "101")
    assert (failed.status, failed.chunks, failed.error) == (
        IngestionStatus.FAILED,
        0,
        "fetch_failed",
    )
    assert store._data.get(("w1", "12", "101"), {}) == {}
    assert store.delete_calls == 3


async def test_resubmit_ready_to_failed_vector_store_outage_preserves_chunks_and_recovers():
    class SwitchableTextFetcher:
        def __init__(self) -> None:
            self.fail = False
            self.payload = b"hello world"

        async def fetch(self, ref: str) -> bytes:
            if self.fail:
                raise OSError("network down")
            return self.payload

    store = FakeVectorStore()
    jobs = InMemoryJobRepository()
    sender = RecordingSender()
    fetcher = SwitchableTextFetcher()
    pipeline = IngestionPipeline(
        FakeEmbeddingModel(),
        store,
        text_fetcher=fetcher,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=5, chunk_overlap=0)),
    )
    service = make_service(
        pipeline, vector_store=store, jobs=jobs, sender=sender
    )

    await submit(
        service,
        workspace_id="w1",
        agent_id="12",
        source_id=101,
        source_type=SourceType.TXT,
        name="faq",
        ref="https://files.example/doc.txt",
    )
    ready = await finished(service, "w1", "101")
    assert ready.status is IngestionStatus.READY and ready.chunks >= 1
    prior_chunks = ready.chunks
    old_ids = set(store._data[("w1", "12", "101")])

    fetcher.fail = True
    store.forced_exception = VectorStoreError("qdrant down")
    await submit(
        service,
        workspace_id="w1",
        agent_id="12",
        source_id=101,
        source_type=SourceType.TXT,
        name="faq",
        ref="https://files.example/doc.txt",
    )
    failed = await finished(service, "w1", "101")
    assert failed.status is IngestionStatus.FAILED
    assert failed.error == "vector_store_unavailable"
    assert failed.chunks == prior_chunks
    assert set(store._data[("w1", "12", "101")]) == old_ids
    failed_job = await jobs.get(WorkspaceContext(workspace_id="w1"), failed.job_id)
    assert failed_job is not None
    assert failed_job.status is JobStatus.FAILED
    assert failed_job.error == "vector_store_unavailable"
    assert sender.events[-1].data["status"] == "failed"
    assert sender.events[-1].data["chunks"] == prior_chunks
    assert sender.events[-1].data["error"] == "vector_store_unavailable"

    store.forced_exception = None
    fetcher.fail = False
    fetcher.payload = b"short"
    await service.retry(
        workspace_id="w1", source_id="101", ref="https://files.example/doc.txt"
    )
    retried = await finished(service, "w1", "101")
    assert retried.status is IngestionStatus.READY
    assert retried.chunks == 1
    assert len(store._data[("w1", "12", "101")]) == 1
    assert not (old_ids & set(store._data[("w1", "12", "101")]))

    fetcher.payload = b"hello world"
    await submit(
        service,
        workspace_id="w1",
        agent_id="12",
        source_id=102,
        source_type=SourceType.TXT,
        name="faq",
        ref="https://files.example/doc2.txt",
    )
    ready2 = await finished(service, "w1", "102")
    assert ready2.status is IngestionStatus.READY and ready2.chunks >= 1

    fetcher.fail = True
    store.forced_exception = VectorStoreError("qdrant down")
    await submit(
        service,
        workspace_id="w1",
        agent_id="12",
        source_id=102,
        source_type=SourceType.TXT,
        name="faq",
        ref="https://files.example/doc2.txt",
    )
    failed2 = await finished(service, "w1", "102")
    assert failed2.status is IngestionStatus.FAILED
    assert failed2.error == "vector_store_unavailable"
    assert failed2.chunks == ready2.chunks

    store.forced_exception = None
    await service.delete(workspace_id="w1", source_id="102")
    assert await service.get("w1", "102") is None
    assert store._data.get(("w1", "12", "102"), {}) == {}


async def test_first_attempt_partial_upsert_rollback_and_service_cleanup_failure_recovers():
    class PartialUpsertOutageStore(FakeVectorStore):
        def __init__(self) -> None:
            super().__init__()
            self.fail_second_upsert = True
            self.outage = False
            self.per_source_upserts: dict[str, int] = {}

        async def delete(self, ns, flt):
            if self.outage:
                self.delete_calls += 1
                raise VectorStoreError("qdrant down")
            return await super().delete(ns, flt)

        async def upsert(self, ns, items):
            count = self.per_source_upserts.get(ns.source_id, 0)
            if self.fail_second_upsert and count == 1:
                self.per_source_upserts[ns.source_id] = count + 1
                self.upsert_calls += 1
                self.outage = True
                raise VectorStoreError("second batch down", retryable=True)
            self.per_source_upserts[ns.source_id] = count + 1
            await super().upsert(ns, items)

    store = PartialUpsertOutageStore()
    jobs = InMemoryJobRepository()
    sender = RecordingSender()
    pipeline = IngestionPipeline(
        FakeEmbeddingModel(),
        store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=2, chunk_overlap=0)),
        upsert_batch_size=2,
    )
    service = make_service(
        pipeline, vector_store=store, jobs=jobs, sender=sender
    )

    await submit(service, workspace_id="w1", source_id=101, ref="abcdefghij")
    failed = await finished(service, "w1", "101")
    assert failed.status is IngestionStatus.FAILED
    assert failed.error == "vector_store_unavailable"
    assert failed.chunks == 1
    assert len(store._data[("w1", "12", "101")]) == 2
    assert store.delete_calls == 5
    failed_job = await jobs.get(WorkspaceContext(workspace_id="w1"), failed.job_id)
    assert failed_job is not None
    assert failed_job.status is JobStatus.FAILED
    assert failed_job.error == "vector_store_unavailable"
    assert sender.events[-1].data["status"] == "failed"
    assert sender.events[-1].data["chunks"] == 1
    assert sender.events[-1].data["error"] == "vector_store_unavailable"

    partial_ids = set(store._data[("w1", "12", "101")])
    store.outage = False
    store.fail_second_upsert = False
    await service.retry(workspace_id="w1", source_id="101", ref="zz")
    done = await finished(service, "w1", "101")
    assert done.status is IngestionStatus.READY
    assert done.chunks == 1
    assert len(store._data[("w1", "12", "101")]) == 1
    assert not (partial_ids & set(store._data[("w1", "12", "101")]))

    store.fail_second_upsert = True
    await submit(service, workspace_id="w1", source_id=102, ref="abcdefghij")
    failed2 = await finished(service, "w1", "102")
    assert failed2.status is IngestionStatus.FAILED
    assert failed2.error == "vector_store_unavailable"
    assert failed2.chunks == 1
    assert len(store._data[("w1", "12", "102")]) == 2

    store.outage = False
    await service.delete(workspace_id="w1", source_id="102")
    assert await service.get("w1", "102") is None
    assert store._data.get(("w1", "12", "102"), {}) == {}


async def test_mock_backend_sink_receives_ingestion_status_webhook():
    import httpx
    from mocks.mock_backend.app import MockBackendConfig, create_app

    from felops.adapters.connector import BackendConnectorConfig, BackendWebhookSender

    mock_app = create_app(MockBackendConfig(ai_identity_token="dev-ai-token"))
    transport = httpx.ASGITransport(app=mock_app)
    pipeline = FakePipeline(chunks=4)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://mock-backend"
    ) as http_client:
        sender = BackendWebhookSender(
            BackendConnectorConfig(
                url="http://mock-backend", ai_identity_token="dev-ai-token"
            ),
            client=http_client,
        )
        service = make_service(pipeline, sender=sender)
        submitted = await submit(service, workspace_id="3", agent_id="12", source_id="99")
        done = await finished(service, "3", "99")
        if service._tasks:
            await asyncio.gather(*list(service._tasks.values()))

    assert done.status is IngestionStatus.READY
    events = mock_app.state.mock_backend.list_webhooks("ingestion.status")
    assert len(events) == 2
    assert [event["data"]["status"] for event in events] == ["processing", "ready"]
    ready = events[-1]
    assert ready["workspace_id"] == 3
    assert ready["agent_id"] == 12
    assert ready["conversation_id"] is None
    assert ready["job_id"] == submitted.job_id
    assert ready["data"] == {
        "source_id": 99,
        "agent_id": 12,
        "status": "ready",
        "chunks": 4,
        "error": None,
    }
