"""Submit-message use case (§2.2, §7.1, §8.2 step 1).

Responsibilities:
  1. Enforce workspace/conversation concurrency and idempotency via ``JobRepository``.
  2. Check persisted checkpoint approval state as defense-in-depth.
  3. Create a ``Job`` with status=``QUEUED`` via ``JobRepository``.
  4. Resolve ``AgentRef`` (V1: static customer_support, external) and ``effective_tools``.
  5. Build initial ``AgentState`` from the request.
  6. Spawn an asyncio background task running ``run_graph_job()`` which:
     a. Sets job status to ``RUNNING``.
     b. Streams graph updates and custom deltas to ``EventBus``.
     c. On approval interrupt, commits ``WAITING_APPROVAL`` + ``approval_id`` before
        emitting ``approval.required`` / holding reply, leaving the job paused.
     d. On clean completion, sets job status to ``DONE`` and emits ``job.completed``.
     e. On exception or non-paused cancellation, sets job status to ``FAILED``.
  7. Return the ``Job`` (caller extracts ``job_id`` for the 202 response).

Future extension points (documented, not built):
  - Task 3.4: ``resume_job()`` reusing ``run_graph_job()`` for approval decisions.
  - Task 3.10: webhook delivery on job completion / pause.
  - Task 5.8: startup recovery scan of orphaned ``QUEUED`` / ``RUNNING`` jobs.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import inspect
import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from felops.domain.agent import DEFAULT_AUDIENCE, DEFAULT_SUB_AGENT_ID
from felops.domain.events import EventType
from felops.domain.job import ActiveJobExists, Job, JobSender, JobStatus, JobType
from felops.domain.state import AgentConfig, ApprovalStatus, TraceEvent
from felops.domain.workspace import WorkspaceContext, make_thread_id, workspace_ctx_var
from felops.ports.jobs import JobRepository
from felops.ports.tools import ToolRegistryPort
from felops.services.event_bus import EventBus
from felops.services.jobs import InMemoryJobRepository

logger = logging.getLogger(__name__)

# Sanitized values stored in Job.error. Never store str(exc): it can leak secrets.
ERROR_INTERNAL = "internal_error"
ERROR_CANCELLED = "cancelled"
_TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (TimeoutError, ConnectionError)


def _iter_text_deltas(text: str) -> Iterator[str]:
    if not text:
        return
    for match in re.finditer(r"\S+\s*|\s+", text):
        yield match.group(0)


def _is_retryable(exc: BaseException) -> bool:
    flag = getattr(exc, "retryable", None)
    if isinstance(flag, bool):
        return flag
    return isinstance(exc, _TRANSIENT_ERRORS)


def _normalize_interrupt_items(raw_interrupts: Any) -> tuple[Any, ...]:
    if raw_interrupts is None:
        return ()
    if isinstance(raw_interrupts, Mapping):
        return (raw_interrupts,)
    if isinstance(raw_interrupts, Sequence) and not isinstance(raw_interrupts, (str, bytes)):
        return tuple(raw_interrupts)
    return (raw_interrupts,)


def _extract_approval_id_from_interrupts(raw_interrupts: Any, *, strict: bool) -> str | None:
    items = _normalize_interrupt_items(raw_interrupts)
    if not items:
        return None
    for item in items:
        value = getattr(item, "value", item)
        if isinstance(value, Mapping):
            raw_id = value.get("approval_id")
            if isinstance(raw_id, str) and raw_id.strip():
                return raw_id.strip()
    if strict:
        raise ValueError("interrupt payload must be a dict containing a non-empty 'approval_id'")
    return None


async def _extract_interrupt_approval_id(
    graph: CompiledStateGraph,
    config: RunnableConfig,
) -> tuple[bool, str | None]:
    """Inspect graph state after execution when a checkpointer is attached.

    Returns ``(interrupted, approval_id)``. Raises ``ValueError`` if interrupted
    without a mapping payload containing a non-empty string ``"approval_id"``.
    """
    if getattr(graph, "checkpointer", None) is None:
        return False, None
    aget_state = getattr(graph, "aget_state", None)
    if not inspect.iscoroutinefunction(aget_state):
        return False, None
    snapshot = await aget_state(config)
    if snapshot is None:
        return False, None
    interrupts: list[Any] = list(_normalize_interrupt_items(getattr(snapshot, "interrupts", None)))
    for task in getattr(snapshot, "tasks", None) or ():
        interrupts.extend(_normalize_interrupt_items(getattr(task, "interrupts", None)))
    if not interrupts:
        return False, None
    return True, _extract_approval_id_from_interrupts(interrupts, strict=True)


async def _transition_job_record(
    jobs: JobRepository,
    ctx: WorkspaceContext,
    job: Job,
    to: JobStatus,
    *,
    error: str | None = None,
    approval_id: str | None = None,
) -> bool:
    updated = await jobs.transition(
        ctx,
        job.job_id,
        to,
        error=error,
        approval_id=approval_id,
    )
    if updated:
        now = datetime.now(timezone.utc)
        job.status = to
        if error is not None:
            job.error = error
        if approval_id is not None:
            job.approval_id = approval_id.strip()
        job.updated_at = now
        if to in {JobStatus.DONE, JobStatus.FAILED}:
            job.finished_at = now
    return updated


def _publish_event(
    event_bus: EventBus | None,
    job: Job,
    event_type: EventType,
    data: dict[str, Any],
    sub_agent_id: str = DEFAULT_SUB_AGENT_ID,
) -> None:
    """Publish one event for ``job`` without allowing bus errors to fail it."""
    if event_bus is None:
        return
    try:
        event_bus.publish(
            event_type=event_type,
            workspace_id=job.workspace_id,
            agent_id=job.agent_id,
            conversation_id=job.conversation_id,
            job_id=job.job_id,
            sub_agent_id=sub_agent_id,
            data=data,
        )
    except Exception:
        logger.exception("Failed to publish %s for job %s.", event_type.value, job.job_id)


def _emit_trace_event_to_bus(
    event_bus: EventBus | None,
    job: Job,
    channel: str,
    trace_event: TraceEvent,
    sub_agent_id: str,
    *,
    streamed: bool = False,
) -> bool:
    try:
        event_type = EventType(trace_event.event_type)
    except ValueError:
        logger.warning("Unknown trace event type %r; skipping.", trace_event.event_type)
        return False

    if event_type is EventType.MESSAGE_DELTA and channel == "whatsapp":
        return False

    data = dict(trace_event.data)

    if event_type is EventType.MESSAGE_FINAL and channel != "whatsapp" and not streamed:
        text = data.get("text")
        if isinstance(text, str):
            # NOTE: post-completion chunking, NOT token streaming (Task 1.8 Phase D
            # replaces this).
            for chunk in _iter_text_deltas(text):
                _publish_event(
                    event_bus,
                    job,
                    EventType.MESSAGE_DELTA,
                    {"text": chunk},
                    sub_agent_id,
                )

    _publish_event(event_bus, job, event_type, data, sub_agent_id)
    return event_type is EventType.MESSAGE_FINAL


def _collect_update_trace_events(update: Mapping[str, Any]) -> tuple[list[TraceEvent], bool]:
    events: list[TraceEvent] = []
    has_approval_required = False
    for node_name, node_output in update.items():
        if node_name == "__interrupt__" or not isinstance(node_output, dict):
            continue
        for trace_event in node_output.get("execution_trace") or ():
            if not isinstance(trace_event, TraceEvent):
                logger.warning("Malformed execution trace entry; skipping.")
                continue
            if trace_event.event_type == EventType.APPROVAL_REQUIRED.value:
                has_approval_required = True
            events.append(trace_event)
    return events, has_approval_required


# Interface for task 3.2: when approval_gate calls interrupt(payload),
# payload must be a dict containing a non-empty string key "approval_id".
# Per ADR-0009, orchestrator nodes remain pure and never touch JobRepository directly;
# run_graph_job() buffers pre-interrupt approval.required events and commits
# WAITING_APPROVAL + approval_id BEFORE emitting approval.required to EventBus.
#
# Hand-off notes for downstream tasks:
# - Task 3.4 / 3.10: Design §6.5 is silent on whether the paused waiting_approval job
#   transitions to DONE on resume; keep waiting_approval -> done|failed in ALLOWED_FROM
#   and avoid emitting a duplicate job.completed webhook if transitioned.
# - Task 5.8: startup recovery should handle orphaned queued jobs alongside running jobs.
# - Task 7.10: Postgres Idempotency-Key persistence for messages is covered by jobs_idempotency_uq.
async def run_graph_job(
    *,
    jobs: JobRepository,
    graph: CompiledStateGraph,
    ctx: WorkspaceContext,
    job: Job,
    graph_input: Any,
    config: RunnableConfig,
    event_bus: EventBus | None = None,
    channel: str = "",
    sub_agent_id: str = DEFAULT_SUB_AGENT_ID,
) -> None:
    """Run one graph invocation, stream SSE events, and record the job outcome.

    ``graph_input`` is the initial state for interactive jobs and a
    ``Command(resume=...)`` for resume jobs (Task 3.4 reuses this function).
    """
    streamed = False
    final_published = False
    paused_approval_id: str | None = None
    pending_approval_id: str | None = None
    buffered_approval_events: list[TraceEvent] = []

    def _flush_buffered() -> None:
        nonlocal final_published
        if not buffered_approval_events:
            return
        for trace_event in buffered_approval_events:
            final_published = (
                _emit_trace_event_to_bus(
                    event_bus,
                    job,
                    channel,
                    trace_event,
                    sub_agent_id,
                    streamed=streamed,
                )
                or final_published
            )
        buffered_approval_events.clear()

    async def _enter_waiting_approval(approval_id: str) -> None:
        nonlocal paused_approval_id, pending_approval_id
        pending_approval_id = approval_id
        updated = await _transition_job_record(
            jobs,
            ctx,
            job,
            JobStatus.WAITING_APPROVAL,
            approval_id=approval_id,
        )
        if not updated and job.status is not JobStatus.WAITING_APPROVAL:
            stored = await jobs.get(ctx, job.job_id)
            if stored is not None and stored.status is JobStatus.WAITING_APPROVAL:
                job.status = stored.status
                job.approval_id = stored.approval_id
                job.updated_at = stored.updated_at
            else:
                buffered_approval_events.clear()
                return
        paused_approval_id = job.approval_id or approval_id
        _flush_buffered()

    try:
        if not await _transition_job_record(jobs, ctx, job, JobStatus.RUNNING):
            logger.warning("Job %s could not transition to running; skipping.", job.job_id)
            return

        async for mode, payload in graph.astream(
            graph_input,
            config=config,
            stream_mode=["updates", "custom"],
        ):
            if mode == "updates":
                if not isinstance(payload, dict):
                    continue
                trace_events, has_approval_required = _collect_update_trace_events(payload)
                if payload.get("__interrupt__"):
                    approval_id = _extract_approval_id_from_interrupts(
                        payload["__interrupt__"],
                        strict=True,
                    )
                    if approval_id is None:
                        raise ValueError("interrupt payload must contain a non-empty 'approval_id'")
                    if trace_events:
                        buffered_approval_events.extend(trace_events)
                    await _enter_waiting_approval(approval_id)
                elif has_approval_required or buffered_approval_events:
                    buffered_approval_events.extend(trace_events)
                else:
                    for trace_event in trace_events:
                        final_published = (
                            _emit_trace_event_to_bus(
                                event_bus,
                                job,
                                channel,
                                trace_event,
                                sub_agent_id,
                                streamed=streamed,
                            )
                            or final_published
                        )
            elif mode == "custom":
                if isinstance(payload, TraceEvent):
                    # Live node events (tool.*) take the same path as trace events.
                    final_published = (
                        _emit_trace_event_to_bus(
                            event_bus,
                            job,
                            channel,
                            payload,
                            sub_agent_id,
                            streamed=streamed,
                        )
                        or final_published
                    )
                    if (
                        payload.event_type == EventType.MESSAGE_DELTA.value
                        and channel != "whatsapp"
                    ):
                        streamed = True
                elif (
                    channel != "whatsapp"
                    and isinstance(payload, dict)
                    and isinstance(payload.get("text"), str)
                ):
                    _publish_event(
                        event_bus,
                        job,
                        EventType.MESSAGE_DELTA,
                        {"text": payload["text"]},
                        sub_agent_id,
                    )
                    streamed = True

        if paused_approval_id is None and not final_published:
            interrupted, fallback_approval_id = await _extract_interrupt_approval_id(graph, config)
            if interrupted:
                if fallback_approval_id is None:
                    raise ValueError("interrupt payload must contain a non-empty 'approval_id'")
                await _enter_waiting_approval(fallback_approval_id)

        if paused_approval_id is None and buffered_approval_events:
            _flush_buffered()

        if paused_approval_id is not None or job.status is JobStatus.WAITING_APPROVAL:
            logger.info(
                "Job %s paused waiting for approval %s (workspace=%s, conversation=%s).",
                job.job_id,
                job.approval_id or paused_approval_id,
                job.workspace_id,
                job.conversation_id,
            )
            return

        transitioned = await _transition_job_record(jobs, ctx, job, JobStatus.DONE)
        if transitioned and final_published:
            _publish_event(
                event_bus,
                job,
                EventType.JOB_COMPLETED,
                {"status": job.status.value},
                sub_agent_id,
            )
        logger.info("Job %s completed with status=%s.", job.job_id, job.status.value)
    except asyncio.CancelledError:
        target_approval_id = paused_approval_id or pending_approval_id
        if target_approval_id is not None or job.status is JobStatus.WAITING_APPROVAL:
            if target_approval_id is not None and job.status is not JobStatus.WAITING_APPROVAL:
                try:
                    await asyncio.shield(
                        _transition_job_record(
                            jobs,
                            ctx,
                            job,
                            JobStatus.WAITING_APPROVAL,
                            approval_id=target_approval_id,
                        )
                    )
                except Exception:
                    logger.exception(
                        "Failed to persist waiting_approval during cancellation of job %s.",
                        job.job_id,
                    )
            raise
        try:
            await asyncio.shield(
                _transition_job_record(jobs, ctx, job, JobStatus.FAILED, error=ERROR_CANCELLED)
            )
        except Exception:
            logger.exception("Failed to transition cancelled job %s to failed.", job.job_id)
        raise
    except Exception as exc:
        logger.exception(
            "Job %s failed (workspace=%s, conversation=%s).",
            job.job_id,
            job.workspace_id,
            job.conversation_id,
        )
        if paused_approval_id is None and job.status is not JobStatus.WAITING_APPROVAL:
            try:
                await _transition_job_record(jobs, ctx, job, JobStatus.FAILED, error=ERROR_INTERNAL)
            except Exception:
                logger.exception("Failed to mark job %s as failed.", job.job_id)
            _publish_event(
                event_bus,
                job,
                EventType.ERROR,
                {
                    "code": ERROR_INTERNAL,
                    "retryable": _is_retryable(exc),
                    "message": "Internal error",
                },
                sub_agent_id,
            )


@dataclass(frozen=True)
class SubmitMessageCommand:
    """All inputs needed to submit an interactive message."""

    workspace: WorkspaceContext
    conversation_id: str
    idempotency_key: str
    agent_id: str
    channel: str
    content: str
    locale: str
    sender: JobSender | None
    agent_config: AgentConfig
    request: dict[str, Any] | None = None


class DuplicateIdempotencyKey(Exception):
    """Raised when the same Idempotency-Key is reused for a workspace."""

    def __init__(self, existing_job: Job) -> None:
        self.existing_job = existing_job
        super().__init__(f"Duplicate key; existing job_id={existing_job.job_id}")


class ConversationBusy(Exception):
    """Raised when a job is active or paused waiting for approval on the conversation."""

    def __init__(
        self,
        existing_job: Job | None = None,
        *,
        conversation_id: str | None = None,
        approval_id: str | None = None,
    ) -> None:
        self.existing_job = existing_job
        self.conversation_id = (
            existing_job.conversation_id if existing_job is not None else conversation_id or ""
        )
        self.approval_id = (
            approval_id
            if approval_id is not None
            else (existing_job.approval_id if existing_job is not None else None)
        )
        if existing_job is not None:
            message = (
                f"Conversation {existing_job.conversation_id} already has "
                f"a running job: {existing_job.job_id}"
            )
        else:
            message = (
                f"Conversation {self.conversation_id} is waiting for approval: "
                f"{self.approval_id or 'pending'}"
            )
        super().__init__(message)


class MessageService:
    """Stateful service managing job submission and background graph execution.

    Instantiated once per process (in the Container) and shared across requests.
    """

    def __init__(
        self,
        graph: CompiledStateGraph,
        event_bus: EventBus | None = None,
        tool_registry: ToolRegistryPort | None = None,
        jobs: JobRepository | None = None,
    ) -> None:
        self._graph = graph
        self._event_bus = event_bus if event_bus is not None else EventBus()
        self._tool_registry = tool_registry
        self._jobs: JobRepository = jobs if jobs is not None else InMemoryJobRepository()
        self._in_flight_jobs: dict[tuple[str, str], tuple[WorkspaceContext, Job]] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._tasks_by_job: dict[tuple[str, str], asyncio.Task[None]] = {}

    @property
    def event_bus(self) -> EventBus:
        return self._event_bus

    async def get_job(self, ctx: WorkspaceContext, job_id: str) -> Job | None:
        """Look up a job by workspace context and id."""
        return await self._jobs.get(ctx, job_id)

    async def _pending_checkpoint_approval(self, thread_config: RunnableConfig) -> str | None:
        """Return a pending ``approval_id`` if *thread_config* is paused at an approval gate."""
        if getattr(self._graph, "checkpointer", None) is None:
            return None
        aget_state = getattr(self._graph, "aget_state", None)
        if not inspect.iscoroutinefunction(aget_state):
            return None
        snapshot = await aget_state(thread_config)
        if snapshot is None:
            return None

        interrupts: list[Any] = list(
            _normalize_interrupt_items(getattr(snapshot, "interrupts", None))
        )
        for task in getattr(snapshot, "tasks", None) or ():
            interrupts.extend(_normalize_interrupt_items(getattr(task, "interrupts", None)))
        approval_id = _extract_approval_id_from_interrupts(interrupts, strict=False)
        if approval_id is not None:
            return approval_id

        next_nodes = getattr(snapshot, "next", None)
        values = getattr(snapshot, "values", None)
        if next_nodes and isinstance(values, Mapping):
            active_id = values.get("active_approval_id")
            if isinstance(active_id, str) and active_id.strip():
                cleaned_active_id = active_id.strip()
                for item in values.get("pending_approvals") or ():
                    if (
                        getattr(item, "approval_id", None) == cleaned_active_id
                        and getattr(item, "status", None) is ApprovalStatus.PENDING
                    ):
                        return cleaned_active_id
        return None

    async def submit_message(self, command: SubmitMessageCommand) -> Job:
        """Submit a new message for processing.

        Raises DuplicateIdempotencyKey if the key was already seen in this workspace.
        Raises ConversationBusy if a non-terminal or waiting_approval job exists,
        or if the thread is paused in ``waiting_approval`` on its persisted checkpoint.
        """
        run_config = command.agent_config.model_copy(deep=True)
        request_payload = (
            copy.deepcopy(dict(command.request))
            if command.request is not None
            else {
                "agent_id": command.agent_id,
                "channel": command.channel,
                "sender": command.sender.model_dump(mode="json") if command.sender else None,
                "content": command.content,
                "locale": command.locale,
                "agent_config": run_config.model_dump(mode="json"),
            }
        )
        request_payload.setdefault("locale", command.locale)
        if request_payload.get("sender") is None and command.sender is not None:
            request_payload["sender"] = command.sender.model_dump(mode="json")
        if not request_payload.get("agent_config"):
            request_payload["agent_config"] = run_config.model_dump(mode="json")

        # Only this turn's fields: a full AgentState would overwrite checkpointed
        # channels (plan, tool_calls, pending_approvals, ...) on turn 2+.
        effective_tools = (
            {
                sub_agent_id: sorted(tool_ids)
                for sub_agent_id, tool_ids in self._tool_registry.recompute(
                    run_config,
                    agent_id=command.agent_id,
                    audience=DEFAULT_AUDIENCE,
                ).items()
            }
            if self._tool_registry is not None
            else {}
        )
        turn_input = {
            "workspace_id": command.workspace.workspace_id,
            "agent_id": command.agent_id,
            "sub_agent_id": DEFAULT_SUB_AGENT_ID,
            "audience": DEFAULT_AUDIENCE,
            "channel": command.channel,
            "locale": command.locale,
            "conversation_id": command.conversation_id,
            "agent_config": run_config.model_copy(deep=True),
            "effective_tools": effective_tools,
            "messages": [HumanMessage(content=command.content)],
        }
        thread_config: RunnableConfig = {
            "configurable": {
                "thread_id": make_thread_id(command.workspace.workspace_id, command.conversation_id)
            }
        }

        paused_approval_id = await self._pending_checkpoint_approval(thread_config)
        if paused_approval_id is not None:
            paused_job = await self._jobs.find_by_approval_id(
                command.workspace, paused_approval_id
            )
            if paused_job is None or paused_job.status is not JobStatus.WAITING_APPROVAL:
                raise ConversationBusy(
                    conversation_id=command.conversation_id,
                    approval_id=paused_approval_id,
                )

        try:
            job, created = await self._jobs.create(
                command.workspace,
                job_type=JobType.INTERACTIVE,
                conversation_id=command.conversation_id,
                agent_id=command.agent_id,
                request=request_payload,
                idempotency_key=command.idempotency_key,
            )
        except ActiveJobExists as exc:
            active_job = await self._jobs.get(command.workspace, exc.job_id)
            if active_job is None:
                active_job = Job(
                    job_id=str(exc.job_id),
                    workspace_id=command.workspace.workspace_id,
                    agent_id=command.agent_id,
                    conversation_id=command.conversation_id,
                )
            raise ConversationBusy(active_job) from exc

        if not created:
            raise DuplicateIdempotencyKey(job)

        job_key = (job.workspace_id, job.job_id)
        try:
            thread_config["configurable"]["job_id"] = job.job_id

            # The background task gets its own context with the workspace bound.
            task_context = contextvars.copy_context()
            task_context.run(workspace_ctx_var.set, command.workspace)

            self._in_flight_jobs[job_key] = (command.workspace, job)
            task = asyncio.create_task(
                self._run_graph(job, turn_input, thread_config),
                name=f"job-{job.job_id}",
                context=task_context,
            )
            self._tasks.add(task)
            self._tasks_by_job[job_key] = task

            def _cleanup_task(
                done_task: asyncio.Task[None], key: tuple[str, str] = job_key
            ) -> None:
                self._tasks.discard(done_task)
                if self._tasks_by_job.get(key) is done_task:
                    self._tasks_by_job.pop(key, None)

            task.add_done_callback(_cleanup_task)
        except Exception:
            self._in_flight_jobs.pop(job_key, None)
            self._tasks_by_job.pop(job_key, None)
            try:
                await self._transition_job(
                    command.workspace, job, JobStatus.FAILED, error=ERROR_INTERNAL
                )
            except Exception:
                logger.exception("Failed to transition unstarted job %s to failed.", job.job_id)
            raise
        return job

    async def shutdown(self) -> None:
        """Cancel non-paused in-flight jobs and wait for them to finish (app shutdown)."""
        waiting_tasks = {
            self._tasks_by_job[key]
            for key, (_, job) in self._in_flight_jobs.items()
            if job.status is JobStatus.WAITING_APPROVAL and key in self._tasks_by_job
        }
        tasks_to_cancel = [task for task in self._tasks if task not in waiting_tasks]
        for task in tasks_to_cancel:
            task.cancel()
        if tasks_to_cancel:
            await asyncio.gather(*tasks_to_cancel, return_exceptions=True)

        for key, (ctx, job) in list(self._in_flight_jobs.items()):
            if job.status is JobStatus.WAITING_APPROVAL:
                continue
            self._in_flight_jobs.pop(key, None)
            self._tasks_by_job.pop(key, None)
            try:
                await self._transition_job(ctx, job, JobStatus.FAILED, error=ERROR_CANCELLED)
            except Exception:
                logger.exception(
                    "Failed to transition in-flight job %s during shutdown.", job.job_id
                )

    async def _transition_job(
        self,
        ctx: WorkspaceContext,
        job: Job,
        to: JobStatus,
        *,
        error: str | None = None,
        approval_id: str | None = None,
    ) -> bool:
        return await _transition_job_record(
            self._jobs,
            ctx,
            job,
            to,
            error=error,
            approval_id=approval_id,
        )

    def _publish(
        self,
        job: Job,
        event_type: EventType,
        data: dict[str, Any],
        sub_agent_id: str = DEFAULT_SUB_AGENT_ID,
    ) -> None:
        """Publish one event for this job without allowing bus errors to fail it."""
        _publish_event(self._event_bus, job, event_type, data, sub_agent_id)

    async def _run_graph(
        self,
        job: Job,
        turn_input: dict[str, Any],
        thread_config: RunnableConfig,
    ) -> None:
        """Background task that runs the LangGraph graph for one job."""
        ctx = WorkspaceContext(workspace_id=job.workspace_id)
        channel = str(turn_input.get("channel", ""))
        raw_sub_agent_id = turn_input.get("sub_agent_id")
        sub_agent_id = (
            raw_sub_agent_id.strip()
            if isinstance(raw_sub_agent_id, str) and raw_sub_agent_id.strip()
            else DEFAULT_SUB_AGENT_ID
        )
        job_key = (job.workspace_id, job.job_id)
        try:
            await run_graph_job(
                jobs=self._jobs,
                graph=self._graph,
                ctx=ctx,
                job=job,
                graph_input=turn_input,
                config=thread_config,
                event_bus=self._event_bus,
                channel=channel,
                sub_agent_id=sub_agent_id,
            )
        finally:
            self._in_flight_jobs.pop(job_key, None)
            self._tasks_by_job.pop(job_key, None)

    def _emit_node_updates(
        self,
        job: Job,
        channel: str,
        update: dict[str, Any],
        sub_agent_id: str,
        *,
        streamed: bool = False,
    ) -> bool:
        final_published = False
        trace_events, _ = _collect_update_trace_events(update)
        for trace_event in trace_events:
            final_published = (
                self._emit_trace_event(
                    job,
                    channel,
                    trace_event,
                    sub_agent_id,
                    streamed=streamed,
                )
                or final_published
            )
        return final_published

    def _emit_trace_event(
        self,
        job: Job,
        channel: str,
        trace_event: TraceEvent,
        sub_agent_id: str,
        *,
        streamed: bool = False,
    ) -> bool:
        return _emit_trace_event_to_bus(
            self._event_bus,
            job,
            channel,
            trace_event,
            sub_agent_id,
            streamed=streamed,
        )
