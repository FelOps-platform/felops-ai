"""Submit-message use case (§2.2, §7.1, §8.2 step 1).

Responsibilities:
  1. Check in-memory idempotency ledger for duplicate Idempotency-Key.
  2. Check no other job is currently running on the same conversation.
  3. Create a Job with status=QUEUED.
  4. Resolve AgentRef (V1: static customer_support, external).
  5. Build initial AgentState from the request.
  6. Spawn an asyncio background task that:
     a. Sets job status to RUNNING.
     b. Streams graph updates with the initial state and thread config.
     c. Sets job status to DONE on success, FAILED on exception.
  7. Return the Job (caller extracts job_id for the 202 response).

Future extension points (documented, not built):
  - Task 3.4: resume_job() function for approval decisions.
  - Task 3.5: replace in-memory dicts with Postgres-backed JobRepository.
  - Task 3.10: webhook call at step 6c.
  - Task 5.8: startup recovery scan of RUNNING jobs.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from felops.domain.agent import DEFAULT_AUDIENCE, DEFAULT_SUB_AGENT_ID
from felops.domain.events import EventType
from felops.domain.job import ActiveJobExists, Job, JobSender, JobStatus, JobType
from felops.domain.state import AgentConfig, TraceEvent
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


async def _extract_interrupt_approval_id(
    graph: CompiledStateGraph,
    config: RunnableConfig,
) -> tuple[bool, str | None]:
    """Inspect graph state after execution.

    Returns ``(interrupted, approval_id)``. Raises ``ValueError`` if interrupted
    without a dict payload containing a non-empty string ``"approval_id"``.
    """
    snapshot = await graph.aget_state(config)
    interrupts = getattr(snapshot, "interrupts", None)
    if not interrupts and getattr(snapshot, "tasks", None):
        interrupts = [item for task in snapshot.tasks for item in task.interrupts]
    if not interrupts:
        return False, None
    payload = interrupts[0].value
    if not isinstance(payload, dict):
        raise ValueError("interrupt payload must be a dict containing 'approval_id'")
    approval_id = payload.get("approval_id")
    if not isinstance(approval_id, str) or not approval_id.strip():
        raise ValueError("interrupt payload must contain a non-empty string 'approval_id'")
    return True, approval_id


# Interface for task 3.2: when approval_gate calls interrupt(payload),
# payload must be a dict containing the string key "approval_id".
# Task 3.2 must also call jobs.transition(ctx, job_id, WAITING_APPROVAL, approval_id=...)
# BEFORE emitting approval.required (reading job_id from config["configurable"]["job_id"]);
# the post-ainvoke transition below remains as an idempotent fallback (False is ignored).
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
) -> None:
    """Run one graph invocation and record the job outcome.

    ``graph_input`` is the initial state for interactive jobs and a
    ``Command(resume=...)`` for resume jobs (task 3.4 reuses this function).
    """
    try:
        if not await jobs.transition(ctx, job.job_id, JobStatus.RUNNING):
            logger.warning("job %s could not transition to running; skipping", job.job_id)
            return
        await graph.ainvoke(graph_input, config)
        interrupted, approval_id = await _extract_interrupt_approval_id(graph, config)
        if interrupted:
            await jobs.transition(
                ctx,
                job.job_id,
                JobStatus.WAITING_APPROVAL,
                approval_id=approval_id,
            )
        else:
            await jobs.transition(ctx, job.job_id, JobStatus.DONE)
    except Exception:
        logger.exception("job %s failed", job.job_id)
        await jobs.transition(
            ctx,
            job.job_id,
            JobStatus.FAILED,
            error=ERROR_INTERNAL,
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
    """Raised when a job is already running on the conversation."""

    def __init__(self, existing_job: Job) -> None:
        self.existing_job = existing_job
        super().__init__(
            f"Conversation {existing_job.conversation_id} already has "
            f"a running job: {existing_job.job_id}"
        )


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

    @property
    def event_bus(self) -> EventBus:
        return self._event_bus

    async def get_job(self, ctx: WorkspaceContext, job_id: str) -> Job | None:
        """Look up a job by workspace context and id."""
        return await self._jobs.get(ctx, job_id)

    async def submit_message(self, command: SubmitMessageCommand) -> Job:
        """Submit a new message for processing.

        Raises DuplicateIdempotencyKey if the key was already seen in this workspace.
        Raises ConversationBusy if a non-terminal job exists on the conversation.
        """
        run_config = command.agent_config.model_copy(deep=True)
        request_payload = (
            command.request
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

        try:
            # Mirror metadata used by in-process SSE event publishing and tests.
            job.locale = command.locale
            job.sender = command.sender
            job.agent_config = run_config
            thread_config["configurable"]["job_id"] = job.job_id

            # The background task gets its own context with the workspace bound.
            task_context = contextvars.copy_context()
            task_context.run(workspace_ctx_var.set, command.workspace)

            self._in_flight_jobs[(job.workspace_id, job.job_id)] = (command.workspace, job)
            task = asyncio.create_task(
                self._run_graph(job, turn_input, thread_config),
                name=f"job-{job.job_id}",
                context=task_context,
            )
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        except Exception:
            self._in_flight_jobs.pop((job.workspace_id, job.job_id), None)
            await self._transition_job(
                command.workspace, job, JobStatus.FAILED, error=ERROR_INTERNAL
            )
            raise
        return job

    async def shutdown(self) -> None:
        """Cancel in-flight jobs and wait for them to finish (app shutdown)."""
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for ctx, job in list(self._in_flight_jobs.values()):
            await self._transition_job(ctx, job, JobStatus.FAILED, error=ERROR_CANCELLED)
        self._in_flight_jobs.clear()

    async def _transition_job(
        self,
        ctx: WorkspaceContext,
        job: Job,
        to: JobStatus,
        *,
        error: str | None = None,
        approval_id: str | None = None,
    ) -> bool:
        updated = await self._jobs.transition(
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
                job.approval_id = approval_id
            job.updated_at = now
            if to in {JobStatus.DONE, JobStatus.FAILED}:
                job.finished_at = now
        return updated

    def _publish(
        self,
        job: Job,
        event_type: EventType,
        data: dict[str, Any],
        sub_agent_id: str = DEFAULT_SUB_AGENT_ID,
    ) -> None:
        """Publish one event for this job without allowing bus errors to fail it."""
        try:
            self._event_bus.publish(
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
        try:
            if not await self._transition_job(ctx, job, JobStatus.RUNNING):
                logger.warning("Job %s could not transition to running; skipping.", job.job_id)
                return
            streamed = False
            final_published = False
            async for mode, payload in self._graph.astream(
                turn_input,
                config=thread_config,
                stream_mode=["updates", "custom"],
            ):
                if mode == "updates":
                    final_published = (
                        self._emit_node_updates(
                            job,
                            channel,
                            payload,
                            sub_agent_id,
                            streamed=streamed,
                        )
                        or final_published
                    )
                elif mode == "custom":
                    if isinstance(payload, TraceEvent):
                        # Live node events (tool.*) take the same path as trace events.
                        final_published = (
                            self._emit_trace_event(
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
                        self._publish(
                            job,
                            EventType.MESSAGE_DELTA,
                            {"text": payload["text"]},
                            sub_agent_id,
                        )
                        streamed = True
            interrupted = False
            approval_id: str | None = None
            if inspect.iscoroutinefunction(getattr(self._graph, "aget_state", None)):
                interrupted, approval_id = await _extract_interrupt_approval_id(
                    self._graph, thread_config
                )
        except asyncio.CancelledError:
            await self._transition_job(ctx, job, JobStatus.FAILED, error=ERROR_CANCELLED)
            raise
        except Exception as exc:
            logger.exception(
                "Job %s failed (workspace=%s, conversation=%s).",
                job.job_id,
                job.workspace_id,
                job.conversation_id,
            )
            await self._transition_job(ctx, job, JobStatus.FAILED, error=ERROR_INTERNAL)
            self._publish(
                job,
                EventType.ERROR,
                {
                    "code": ERROR_INTERNAL,
                    "retryable": _is_retryable(exc),
                    "message": "Internal error",
                },
                sub_agent_id,
            )
        else:
            if interrupted:
                await self._transition_job(
                    ctx,
                    job,
                    JobStatus.WAITING_APPROVAL,
                    approval_id=approval_id,
                )
            else:
                await self._transition_job(ctx, job, JobStatus.DONE)
                if final_published:
                    self._publish(
                        job,
                        EventType.JOB_COMPLETED,
                        {"status": job.status.value},
                        sub_agent_id,
                    )
            logger.info("Job %s completed with status=%s.", job.job_id, job.status.value)
        finally:
            self._in_flight_jobs.pop((job.workspace_id, job.job_id), None)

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
        for node_output in update.values():
            if not isinstance(node_output, dict):
                continue
            for trace_event in node_output.get("execution_trace") or ():
                if not isinstance(trace_event, TraceEvent):
                    logger.warning("Malformed execution trace entry; skipping.")
                    continue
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
                    self._publish(
                        job,
                        EventType.MESSAGE_DELTA,
                        {"text": chunk},
                        sub_agent_id,
                    )

        self._publish(job, event_type, data, sub_agent_id)
        return event_type is EventType.MESSAGE_FINAL
