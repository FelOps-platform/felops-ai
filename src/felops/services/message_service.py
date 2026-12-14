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
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from felops.domain.agent import DEFAULT_AUDIENCE, DEFAULT_SUB_AGENT_ID
from felops.domain.events import EventType
from felops.domain.job import Job, JobSender, JobStatus, JobType
from felops.domain.state import AgentConfig, ApprovalStatus, TraceEvent
from felops.domain.workspace import WorkspaceContext, make_thread_id, workspace_ctx_var
from felops.ports.tools import ToolRegistryPort
from felops.services.event_bus import EventBus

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


def _extract_interrupt_approval_id(interrupts: Any) -> str | None:
    if isinstance(interrupts, Mapping):
        items: Sequence[Any] = (interrupts,)
    elif isinstance(interrupts, Sequence) and not isinstance(interrupts, (str, bytes)):
        items = interrupts
    else:
        items = (interrupts,)
    for item in items:
        value = getattr(item, "value", item)
        if isinstance(value, Mapping):
            raw_id = value.get("approval_id")
            if isinstance(raw_id, str) and raw_id.strip():
                return raw_id.strip()
    return None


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
    """Stateful service managing job submission and the idempotency ledger.

    Instantiated once per process (in the Container) and shared across requests.

    Attributes:
        _idempotency_ledger: (workspace_id, idempotency_key) → Job. In-memory for P1.
        _active_jobs:        (workspace_id, conversation_id) → Job for non-terminal
                             jobs only (one-job-per-conversation).
        _jobs:               (workspace_id, job_id) → Job for status lookup (task 3.5).
        _tasks:              Strong refs to running background tasks.
    """

    def __init__(
        self,
        graph: CompiledStateGraph,
        event_bus: EventBus | None = None,
        tool_registry: ToolRegistryPort | None = None,
    ) -> None:
        self._graph = graph
        self._event_bus = event_bus if event_bus is not None else EventBus()
        self._tool_registry = tool_registry
        self._idempotency_ledger: dict[tuple[str, str], Job] = {}
        self._active_jobs: dict[tuple[str, str], Job] = {}
        self._jobs: dict[tuple[str, str], Job] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def event_bus(self) -> EventBus:
        return self._event_bus

    def get_job(self, workspace_id: str, job_id: str) -> Job | None:
        """Look up a job by workspace and id. Used by GET /jobs/{id} (task 3.5)."""
        return self._jobs.get((workspace_id, job_id))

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

        interrupts: list[Any] = list(getattr(snapshot, "interrupts", None) or ())
        for task in getattr(snapshot, "tasks", None) or ():
            interrupts.extend(getattr(task, "interrupts", None) or ())
        approval_id = _extract_interrupt_approval_id(interrupts)
        if approval_id is not None:
            return approval_id

        next_nodes = getattr(snapshot, "next", None)
        values = getattr(snapshot, "values", None)
        if next_nodes and isinstance(values, Mapping):
            active_id = values.get("active_approval_id")
            if isinstance(active_id, str) and active_id.strip():
                for item in values.get("pending_approvals") or ():
                    if (
                        getattr(item, "approval_id", None) == active_id
                        and getattr(item, "status", None) is ApprovalStatus.PENDING
                    ):
                        return active_id
        return None

    async def submit_message(self, command: SubmitMessageCommand) -> Job:
        """Submit a new message for processing.

        Raises DuplicateIdempotencyKey if the key was already seen in this workspace.
        Raises ConversationBusy if a non-terminal job exists or the thread is paused in
        ``waiting_approval`` on its persisted checkpoint.
        """
        # 1. Idempotency check
        ledger_key = (command.workspace.workspace_id, command.idempotency_key)
        existing = self._idempotency_ledger.get(ledger_key)
        if existing is not None:
            raise DuplicateIdempotencyKey(existing)

        # 2. One-job-per-conversation check (in-memory slot + persisted checkpoint guard)
        conv_key = (command.workspace.workspace_id, command.conversation_id)
        active = self._active_jobs.get(conv_key)
        if active is not None:
            raise ConversationBusy(active)

        thread_config: RunnableConfig = {
            "configurable": {
                "thread_id": make_thread_id(command.workspace.workspace_id, command.conversation_id)
            }
        }
        paused_approval_id = await self._pending_checkpoint_approval(thread_config)
        if paused_approval_id is not None:
            raise ConversationBusy(
                conversation_id=command.conversation_id,
                approval_id=paused_approval_id,
            )

        # Re-check in-memory guards after awaiting checkpointer state to prevent races.
        existing = self._idempotency_ledger.get(ledger_key)
        if existing is not None:
            raise DuplicateIdempotencyKey(existing)
        active = self._active_jobs.get(conv_key)
        if active is not None:
            raise ConversationBusy(active)

        # 3. Build everything that can fail BEFORE touching any shared state.
        #    Deep-copy agent_config onto both Job and turn_input so caller mutations
        #    never alter the run's isolated snapshot (§2.2, §4.3).
        run_config = command.agent_config.model_copy(deep=True)
        job = Job(
            job_type=JobType.INTERACTIVE,
            workspace_id=command.workspace.workspace_id,
            agent_id=command.agent_id,
            conversation_id=command.conversation_id,
            idempotency_key=command.idempotency_key,
            locale=command.locale,
            sender=command.sender,
            agent_config=run_config,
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
        # The background task gets its own context with the workspace bound.
        task_context = contextvars.copy_context()
        task_context.run(workspace_ctx_var.set, command.workspace)

        # 4. Register and spawn. Nothing below can raise, so a registered job
        #    always gets a task that will release its slot.
        self._idempotency_ledger[ledger_key] = job
        self._active_jobs[conv_key] = job
        self._jobs[(job.workspace_id, job.job_id)] = job
        task = asyncio.create_task(
            self._run_graph(job, turn_input, thread_config),
            name=f"job-{job.job_id}",
            context=task_context,
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    async def shutdown(self) -> None:
        """Cancel in-flight jobs and wait for them to finish (app shutdown)."""
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for job in list(self._active_jobs.values()):
            if job.status is JobStatus.WAITING_APPROVAL:
                continue
            self._finish(job, JobStatus.FAILED, ERROR_CANCELLED)

    def _finish(self, job: Job, status: JobStatus, error: str | None = None) -> None:
        """Move a job to a terminal state and free its conversation slot."""
        job.status = status
        job.error = error
        job.finished_at = datetime.now(timezone.utc)
        conv_key = (job.workspace_id, job.conversation_id)
        if self._active_jobs.get(conv_key) is job:
            del self._active_jobs[conv_key]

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
        """Background task that runs the LangGraph graph for one job.

        On approval interrupt, sets ``WAITING_APPROVAL`` immediately and returns
        without calling ``_finish`` so the conversation slot stays locked until
        Task 3.4 ``resume_job()`` resumes or expires the run.

        Future extension points:
          - Task 3.10: call webhook sender for job.completed here.
        """
        job.status = JobStatus.RUNNING
        channel = str(turn_input.get("channel", ""))
        raw_sub_agent_id = turn_input.get("sub_agent_id")
        sub_agent_id = (
            raw_sub_agent_id.strip()
            if isinstance(raw_sub_agent_id, str) and raw_sub_agent_id.strip()
            else DEFAULT_SUB_AGENT_ID
        )
        try:
            streamed = False
            final_published = False
            paused_approval_id: str | None = None
            async for mode, payload in self._graph.astream(
                turn_input,
                config=thread_config,
                stream_mode=["updates", "custom"],
            ):
                if mode == "updates":
                    if isinstance(payload, dict) and payload.get("__interrupt__"):
                        approval_id = _extract_interrupt_approval_id(payload["__interrupt__"])
                        if approval_id is not None:
                            paused_approval_id = approval_id
                            job.status = JobStatus.WAITING_APPROVAL
                            job.approval_id = approval_id
                        else:
                            logger.warning(
                                "Job %s hit non-approval interrupt "
                                "(workspace=%s, conversation=%s).",
                                job.job_id,
                                job.workspace_id,
                                job.conversation_id,
                            )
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
        except asyncio.CancelledError:
            if paused_approval_id is None:
                self._finish(job, JobStatus.FAILED, ERROR_CANCELLED)
            raise
        except Exception as exc:
            logger.exception(
                "Job %s failed (workspace=%s, conversation=%s).",
                job.job_id,
                job.workspace_id,
                job.conversation_id,
            )
            self._finish(job, JobStatus.FAILED, ERROR_INTERNAL)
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
            if paused_approval_id is not None:
                job.status = JobStatus.WAITING_APPROVAL
                job.approval_id = paused_approval_id
                logger.info(
                    "Job %s paused waiting for approval %s (workspace=%s, conversation=%s).",
                    job.job_id,
                    job.approval_id,
                    job.workspace_id,
                    job.conversation_id,
                )
                return
            if job.status is JobStatus.RUNNING:
                self._finish(job, JobStatus.DONE)
            if job.status is JobStatus.DONE and final_published:
                self._publish(
                    job,
                    EventType.JOB_COMPLETED,
                    {"status": job.status.value},
                    sub_agent_id,
                )
            logger.info("Job %s completed successfully.", job.job_id)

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
        for node_name, node_output in update.items():
            if node_name == "__interrupt__" or not isinstance(node_output, dict):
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
