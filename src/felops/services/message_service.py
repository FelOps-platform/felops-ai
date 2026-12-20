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
        emitting ``approval.required`` / holding reply and delivering the ``approval.required``
        webhook, leaving the job paused.
     d. On clean completion, sets job status to ``DONE`` and emits ``job.completed``
        (SSE + webhook).
     e. On exception or non-paused cancellation, sets job status to ``FAILED`` and sends the
        ``job.completed`` failure webhook.
  7. Return the ``Job`` (caller extracts ``job_id`` for the 202 response).

Future extension points (documented, not built):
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
from langgraph.types import Command

from felops.domain.agent import DEFAULT_AUDIENCE, DEFAULT_SUB_AGENT_ID
from felops.domain.conversation import SILENT_CONVERSATION_MODES, MessageRole
from felops.domain.events import EventEnvelope, EventType
from felops.domain.job import ActiveJobExists, Job, JobSender, JobStatus, JobType
from felops.domain.state import AgentConfig, ApprovalStatus, TraceEvent
from felops.domain.workspace import WorkspaceContext, make_thread_id, workspace_ctx_var
from felops.ports.conversations import ConversationManagerPort
from felops.ports.events import EventSender
from felops.ports.jobs import JobRepository
from felops.ports.tools import ToolRegistryPort
from felops.services.event_bus import EventBus
from felops.services.jobs import InMemoryJobRepository

logger = logging.getLogger(__name__)

# Sanitized values stored in Job.error. Never store str(exc): it can leak secrets.
ERROR_INTERNAL = "internal_error"
ERROR_CANCELLED = "cancelled"
_CANCELLATION_WEBHOOK_TIMEOUT_SECONDS = 1.5
_SILENT_MODE_CHECK_INTERVAL_SECONDS = 0.25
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
) -> EventEnvelope | None:
    """Publish one event for ``job`` without allowing bus errors to fail it."""
    if event_bus is None:
        return None
    try:
        return event_bus.publish(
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
        return None


def _fallback_envelope(
    job: Job,
    event_type: EventType,
    data: dict[str, Any],
    sub_agent_id: str = DEFAULT_SUB_AGENT_ID,
    event_bus: EventBus | None = None,
) -> EventEnvelope:
    seq = 0
    if event_bus is not None and job.conversation_id.strip():
        try:
            seq = event_bus.next_seq(job.workspace_id, job.conversation_id)
        except Exception:
            pass
    return EventEnvelope(
        seq=seq,
        type=event_type,
        workspace_id=job.workspace_id,
        agent_id=job.agent_id,
        sub_agent_id=sub_agent_id,
        conversation_id=job.conversation_id,
        job_id=job.job_id,
        data=data,
    )


async def _send_webhook(
    event_sender: EventSender | None,
    envelope: EventEnvelope,
) -> bool:
    """Send one webhook fail-soft; never let sender errors fail the job."""
    if event_sender is None:
        return False
    try:
        result = await event_sender.send(envelope)
        return True if result is None else bool(result)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning(
            "Webhook send failed for event %s (type=%s, error=%s).",
            envelope.event_id,
            envelope.type.value,
            type(exc).__name__,
        )
        return False


def _emit_trace_event_to_bus(
    event_bus: EventBus | None,
    job: Job,
    channel: str,
    trace_event: TraceEvent,
    sub_agent_id: str,
    *,
    streamed: bool = False,
    captured: list[EventEnvelope] | None = None,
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

    envelope = _publish_event(event_bus, job, event_type, data, sub_agent_id)
    if captured is not None and envelope is not None:
        captured.append(envelope)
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
# - Task 3.10: the paused waiting_approval job is finalized silently to DONE by
#   MessageService.resume_approval(); avoid emitting a duplicate job.completed webhook
#   for it (the resume job emits its own completion).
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
    event_sender: EventSender | None = None,
    conversation_manager: ConversationManagerPort | None = None,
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
    pending_approval_webhook: EventEnvelope | None = None
    pending_terminal_webhook: EventEnvelope | None = None
    live_silent_mode = False
    last_silent_check_at: float | None = None

    async def _is_live_silent_mode(*, force: bool = False) -> bool:
        nonlocal live_silent_mode, last_silent_check_at
        if conversation_manager is None or not job.conversation_id.strip():
            return False
        now = asyncio.get_running_loop().time()
        if (
            not force
            and last_silent_check_at is not None
            and (now - last_silent_check_at) < _SILENT_MODE_CHECK_INTERVAL_SECONDS
        ):
            return live_silent_mode
        try:
            thread = await conversation_manager.get_thread(ctx, job.conversation_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Conversation mode check failed for job %s (error=%s).",
                job.job_id,
                type(exc).__name__,
            )
            return live_silent_mode
        last_silent_check_at = now
        live_silent_mode = (
            thread is not None and thread.mode in SILENT_CONVERSATION_MODES
        )
        return live_silent_mode

    async def _record_trace_side_effects(trace_event: TraceEvent) -> bool:
        nonlocal live_silent_mode, last_silent_check_at
        if conversation_manager is None or not job.conversation_id.strip():
            return False
        if trace_event.event_type == EventType.HANDOFF_REQUESTED.value:
            try:
                thread, _changed = await conversation_manager.request_assistance(
                    ctx,
                    job.conversation_id,
                    actor="system",
                    agent_id=job.agent_id,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Conversation request_assistance failed for job %s (error=%s).",
                    job.job_id,
                    type(exc).__name__,
                )
                return await _is_live_silent_mode(force=True)
            last_silent_check_at = asyncio.get_running_loop().time()
            live_silent_mode = thread.mode in SILENT_CONVERSATION_MODES
            return live_silent_mode
        if trace_event.event_type == EventType.MESSAGE_FINAL.value:
            if await _is_live_silent_mode(force=True):
                return True
            text = trace_event.data.get("text")
            if not isinstance(text, str):
                return False
            raw_msg_id = trace_event.data.get("message_id")
            message_id = (
                raw_msg_id.strip()
                if isinstance(raw_msg_id, str) and raw_msg_id.strip()
                else None
            )
            try:
                await conversation_manager.append(
                    ctx,
                    job.conversation_id,
                    role=MessageRole.ASSISTANT,
                    content=text,
                    message_id=message_id,
                    job_id=job.job_id,
                    channel=channel,
                    locale=job.locale,
                    agent_id=job.agent_id,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Conversation assistant append failed for job %s (error=%s).",
                    job.job_id,
                    type(exc).__name__,
                )
            return False
        if trace_event.event_type == EventType.MESSAGE_DELTA.value:
            return await _is_live_silent_mode()
        return False

    async def _flush_buffered() -> None:
        nonlocal final_published, pending_approval_webhook
        while buffered_approval_events:
            trace_event = buffered_approval_events[0]
            suppressed = await _record_trace_side_effects(trace_event)
            buffered_approval_events.pop(0)
            if suppressed:
                continue
            captured: list[EventEnvelope] = []
            final_published = (
                _emit_trace_event_to_bus(
                    event_bus,
                    job,
                    channel,
                    trace_event,
                    sub_agent_id,
                    streamed=streamed,
                    captured=captured,
                )
                or final_published
            )
            if (
                pending_approval_webhook is None
                and trace_event.event_type == EventType.APPROVAL_REQUIRED.value
            ):
                pending_approval_webhook = (
                    captured[0]
                    if captured
                    else _fallback_envelope(
                        job,
                        EventType.APPROVAL_REQUIRED,
                        dict(trace_event.data),
                        sub_agent_id,
                        event_bus=event_bus,
                    )
                )
        if pending_approval_webhook is not None:
            await _send_webhook(event_sender, pending_approval_webhook)
            pending_approval_webhook = None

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
        await _flush_buffered()

    try:
        if not await _transition_job_record(jobs, ctx, job, JobStatus.RUNNING):
            logger.warning("Job %s could not transition to running; skipping.", job.job_id)
            return

        if (
            conversation_manager is not None
            and isinstance(graph_input, dict)
            and job.conversation_id.strip()
        ):
            try:
                thread = await conversation_manager.get_thread(ctx, job.conversation_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Conversation mode refresh failed for job %s (error=%s).",
                    job.job_id,
                    type(exc).__name__,
                )
            else:
                if thread is not None:
                    graph_input["conversation_mode"] = thread.mode.value
                    graph_input["sub_agent_id"] = thread.active_sub_agent_id
                    sub_agent_id = thread.active_sub_agent_id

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
                        if await _record_trace_side_effects(trace_event):
                            continue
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
                    if not await _record_trace_side_effects(payload):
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
                    if not await _is_live_silent_mode():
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
            await _flush_buffered()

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
        if transitioned:
            completion_data = {"status": job.status.value}
            if final_published:
                envelope = _publish_event(
                    event_bus,
                    job,
                    EventType.JOB_COMPLETED,
                    completion_data,
                    sub_agent_id,
                )
            else:
                envelope = None
            pending_terminal_webhook = envelope or _fallback_envelope(
                job,
                EventType.JOB_COMPLETED,
                completion_data,
                sub_agent_id,
                event_bus=event_bus,
            )
            await _send_webhook(event_sender, pending_terminal_webhook)
            pending_terminal_webhook = None
        logger.info("Job %s completed with status=%s.", job.job_id, job.status.value)
    except asyncio.CancelledError:
        if (
            job.status in {JobStatus.DONE, JobStatus.FAILED}
            and pending_terminal_webhook is not None
        ):
            try:
                await asyncio.wait_for(
                    _send_webhook(event_sender, pending_terminal_webhook),
                    timeout=_CANCELLATION_WEBHOOK_TIMEOUT_SECONDS,
                )
                pending_terminal_webhook = None
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "Cancellation completion webhook for job %s failed.", job.job_id
                )
            raise
        target_approval_id = paused_approval_id or pending_approval_id
        if target_approval_id is None and job.status is not JobStatus.WAITING_APPROVAL:
            try:
                interrupted, fallback_approval_id = await asyncio.shield(
                    _extract_interrupt_approval_id(graph, config)
                )
            except Exception:
                logger.exception(
                    "Failed to inspect interrupt state during cancellation of job %s.",
                    job.job_id,
                )
            else:
                if interrupted and fallback_approval_id is not None:
                    target_approval_id = fallback_approval_id
        if target_approval_id is not None or job.status is JobStatus.WAITING_APPROVAL:
            if target_approval_id is not None and job.status is not JobStatus.WAITING_APPROVAL:
                try:
                    updated = await asyncio.shield(
                        _transition_job_record(
                            jobs,
                            ctx,
                            job,
                            JobStatus.WAITING_APPROVAL,
                            approval_id=target_approval_id,
                        )
                    )
                    if not updated and job.status is not JobStatus.WAITING_APPROVAL:
                        stored = await asyncio.shield(jobs.get(ctx, job.job_id))
                        if stored is not None and stored.status is JobStatus.WAITING_APPROVAL:
                            job.status = stored.status
                            job.approval_id = stored.approval_id
                            job.updated_at = stored.updated_at
                except Exception:
                    logger.exception(
                        "Failed to persist waiting_approval during cancellation of job %s.",
                        job.job_id,
                    )
            if job.status is JobStatus.WAITING_APPROVAL and buffered_approval_events:
                try:
                    await asyncio.wait_for(
                        _flush_buffered(),
                        timeout=_CANCELLATION_WEBHOOK_TIMEOUT_SECONDS,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning(
                        "Cancellation approval webhook for job %s failed.", job.job_id
                    )
            elif (
                job.status is JobStatus.WAITING_APPROVAL
                and pending_approval_webhook is not None
            ):
                try:
                    await asyncio.wait_for(
                        _send_webhook(event_sender, pending_approval_webhook),
                        timeout=_CANCELLATION_WEBHOOK_TIMEOUT_SECONDS,
                    )
                    pending_approval_webhook = None
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning(
                        "Cancellation approval webhook for job %s failed.", job.job_id
                    )
            raise
        cancelled_transitioned = False
        try:
            cancelled_transitioned = await asyncio.shield(
                _transition_job_record(jobs, ctx, job, JobStatus.FAILED, error=ERROR_CANCELLED)
            )
        except Exception:
            logger.exception("Failed to transition cancelled job %s to failed.", job.job_id)
        if cancelled_transitioned:
            try:
                await asyncio.wait_for(
                    _send_webhook(
                        event_sender,
                        _fallback_envelope(
                            job,
                            EventType.JOB_COMPLETED,
                            {"status": JobStatus.FAILED.value, "error": ERROR_CANCELLED},
                            sub_agent_id,
                            event_bus=event_bus,
                        ),
                    ),
                    timeout=_CANCELLATION_WEBHOOK_TIMEOUT_SECONDS,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Cancellation webhook for job %s failed.", job.job_id)
        raise
    except Exception as exc:
        logger.exception(
            "Job %s failed (workspace=%s, conversation=%s).",
            job.job_id,
            job.workspace_id,
            job.conversation_id,
        )
        if paused_approval_id is None and job.status is not JobStatus.WAITING_APPROVAL:
            failed_transitioned = False
            try:
                failed_transitioned = await _transition_job_record(
                    jobs, ctx, job, JobStatus.FAILED, error=ERROR_INTERNAL
                )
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
            if failed_transitioned:
                pending_terminal_webhook = _fallback_envelope(
                    job,
                    EventType.JOB_COMPLETED,
                    {"status": JobStatus.FAILED.value, "error": ERROR_INTERNAL},
                    sub_agent_id,
                    event_bus=event_bus,
                )
                try:
                    await _send_webhook(event_sender, pending_terminal_webhook)
                    pending_terminal_webhook = None
                except asyncio.CancelledError:
                    try:
                        await asyncio.wait_for(
                            _send_webhook(event_sender, pending_terminal_webhook),
                            timeout=_CANCELLATION_WEBHOOK_TIMEOUT_SECONDS,
                        )
                        pending_terminal_webhook = None
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.warning(
                            "Cancellation completion webhook for job %s failed.",
                            job.job_id,
                        )
                    raise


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


@dataclass(frozen=True)
class ResumeApprovalCommand:
    """All inputs needed to deliver an approval decision and resume its run."""

    workspace: WorkspaceContext
    approval_id: str
    decision: str
    approver_id: str
    agent_config: AgentConfig
    note: str | None = None


class ApprovalNotFound(Exception):
    """Raised when no resumable pending approval matches the workspace and approval id."""

    def __init__(self, approval_id: str) -> None:
        self.approval_id = approval_id
        super().__init__(f"Approval not found or not pending: {approval_id}")


class ApprovalResumeBusy(Exception):
    """Raised when another active job blocks creating the resume job."""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        super().__init__(f"Conversation already has an active job: {job_id}")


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
        event_sender: EventSender | None = None,
        conversation_manager: ConversationManagerPort | None = None,
    ) -> None:
        self._graph = graph
        self._event_bus = event_bus if event_bus is not None else EventBus()
        self._tool_registry = tool_registry
        self._jobs: JobRepository = jobs if jobs is not None else InMemoryJobRepository()
        self._event_sender = event_sender
        self._conversation_manager = conversation_manager
        self._in_flight_jobs: dict[tuple[str, str], tuple[WorkspaceContext, Job]] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._tasks_by_job: dict[tuple[str, str], asyncio.Task[None]] = {}

    @property
    def event_bus(self) -> EventBus:
        return self._event_bus

    async def get_job(self, ctx: WorkspaceContext, job_id: str) -> Job | None:
        """Look up a job by workspace context and id."""
        return await self._jobs.get(ctx, job_id)

    async def _checkpoint_pause_state(
        self, thread_config: RunnableConfig
    ) -> tuple[str | None, Mapping[str, Any]]:
        """Return ``(pending_approval_id, snapshot_values)`` for *thread_config*."""
        if getattr(self._graph, "checkpointer", None) is None:
            return (None, {})
        aget_state = getattr(self._graph, "aget_state", None)
        if not inspect.iscoroutinefunction(aget_state):
            return (None, {})
        snapshot = await aget_state(thread_config)
        if snapshot is None:
            return (None, {})
        values = getattr(snapshot, "values", None)
        values_map: Mapping[str, Any] = values if isinstance(values, Mapping) else {}

        interrupts: list[Any] = list(
            _normalize_interrupt_items(getattr(snapshot, "interrupts", None))
        )
        for task in getattr(snapshot, "tasks", None) or ():
            interrupts.extend(_normalize_interrupt_items(getattr(task, "interrupts", None)))
        approval_id = _extract_approval_id_from_interrupts(interrupts, strict=False)
        if approval_id is not None:
            return (approval_id, values_map)

        next_nodes = getattr(snapshot, "next", None)
        if next_nodes and isinstance(values, Mapping):
            active_id = values.get("active_approval_id")
            if isinstance(active_id, str) and active_id.strip():
                cleaned_active_id = active_id.strip()
                for item in values.get("pending_approvals") or ():
                    if (
                        getattr(item, "approval_id", None) == cleaned_active_id
                        and getattr(item, "status", None) is ApprovalStatus.PENDING
                    ):
                        return (cleaned_active_id, values_map)
        return (None, values_map)

    async def _pending_checkpoint_approval(self, thread_config: RunnableConfig) -> str | None:
        """Return a pending ``approval_id`` if *thread_config* is paused at an approval gate."""
        approval_id, _ = await self._checkpoint_pause_state(thread_config)
        return approval_id

    @staticmethod
    def _request_field(job: Job, key: str) -> str | None:
        """Read a non-blank string field from a persisted job request snapshot."""
        request = job.request if isinstance(job.request, Mapping) else {}
        value = request.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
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
            active_resume = await self._jobs.find_active_resume_by_approval_id(
                command.workspace, command.conversation_id, paused_approval_id
            )
            if active_resume is not None:
                raise ConversationBusy(active_resume)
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
        task: asyncio.Task[None] | None = None
        try:
            if self._conversation_manager is not None:
                await self._conversation_manager.append(
                    command.workspace,
                    command.conversation_id,
                    role=MessageRole.USER,
                    content=command.content,
                    sender_id=command.sender.id if command.sender else None,
                    sender_name=command.sender.name if command.sender else None,
                    job_id=job.job_id,
                    channel=command.channel,
                    locale=command.locale,
                    agent_id=command.agent_id,
                )
                thread = await self._conversation_manager.get_thread(
                    command.workspace,
                    command.conversation_id,
                )
                if thread is None:
                    thread = await self._conversation_manager.get_or_create_thread(
                        command.workspace,
                        command.conversation_id,
                        agent_id=command.agent_id,
                    )
                turn_input["conversation_mode"] = thread.mode.value
                turn_input["sub_agent_id"] = thread.active_sub_agent_id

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
        except BaseException as exc:
            abort_error = (
                ERROR_CANCELLED
                if isinstance(exc, asyncio.CancelledError)
                else ERROR_INTERNAL
            )
            self._in_flight_jobs.pop(job_key, None)
            self._tasks_by_job.pop(job_key, None)
            if task is not None:
                self._tasks.discard(task)
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await self._fail_unstarted_job(command.workspace, job, error=abort_error)
            raise
        return job

    async def resume_approval(self, command: ResumeApprovalCommand) -> Job:
        """Deliver an approval decision, spawn the resume run, and finalize the pause.

        A paused job that is already terminal is still retryable while its
        checkpoint shows the approval pending (for example after an earlier
        resume failed before consuming the interrupt). Raises ApprovalNotFound
        when the approval is unknown, belongs to another workspace, was already
        decided, or its checkpoint no longer shows it pending. Raises
        ApprovalResumeBusy when another active job is already running on the
        conversation.
        """
        approval_id = command.approval_id.strip()
        if not approval_id:
            raise ApprovalNotFound(command.approval_id)

        paused_job = await self._jobs.find_by_approval_id(command.workspace, approval_id)
        if paused_job is None:
            raise ApprovalNotFound(approval_id)
        if paused_job.status is not JobStatus.WAITING_APPROVAL:
            active_resume = await self._jobs.find_active_resume_by_approval_id(
                command.workspace, paused_job.conversation_id, approval_id
            )
            if active_resume is not None:
                raise ApprovalResumeBusy(active_resume.job_id)

        thread_config: RunnableConfig = {
            "configurable": {
                "thread_id": make_thread_id(
                    command.workspace.workspace_id, paused_job.conversation_id
                )
            }
        }
        snapshot_approval_id, snapshot_values = await self._checkpoint_pause_state(thread_config)
        if snapshot_approval_id != approval_id:
            raise ApprovalNotFound(approval_id)

        raw_channel = snapshot_values.get("channel")
        if isinstance(raw_channel, str) and raw_channel.strip():
            channel = raw_channel.strip()
        else:
            channel = self._request_field(paused_job, "channel") or ""
        raw_sub_agent_id = snapshot_values.get("sub_agent_id")
        if isinstance(raw_sub_agent_id, str) and raw_sub_agent_id.strip():
            sub_agent_id = raw_sub_agent_id.strip()
        else:
            sub_agent_id = (
                self._request_field(paused_job, "sub_agent_id") or DEFAULT_SUB_AGENT_ID
            )

        run_config = command.agent_config.model_copy(deep=True)
        config_json = run_config.model_dump(mode="json")
        resume_payload: dict[str, Any] = {
            "approval_id": approval_id,
            "decision": command.decision,
            "approver_id": command.approver_id,
            "agent_config": config_json,
        }
        if command.note is not None:
            resume_payload["note"] = command.note

        request_payload: dict[str, Any] = {
            "approval_id": approval_id,
            "paused_job_id": paused_job.job_id,
            "decision": command.decision,
            "approver_id": command.approver_id,
            "note": command.note,
            "agent_config": config_json,
            "locale": paused_job.locale,
            "sender": (
                paused_job.sender.model_dump(mode="json")
                if paused_job.sender is not None
                else None
            ),
        }
        if channel:
            request_payload["channel"] = channel
        if sub_agent_id:
            request_payload["sub_agent_id"] = sub_agent_id

        try:
            job, created = await self._jobs.create(
                command.workspace,
                job_type=JobType.RESUME,
                conversation_id=paused_job.conversation_id,
                agent_id=paused_job.agent_id,
                request=request_payload,
                idempotency_key=None,
            )
        except ActiveJobExists as exc:
            raise ApprovalResumeBusy(str(exc.job_id)) from exc
        if not created:
            raise ApprovalResumeBusy(job.job_id)

        job_key = (job.workspace_id, job.job_id)
        start_event = asyncio.Event()
        abort_error_ref = [ERROR_CANCELLED]
        task: asyncio.Task[None] | None = None
        try:
            # Re-check after create so a concurrent resume that completed between
            # the initial check and this insert cannot spawn a second run.
            refreshed_approval_id, _ = await self._checkpoint_pause_state(thread_config)
            if refreshed_approval_id != approval_id:
                raise ApprovalNotFound(approval_id)
            thread_config["configurable"]["job_id"] = job.job_id
            task_context = contextvars.copy_context()
            task_context.run(workspace_ctx_var.set, command.workspace)

            self._in_flight_jobs[job_key] = (command.workspace, job)
            task = asyncio.create_task(
                self._run_resume_graph(
                    job,
                    resume_payload,
                    thread_config,
                    channel,
                    sub_agent_id,
                    start_event,
                    abort_error_ref=abort_error_ref,
                ),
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
        except BaseException as exc:
            abort_error = (
                ERROR_CANCELLED
                if isinstance(exc, (asyncio.CancelledError, ApprovalNotFound))
                else ERROR_INTERNAL
            )
            abort_error_ref[0] = abort_error
            self._in_flight_jobs.pop(job_key, None)
            self._tasks_by_job.pop(job_key, None)
            if task is not None:
                self._tasks.discard(task)
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await self._fail_unstarted_job(command.workspace, job, error=abort_error)
            raise

        assert task is not None
        try:
            if paused_job.status is JobStatus.WAITING_APPROVAL:
                finalized = await self._transition_job(
                    command.workspace, paused_job, JobStatus.DONE
                )
                if not finalized:
                    raise ApprovalNotFound(approval_id)
            if self._conversation_manager is not None and paused_job.conversation_id.strip():
                await self._conversation_manager.bind_job(
                    command.workspace,
                    paused_job.conversation_id,
                    job.job_id,
                    agent_id=paused_job.agent_id,
                )
        except BaseException as exc:
            abort_error = (
                ERROR_CANCELLED
                if isinstance(exc, (asyncio.CancelledError, ApprovalNotFound))
                else ERROR_INTERNAL
            )
            abort_error_ref[0] = abort_error
            self._in_flight_jobs.pop(job_key, None)
            self._tasks_by_job.pop(job_key, None)
            self._tasks.discard(task)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await self._fail_unstarted_job(command.workspace, job, error=abort_error)
            raise
        start_event.set()
        return job

    async def _fail_unstarted_job(
        self,
        ctx: WorkspaceContext,
        job: Job,
        *,
        error: str,
    ) -> None:
        """Mark an unstarted resume job failed without a completion webhook.

        Pre-202 resume setup aborts intentionally emit no ``job.completed``
        webhook because the resume ``job_id`` was not returned to the Backend.
        """
        try:
            await asyncio.shield(
                self._transition_job(ctx, job, JobStatus.FAILED, error=error)
            )
        except Exception:
            logger.exception(
                "Failed to transition unstarted job %s to failed.", job.job_id
            )

    async def shutdown(self, *, resume_grace_seconds: float = 10.0) -> None:
        """Cancel non-paused in-flight jobs while allowing started resume jobs a grace period."""
        waiting_tasks = {
            self._tasks_by_job[key]
            for key, (_, job) in self._in_flight_jobs.items()
            if job.status is JobStatus.WAITING_APPROVAL and key in self._tasks_by_job
        }
        running_resume_tasks = {
            self._tasks_by_job[key]
            for key, (_, job) in self._in_flight_jobs.items()
            if (
                job.job_type is JobType.RESUME
                and job.status is JobStatus.RUNNING
                and key in self._tasks_by_job
            )
        }
        tasks_to_cancel = [
            task
            for task in self._tasks
            if task not in waiting_tasks and task not in running_resume_tasks
        ]
        for task in tasks_to_cancel:
            task.cancel()
        if tasks_to_cancel:
            await asyncio.gather(*tasks_to_cancel, return_exceptions=True)

        if running_resume_tasks:
            _, pending_resume = await asyncio.wait(
                running_resume_tasks,
                timeout=max(0.0, resume_grace_seconds),
            )
            if pending_resume:
                for task in pending_resume:
                    task.cancel()
                await asyncio.gather(*pending_resume, return_exceptions=True)

        for key, (ctx, job) in list(self._in_flight_jobs.items()):
            if job.status is JobStatus.WAITING_APPROVAL:
                continue
            self._in_flight_jobs.pop(key, None)
            self._tasks_by_job.pop(key, None)
            if job.status in {JobStatus.DONE, JobStatus.FAILED}:
                continue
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

    async def _run_resume_graph(
        self,
        job: Job,
        resume_payload: dict[str, Any],
        thread_config: RunnableConfig,
        channel: str,
        sub_agent_id: str,
        start_event: asyncio.Event,
        *,
        abort_error_ref: list[str] | None = None,
    ) -> None:
        """Background task that resumes one paused run via ``Command(resume=...)``."""
        ctx = WorkspaceContext(workspace_id=job.workspace_id)
        job_key = (job.workspace_id, job.job_id)
        started = False
        try:
            await start_event.wait()
            started = True
            await run_graph_job(
                jobs=self._jobs,
                graph=self._graph,
                ctx=ctx,
                job=job,
                graph_input=Command(resume=resume_payload),
                config=thread_config,
                event_bus=self._event_bus,
                channel=channel,
                sub_agent_id=sub_agent_id,
                event_sender=self._event_sender,
                conversation_manager=self._conversation_manager,
            )
        except asyncio.CancelledError:
            if not started:
                abort_error = abort_error_ref[0] if abort_error_ref else ERROR_CANCELLED
                await self._fail_unstarted_job(ctx, job, error=abort_error)
            raise
        except Exception:
            logger.exception("Resume job %s raised before completing.", job.job_id)
            if not started:
                await self._fail_unstarted_job(ctx, job, error=ERROR_INTERNAL)
            else:
                raise
        finally:
            self._in_flight_jobs.pop(job_key, None)
            self._tasks_by_job.pop(job_key, None)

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
                event_sender=self._event_sender,
                conversation_manager=self._conversation_manager,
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
