# Implementation plan: Live `tool.*` streaming & complete event envelopes

- **Status:** Done
- **Created:** 2026-12-09 · **Task:** 2.6 · **Issue:** [#28](https://github.com/FelOps-platform/felops-ai/issues/28) · **PR:** [#154](https://github.com/FelOps-platform/felops-ai/pull/154)

## 1. Goal & key decisions

Ensure `retrieval.completed` and `tool.*` (`tool.started`, `tool.completed`) reach the `EventBus` and SSE stream with all 10 contract envelope fields (`event_id`, monotonic `seq`, `ts`, `type`, `workspace_id`, `agent_id`, `sub_agent_id`, `conversation_id`, `job_id`, `data`) and contract `data` keys across all channels (including `whatsapp`), with `tool.*` streamed live as execution progresses rather than batched after node return.

- **Owning docs:** [AI Service Integration Contract §9](../../new_version/ai-service-contract.md#9-events-and-webhooks), [Architecture Design §5 & §7.2](../../new_version/ai_system_design_and_architecture.md), [Execution Plan Task 2.6](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md).
- **Code blueprints:** `src/felops/orchestrator/nodes/reasoner.py` (`get_stream_writer()` live streaming), `src/felops/orchestrator/nodes/executor.py`, `src/felops/services/message_service.py`.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Where `emit_to_stream` is wired | Per-call inside `nodes/executor.py` (`emit=emit_live`) instead of `ExecutorOptions(emit=...)` in `app/container.py` | Avoids `Executor._emit_event` dual-sink fan-out (publishing every `tool.*` event twice via both `custom` and `updates`), keeps `container.py` untouched for clean `#153` rebase, and works automatically for every `build_graph()` caller |
| `tool.*` transport channel | Streamed live via LangGraph `custom` stream (`TraceEvent`) and excluded from `updates["execution_trace"]` | `tool.started` reaches `EventBus` / SSE while the Backend connector call is still in flight; matches `reasoner.py` delta streaming |
| Runtime guard in `emit_to_stream` | Raise `ValueError` for `message.final` / `message.delta`; treat `RuntimeError` from `get_stream_writer()` outside a runnable context as a no-op; shallow-copy `data` | Prevents channel bypass (`whatsapp` delta suppression), protects direct node unit tests outside LangGraph, and prevents post-emit dict mutation |
| `MessageService` `custom` `TraceEvent` path | Pass `streamed=streamed` and propagate `final_published`; suppress `message.delta` on `whatsapp` inside `_emit_trace_event` | Preserves `job.completed` emission and defense-in-depth WhatsApp delta suppression regardless of stream mode |

## 2. Contracts & pre-deploy prerequisites

### Dependencies & pre-deploy

- **New packages:** None.
- **Pre-deploy:** None (no settings, `.env.example`, Compose, Qdrant, Postgres, or Backend contract changes).

## 3. Technical design & invariants

### Live event streaming & envelope assembly

- **Layer isolation:** `src/felops/orchestrator/stream_events.py` imports only `langgraph.config.get_stream_writer`, `felops.domain.events`, and `felops.domain.state`, preserving the `orchestrator → ports | domain` boundary enforced by `import-linter`.
- **Single-emission ownership:** `nodes/executor.py` tracks `has_started` / `has_completed` booleans locally and forwards `(EventType, data)` pairs through `emit_to_stream`. `Executor` callers in Graph v2 must not additionally set `ExecutorOptions.emit=emit_to_stream`.
- **Crash recovery:** If `tool_executor.execute()` raises after emitting `tool.started` and before emitting `tool.completed`, `nodes/executor.py` emits a synthetic failed `tool.completed` event on `custom` before failing closed with `HandoffReason.TOOL_FAILED`.
- **Envelope enrichment:** `MessageService._run_graph` subscribes to `stream_mode=["updates", "custom"]`, converts both `custom` `TraceEvent`s and `updates` `execution_trace` entries through `_emit_trace_event`, and lets `EventBus.publish()` stamp `event_id`, per-conversation monotonic `seq`, `ts`, `workspace_id`, `agent_id`, `sub_agent_id`, `conversation_id`, and `job_id`.
- **Channel parity:** `whatsapp` suppresses `message.delta` on both `custom` dict payloads and `TraceEvent` paths while still emitting `retrieval.completed`, `tool.started`, `tool.completed`, `handoff.requested`, `message.final`, and `job.completed`.

## 4. Delivery roadmap

### Slice 1 — Live stream sink & `MessageService` `custom` `TraceEvent` support (`seif/task-2.6/28-events-retrieval-tool-envelope`)

- [x] **Done (#154)** · **Depends on:** None · **Satisfies:** `Done when: Envelope complete` (foundation)
- **Scope:** Add `src/felops/orchestrator/stream_events.py`, handle `TraceEvent` on `mode == "custom"` across all channels in `MessageService._run_graph`, and add `tests/unit/services/test_event_envelopes.py`.
- **Verification:** `ruff`, `lint-imports`, `test_event_envelopes.py`.

### Slice 2 — Graph v2 `nodes/executor.py` live wiring, hardening, SDD docs & live QA (`seif/task-2.6/28-events-retrieval-tool-envelope`)

- [x] **Done (#154)** · **Depends on:** Slice 1 + `#155` (`origin/dev`) · **Satisfies:** `Done when: Envelope complete` (live end-to-end)
- **Scope:** Merge `origin/dev` (`#155`), harden `emit_to_stream` and `MessageService._emit_trace_event`, switch `nodes/executor.py` from batched `execution_trace` to live `emit_to_stream`, expand unit/E2E tests (including gated live timing, `init_container()` single-emission, failed/crashed tools, multi-turn `seq`, `Last-Event-ID` replay, and workspace isolation), update SDD docs, and run live HTTP + SSE QA against real LLM + Mock Backend + TEI + Qdrant.
- **Verification:**
  - `uv run --frozen --extra dev ruff check .` (`All checks passed!`)
  - `uv run --frozen --extra dev lint-imports` (`Contracts: 5 kept, 0 broken.`, 133 files, 534 dependencies)
  - `uv run --frozen --extra dev pytest -m "not live" -q` (`1724 passed, 33 skipped, 15 deselected`)
  - `docker compose -f docker/docker-compose.yml --env-file /dev/null config --quiet` (exit 0)
  - `bash bin/check-agent-workflow.sh` (passed)
  - **Live HTTP + SSE QA (real LLM + Mock Backend + TEI `BAAI/bge-m3` + Qdrant, text KB only):** `6/6` interactive scenarios + ingestion passed (`INGESTION` 3 chunks; `1_widget_rag` `seqs=[1..14]`; `2_widget_tool` `seqs=[1..17]`, `retrieval.completed → tool.started → tool.completed → 12x message.delta → message.final (TRK8812) → job.completed` with zero duplicates; `3_whatsapp_tool` `seqs=[1..4]`, 0 deltas; `4_whatsapp_rag` `seqs=[1..3]`, 0 deltas; `5_tool_failure_handoff` `seqs=[1..22]` `connector_not_connected`; `6_multiturn_replay_isolation` `turn2_seqs=[18..21]`, `Last-Event-ID` replay incl. `tool.*`, and isolated workspace `iso_seqs=[1, 2]`).

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - *Dual emission if a caller passes `emit_to_stream` in `ExecutorOptions.emit`:* `container.py` leaves `ExecutorOptions.emit=None`; `test_init_container_wired_graph_emits_tool_events_once` and `test_graph_v2_and_message_service_emit_once_with_complete_envelopes` assert `count == 1`.
  - *`ainvoke()` callers inspecting `state["execution_trace"]` for `tool.*`:* `tool.*` events now stream via `custom` (like `message.delta`), so graph-level consumers collect `stream_mode=["updates", "custom"]`.
- **Deploy order:** Standard deploy (no pre-deploy steps).
- **Rollback:** Clean `git revert` restores batched `execution_trace` emission without schema or data changes.
