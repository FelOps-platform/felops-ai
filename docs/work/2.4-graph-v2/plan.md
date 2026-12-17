# Implementation plan: Graph v2 — Tool-capable support agent (Task 2.4)

- **Status:** Done
- **Created:** 2026-12-09 · **Task:** 2.4 · **Brief:** [brief.md](brief.md) · **Issue:** [#26](https://github.com/FelOps-platform/felops-ai/issues/26)

## 1. Goal & key decisions

Wire `ToolRegistry`, `PolicyEngine`, `Executor`, and `BackendConnector` into LangGraph and the FastAPI container so the `customer_support` agent executes authorized tool calls, feeds verified results back into `reasoner` for grounded responses, enforces `requires_approval` fail-closed, and hands off on Backend failures.

- **Owning docs:** [Design §4.1, §5, §6.1–§6.5](../../new_version/ai_system_design_and_architecture.md), [Contract §3, §4, §9](../../new_version/ai-service-contract.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0003](../../adr/ADR-0003-backend-executes-tool-calls.md), [ADR-0004](../../adr/ADR-0004-backend-owns-verification.md), [ADR-0005](../../adr/ADR-0005-backend-catalog-and-effective-tools.md).
- **Code blueprints:** `src/felops/ports/policy.py` + `src/felops/services/policy.py` (orchestrator-safe port boundary), `src/felops/orchestrator/nodes/reasoner.py` & `retriever.py`, `src/felops/app/container.py`.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Port boundary for services | Add `ToolRegistryPort` and `ToolExecutor` in `ports/tools.py` | Keeps `orchestrator/` restricted strictly to `ports/` and `domain/` per `lint-imports`. |
| Proposal vs bound call split | Separate `ProposedToolCall` (`reasoner`) from `ToolCall` (`tool_selector`) | Prevents unvalidated LLM calls from entering policy/execution without `connector_id`, schema check, `params_hash`, and `idem_key`. |
| Per-call event sink on `Executor` | Add optional `emit` parameter to `Executor.execute(..., *, emit=...)` | Lets concurrent graph runs collect `tool.*` trace events cleanly without mutating singleton `Executor` state. |
| Tool + `json_mode` mutual exclusion | Disable `json_mode` when `LLMRequest.tools` is non-empty | LLM providers (Groq/OpenAI/Gemini) reject `response_format=json_object` combined with function `tools`. |
| Prose-before-tool stream safety | Drain stream on non-JSON prose when `allow_tool_calls=True` | Preserves terminal `chunk.tool_calls` if a streaming model emits brief text before invoking a tool, while never leaking partial deltas. |
| `REQUIRE_APPROVAL` handling | Route `policy_check → responder` fail-closed | Enforces task 3.3 safely until `approval_gate` (`interrupt()`) arrives in task 3.2. |
| Container tool wiring gate | Expose tools to `build_graph()` only when `Executor` and `PolicyEngine` are wired | Prevents RAG-only deployments (no `BACKEND__URL`) from proposing tools that cannot execute. |
| Seed catalog inside container | Add `ToolsSettings` (`config/default.yaml`) and copy `fixtures/catalog` in `docker/Dockerfile` | Supplies the seed catalog until startup `GET /catalog` + `PUT /catalog` sync lands in task 2.10. |

## 2. Contracts & pre-deploy prerequisites

### Endpoints

No new HTTP routes or wire schema changes. Existing `POST /workspaces/{workspace_id}/conversations/{id}/messages` and `GET .../events` automatically emit `tool.started` and `tool.completed` inside `EventEnvelope`.

### Dependencies & pre-deploy

- **New packages:** None.
- **Pre-deploy:** `tools.catalog_path`, `tools.subagents_dir`, and `tools.max_steps` added to `config/default.yaml` and `src/felops/app/settings.py`; `docker/Dockerfile` copies `fixtures/catalog`. No Backend-side changes required.

## 3. Technical design & invariants

### State, ports & serialization

- **Domain (`domain/tools.py`, `domain/state.py`):** `ProposedToolCall` captures raw LLM tool proposals; `AgentState` adds per-turn channels `proposed_tool_call`, `selected_tool_call`, `policy_decision`, `tool_selection_error`, and `turn_tool_calls` while keeping `tool_calls` as cross-turn history. `STATE_TYPES` registers `ProposedToolCall`, `Decision`, and `PolicyDecision` for strict msgpack roundtrips.
- **Ports (`ports/tools.py`):** Defines `ToolRegistryPort`, `ToolExecutor`, and `ToolEventSink` importing only `domain/` and stdlib.

### Graph v2 topology & node responsibilities

```mermaid
flowchart TD
  START([START]) --> GI[guardrails_in]
  GI -->|blocked| RS[responder]
  GI -->|pass| RT[router]
  RT -->|human_control| END1([END])
  RT -->|question| RET[retriever]
  RT -->|"task (tools wired)"| RE[reasoner]
  RT -->|"task (no tools) / greeting"| RS
  RET --> RE
  RE -->|proposed_tool_call| TS[tool_selector]
  RE -->|answer / fallback| RS
  TS --> PC[policy_check]
  PC -->|allow| EX[executor]
  PC -->|"deny / require_approval"| RS
  EX -->|"succeeded (handoff is None)"| RE
  EX -->|"failed (handoff set)"| RS
  RS --> END2([END])
```

- **`guardrails_in`:** Resets all per-turn tool channels alongside `route`, `retrieved_context`, `draft_answer`, `citations`, `confidence`, and `handoff`.
- **`reasoner`:** Derives effective tools from `ToolRegistryPort.effective_for`, unfreezes `MappingProxyType` arguments, disables `json_mode` when tools are offered, enforces `max_tool_steps`, and accepts tool-grounded JSON answers without KB citations when a tool succeeded in `turn_tool_calls`.
- **`tool_selector`:** Verifies `agent_config`, effective-set membership, non-deprecated catalog entry, JSON Schema validity, canonical SHA-256 `params_hash`, and unique per-attempt `idem_key`; never logs raw customer arguments.
- **`policy_check`:** Delegates to `PolicyEvaluator.evaluate` (`PolicyEngine` v1) and denies upstream `tool_selection_error` or missing config/evaluator fail-closed.
- **`executor`:** Re-verifies `PolicyDecision.ALLOW`, builds `WorkspaceContext` and `ExecutionScope` (omitting `conversation_id` when `preview=True`), collects `tool.started` / `tool.completed` via per-call `emit`, updates `tool_calls` and `turn_tool_calls`, and sets `HandoffReason.CONNECTOR_NOT_CONNECTED` or `HandoffReason.TOOL_FAILED` on failure.
- **`responder`:** Adds EN/AR localized replies for `tool_failed`, `connector_not_connected`, `approval_required`, `tool_denied`, and `tool_invalid_args`; lets tool-backed `task` replies release `draft_answer`; falls back to prior human turns when the latest message is script-neutral (e.g., `#1042`).

## 4. Delivery roadmap

### Slice 1 — Domain, ports, service & mock parity (`gamal/feature/2.4-graph-v2`)

- [x] **Done (verified locally)** · **Depends on:** None · **Satisfies:** `AC-1 (partial)`, `AC-3`, `AC-6 (partial)`
- **Scope:** Add `ProposedToolCall`, per-turn state channels & `STATE_TYPES`, `ports/tools.py`, `Executor.execute(..., *, emit=...)`, and mock-backend `order_number` `#`-insensitive example matching.
- **Verification:** `uv run lint-imports`, `test_tool_nodes.py`, `test_executor.py`, `test_mock_backend.py`, `test_state.py`.

### Slice 2 — Graph v2 nodes, container wiring & E2E tests (`gamal/feature/2.4-graph-v2`)

- [x] **Done (verified locally)** · **Depends on:** Slice 1 · **Satisfies:** `AC-1`, `AC-2`, `AC-3`, `AC-4`, `AC-5`, `AC-6`, `AC-7`, `AC-8`
- **Scope:** Implement `tool_selector`, `policy_check`, `executor`, update `guardrails_in`, `reasoner`, `responder`, `build_graph`, `ToolsSettings`, `Container`, `api/main.py`, `docker/Dockerfile`, unit tests, and `test_graph_v2_e2e.py`.
- **Verification:** `uv run ruff check .`, `uv run lint-imports`, `uv run pytest -m "not live"`, `docker compose config --quiet`, `bash bin/check-agent-workflow.sh`.

### Slice 3 — Independent review & live E2E verification (`gamal/feature/2.4-graph-v2`)

- [x] **Done (verified offline, reviewed, and live-tested via Orca)** · **Depends on:** Slice 2 · **Satisfies:** `AC-1..AC-8`
- **Scope:** Fresh read-only Orca review worker and live HTTP + SSE Orca verification worker (real LLM + Mock Backend + TEI BGE-M3 + Qdrant, text KB sources only).
- **Session notes:**
  - Independent Orca review (`msg_3f9f83363420`) flagged 0 P0, 4 P1, 5 P2 findings; all 9 resolved and pinned with unit tests (duplicate-key JSON under `allow_tool_calls`, malformed `LLMToolCall` validation + `ProposedToolCall.call_id` constraint, `ToolRegistry` pre-client validation in `container.py`, task clarification path via `needs_clarification`, `ToolRegistryPort` typing in `PolicyEngine`/`Executor`, concurrency/preview/2-step/fenced-JSON E2E tests, and `docs/tree.txt`).
  - Provider-resilience hardening added during live QA: `LLMError.code` extraction for `tool_use_failed` and `json_validate_failed`, 1-shot `tools=()` and WhatsApp `json_mode=False` retries, explicit available tool IDs vs `LIVE TOOLS UNAVAILABLE` prompt separation, inline fenced-JSON unwrapping, safe `code=`/`retryable=` logging, and `tools.max_steps: 1`.
  - Live Orca E2E verification against real Groq (`openai/gpt-oss-20b`), TEI (`BAAI/bge-m3`), Qdrant, and Mock Backend (text KB only, no vision/scanned PDFs): final rerun (`msg_b693f0722e30`) passed **11/14 turns** with zero `429` errors across text KB ingestion, EN RAG (`1a`), live `lookup_order` on question (`2a`), task (`2b`), and WhatsApp (`2d`), deselected tools (`3a` refund & `3b` lookup without hallucinating `#1042`), `requires_approval` fail-closed (`4`), slot-filling (`5_turn1`) & greeting reset (`5_turn3`), and handoffs (`6a` `connector_not_connected`, `6b` `tool_failed`). Arabic `lookup_order` (`2c`) also passed end-to-end in Live QA #1 and #2. The 3 misses in the final Groq rerun (`1b_rag_ar`, `2c_lookup_ar`, `5_turn2_provide_order`) occurred after retrieval and `lookup_order` succeeded and were traced directly to `groq/openai/gpt-oss-20b` Harmony reasoning-channel exhaustion (`chars=0` content on `1b`/`2c`, `finish_reason=length` on `5_turn2`), where Graph v2 degraded fail-closed with clean localized `low_confidence` handoffs and zero leaked tokens.
  - DeepSeek Flash live re-test (`deepseek/deepseek-flash`, via `.env` switch only): re-ran all 3 previously missed scenarios (`1b_rag_ar`, `2c_lookup_ar`, and `5_turn1_slot_fill` + `5_turn2_provide_order` with `Last-Event-ID`) over real HTTP + SSE against TEI, Qdrant, and Mock Backend; **3/3 passed** cleanly with streamed `message.delta`, accurate citations/tool execution (`#1042`, `TRK8812`), and zero handoffs.

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - *LLM emits malformed tool calls or repeats the same tool:* Guarded by JSON Schema validation in `tool_selector`, `max_tool_steps` cap in `reasoner`, and explicit grounding prompt instruction.
  - *`approval_gate` not yet built:* `REQUIRE_APPROVAL` routes fail-closed to `responder` so flagged tools cannot run prematurely.
- **Deploy order:** Standard deploy; ensure `BACKEND__URL` and `AUTH__AI_IDENTITY_TOKEN` are set in environments where live tools are expected.
- **Rollback:** Clean `git revert` restores Graph v1 behavior without database migrations.
