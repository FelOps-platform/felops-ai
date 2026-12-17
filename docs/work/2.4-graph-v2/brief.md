# Feature brief: Graph v2 — Tool-capable support agent (Task 2.4)

- **Status:** Done (offline checks, independent Orca review, and live Orca E2E verification completed)
- **Created:** 2026-12-09 · **Plan:** [plan.md](plan.md) · **Issue:** [#26](https://github.com/FelOps-platform/felops-ai/issues/26)

## Context & goal

Graph v1 can answer knowledge-base questions with citations, handle greetings, and recognize action requests, yet it still returns a static fallback whenever a customer asks the agent to look up an order or act on a connected tool. Meanwhile, `ToolRegistry` (task 2.1), `Executor` (task 2.2), `PolicyEngine` v1 (tasks 2.3 and 3.3), and `BackendConnector` (#148) already exist on `dev` without runtime graph wiring.

Task 2.4 wires the tool-execution loop (`reasoner → tool_selector → policy_check → executor → responder`) into LangGraph and the application container so the `customer_support` agent can look up orders through the Backend, synthesize verified replies, block deselected or invalid tool calls, and fail closed on approval-flagged tools and Backend errors.

- **Product constraints:**
  - **Fail-closed authorization & approvals:** Only tools in the sub-agent's effective set `E_s = P_s ∩ S` with valid catalog JSON Schema arguments may reach the Backend; `requires_approval = true` (task 3.3) must never execute until `approval_gate` (task 3.2) lands.
  - **No invented tool results:** On any Backend or connector failure, the agent hands off to a human specialist and never claims the action succeeded.

## Non-goals

- **`approval_gate` (`interrupt()`) and approval decision endpoint:** Owned by tasks `3.2` and `3.4`.
- **Postgres checkpointer & job persistence:** Owned by tasks `3.1` and `3.5`.
- **Multi-step Planner v0:** Owned by task `3.8`; Graph v2 routes `task` directly to `reasoner` with a bounded `max_tool_steps` cap.
- **`config:validate` endpoint and catalog sync (`PUT /catalog`, startup `GET /catalog`):** Owned by tasks `2.5` and `2.10`.
- **Multi-sub-agent selection (`sub_agent_selector`):** Deferred to P9–P10 (`§6.6`).

## User flows

1. **Order lookup (EN or AR):** A customer asks `"Where is my order #1042?"` or `"Look up order #1042"`. `reasoner` proposes `lookup_order`, `tool_selector` verifies effective-set membership and JSON Schema arguments, `policy_check` returns `ALLOW`, `executor` calls the Backend via `BackendConnector` and emits `tool.started` / `tool.completed`, `reasoner` grounds its reply in the verified result (`TRK8812`), and `responder` emits streamed `message.delta` tokens and `message.final`.
2. **Deselected or out-of-set tool blocked:** A customer asks to refund or check an order whose tool was excluded from `agent_config.tools`. `reasoner` is never offered that tool, and even if proposed, `tool_selector` and `policy_check` deny it with zero Backend calls.
3. **Approval-gated tool held fail-closed:** A customer asks to send an invoice when `send_invoice` has `requires_approval: true`. `policy_check` returns `REQUIRE_APPROVAL` and routes directly to `responder`, which informs the customer in English or Arabic without calling the Backend.
4. **Backend failure or disconnected connector:** When `BackendConnector` returns `failed`, `executor` sets `handoff=tool_failed` (or `connector_not_connected`), routes straight to `responder`, emits `handoff.requested` before `message.final`, and never calls `reasoner` again.
5. **RAG, greeting, blocked input, and human takeover preserved:** Non-tool turns continue using the Graph v1 paths cleanly across checkpointed turns.

## Acceptance criteria

- [x] **AC-1 (Order lookup end-to-end):** Both question-routed (`"Where is my order #1042?"`) and task-routed (`"Look up order #1042"` / Arabic) order lookups execute `lookup_order` through `BackendConnector` against the Mock Backend and return a grounded answer containing verified tool details (`TRK8812`).
- [x] **AC-2 (Effective-set enforcement):** `reasoner`, `tool_selector`, and `policy_check` derive effective tools solely via `ToolRegistryPort.effective_for(agent_ref, agent_config)`; deselected, unknown, or deprecated tools are never offered to the LLM and cannot execute even if proposed.
- [x] **AC-3 (Schema validation & call identity):** `tool_selector` validates arguments against the catalog JSON Schema, computes canonical SHA-256 `params_hash` and a unique per-attempt `idem_key`, never logs raw customer arguments, and rejects invalid arguments before execution.
- [x] **AC-4 (Policy v1 `requires_approval` fail-closed):** When `PolicyEngine` returns `REQUIRE_APPROVAL`, the graph routes to `responder` without invoking `executor` or `BackendConnector` and returns a localized EN/AR holding message.
- [x] **AC-5 (Failure & disconnected-connector handoff):** Backend execution failures route `executor → responder` with `handoff=tool_failed` or `connector_not_connected`, emit `handoff.requested` before `message.final`, and never claim success.
- [x] **AC-6 (Event trace, SSE & checkpoint isolation):** `tool.started` and `tool.completed` reach `execution_trace` and `MessageService` SSE streams with complete envelopes and monotonic `seq`; WhatsApp suppresses `message.delta`; per-turn tool channels reset at `guardrails_in` across checkpointed turns; new domain types pass strict msgpack serialization.
- [x] **AC-7 (Container wiring & preview propagation):** `Settings` (`tools.*`), `Container`, `api/main.py`, and `docker/Dockerfile` wire `ToolRegistry`, `PolicyEngine`, and `Executor` into `build_graph()` when Backend settings are configured, and `state.preview` propagates to `ExecutionScope` (omitting `conversationId` on reads and mocking writes).
- [x] **AC-8 (Layer contracts & backward compatibility):** `ruff check .`, `lint-imports`, Docker Compose config validation, agent harness checks, and all offline Graph v1 + Graph v2 tests pass with zero layer violations.

## References

- [Execution Plan — Task 2.4 & Task 3.3](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [AI System Design & Architecture §4, §5, §6](../../new_version/ai_system_design_and_architecture.md)
- [AI Service Integration Contract §3, §4, §9](../../new_version/ai-service-contract.md)
- [ADR-0001 Ports-and-adapters layering](../../adr/ADR-0001-ports-and-adapters-layering.md)
- [ADR-0003 Backend executes tool calls](../../adr/ADR-0003-backend-executes-tool-calls.md)
- [ADR-0004 Backend owns verification](../../adr/ADR-0004-backend-owns-verification.md)
- [ADR-0005 Backend catalog & effective tools](../../adr/ADR-0005-backend-catalog-and-effective-tools.md)

## Open decisions

None.
