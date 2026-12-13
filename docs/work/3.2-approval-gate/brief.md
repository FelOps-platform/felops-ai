# Feature brief: Approval gate (`approval_gate`) (Task 3.2)

- **Status:** In Progress
- **Created:** 2026-12-13 · **Plan:** [plan.md](plan.md) · **Issue:** [#33](https://github.com/FelOps-platform/felops-ai/issues/33)

## Context & goal

Today `policy_check` returns `REQUIRE_APPROVAL` for any tool flagged `requires_approval=true` in `agent_config`, but the graph fails closed straight to `responder` without pausing, generating an `approval_id`, snapshotting call parameters, or emitting `approval.required`.

Implementing the approval gate pauses the graph durably with LangGraph `interrupt()`, emits an immutable approval request and localized customer holding reply, locks the conversation in `waiting_approval`, and verifies every resumed decision fail-closed before tool execution—unblocking Task `3.4` and the end-to-end Sara Ali approval workflow.

- **Product constraints:**
  - **Immutable params snapshot & deterministic `effect_summary`:** Approval requests freeze nested call arguments (`FrozenDict`/`FrozenList`) alongside `params_hash` and render `effect_summary` strictly from deterministic `{field}` templates (never free LLM text) so approvers review an exact, auditable description.
  - **Fail-closed verification on resume:** Before any resumed call reaches `POST /internal/workspaces/{workspace_id}/tools/call`, the gate validates `decision`, non-blank `approver_id`, TTL expiry, `params_hash`, effective tool set membership (`E_s`) under the resume-time `agent_config`, non-deprecated catalog status, and argument schema compliance; any failure stops execution with zero Backend calls.
  - **Self-contained pause/resume across restarts:** Checkpointed state retains the pending approval, frozen parameters, `agent_config`, and interrupt payload across pool, graph, and process restarts without calling the Backend to rebuild state.
  - **Workspace isolation:** Every pause, resume, `Job` lock, and emitted event stays strictly scoped to `{workspace_id}:{conversation_id}` with zero cross-workspace visibility.

## Non-goals

- **Approval decision & resume HTTP endpoint (`POST /workspaces/{workspace_id}/approvals/{approval_id}/decision`):** Owned by Task `3.4`.
- **Postgres `jobs` table, `approval_id` lookup, and `GET .../jobs/{id}` persistence:** Owned by Task `3.5`.
- **Postgres executor idempotency ledger:** Owned by Task `3.6`.
- **Post-approval `tool_failed` end-to-end HTTP verification:** Owned by Task `3.9` (paired with Task `3.4`).
- **Outbound webhook sender to Backend `POST /webhooks/ai`:** Owned by Task `3.10`.
- **Postgres `events` table, durable `Last-Event-ID` replay, and `GET .../trace`:** Owned by Task `4.4`.

## User flows

1. **Pause on `requires_approval=true`:** A customer requests an action flagged `requires_approval=true`; the run snapshots parameters, emits `approval.required` with an `approval_id` and deterministic `effect_summary`, sends a localized holding reply, suspends via `interrupt()`, and sets the job to `waiting_approval` while blocking concurrent turns.
2. **Approve & resume:** An authorized member approves the action; the graph resumes from its checkpoint, passes all fail-closed checks, emits `approval.resolved`, executes the tool through the Backend with `initiated_by=approver_id` and the original `idem_key`, and sends a grounded confirmation reply.
3. **Reject & resume:** An authorized member rejects the action; the graph resumes, emits `approval.resolved` with `decision="rejected"`, clears the pending call without calling the Backend, and informs the customer that the action was stopped.
4. **Expired TTL:** A decision arrives at or after `expires_at`; the gate fails closed, marks the approval expired, emits `approval.resolved`, skips tool execution, and sends a localized expiry reply.
5. **Tool revoked / config changed:** An admin removes the tool from `agent_config` or deprecates it in the catalog before resume; the gate detects the change under the resume-time `agent_config` and catalog, fails closed with zero Backend calls, emits `approval.resolved`, and informs the customer.
6. **Cross-restart pause/resume:** A run pauses in `waiting_approval`, the API process and Postgres pool shut down and restart, and resuming via `Command(resume=...)` completes verification and execution cleanly from the Postgres checkpoint without re-emitting `approval.required`.

## Acceptance criteria

- [ ] **AC-1 (Pause lifecycle & `approval_id` generation):** When `policy_check` returns `REQUIRE_APPROVAL`, the graph generates a unique `approval_id`, records a pending `Approval` (`approval_required` pause state), emits `approval.required` and a holding `message.final`, suspends via `interrupt()`, and makes zero calls to `POST /internal/workspaces/{workspace_id}/tools/call`.
- [ ] **AC-2 (Immutable params snapshot & deterministic `effect_summary`):** `Approval.params` freezes nested containers in `FrozenDict`/`FrozenList`, preserves `params_hash` matching the canonical JSON hash of `selected_tool_call.arguments`, renders `effect_summary` from `ToolSpec.effect_summary` using flat `{field}` substitution (never free LLM text), and produces a deterministic fallback summary when a read-only tool (`effect_summary=None`) is flagged `requires_approval=true`.
- [ ] **AC-3 (Contract §5.1 `approval.required` payload & localized EN/AR holding message):** The emitted `approval.required` event carries the exact Contract §5.1 data keys (`approval_id`, `action`, `integration`, `params`, `params_hash`, `effect_summary`, `expires_at` in UTC ISO-8601), and the holding `message.final` matches the conversation language (EN or AR).
- [ ] **AC-4 (No duplicate emission or TTL reset on resume):** `approval_id`, `expires_at`, `approval.required`, and the holding `message.final` are emitted once per pause and are never duplicated or reset when `Command(resume=...)` replays execution.
- [ ] **AC-5 (Approved resume verification & `initiated_by` execution):** Resuming with `decision="approved"` validates a non-blank `approver_id`, unexpired TTL, unchanged `params_hash`, tool membership in `E_s` under the resume-time `agent_config` (falling back to checkpointed `agent_config` when omitted), non-deprecated catalog entry, and valid catalog schema; on pass it emits `approval.resolved`, runs `executor` with `initiated_by=approver_id` and the original `idem_key`, clears `approved_by`, and produces a grounded confirmation reply.
- [ ] **AC-6 (Rejected resume):** Resuming with `decision="rejected"` marks the approval `REJECTED`, emits `approval.resolved` with `decision="rejected"` and `approver_id`, clears the pending call, routes to `responder` for a localized EN/AR notice, and makes zero Backend `tools/call` requests.
- [ ] **AC-7 (Expired, revoked, tampered, or malformed resume fails closed):** Any resume with expired TTL, tool removed from `E_s` or deprecated or failing schema validation, mismatched `params_hash`, or malformed/missing `approver_id` fails closed—marking `EXPIRED` or `REJECTED`, emitting `approval.resolved`, routing to `responder` in EN/AR, and making zero Backend `tools/call` requests.
- [ ] **AC-8 (`MessageService` `waiting_approval` lifecycle & concurrency lock):** On detecting `__interrupt__` in the graph stream, `MessageService` sets `Job.status=WAITING_APPROVAL` and `Job.approval_id`, keeps the conversation's `_active_jobs` slot locked so concurrent turns raise `ConversationBusy`, suppresses `job.completed` while paused, and skips cancelling `WAITING_APPROVAL` jobs during `shutdown()`.
- [ ] **AC-9 (Strict msgpack, restart durability & layering):** Paused and resumed approval state round-trips under `LANGGRAPH_STRICT_MSGPACK=true`, survives full pool/graph teardown and Postgres restart, and preserves all `import-linter` contracts.

## References

- [Execution Plan — Task 3.2](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [Issue #33](https://github.com/FelOps-platform/felops-ai/issues/33)
- [AI System Design & Architecture §4.1, §4.3, §6.2–§6.5, §7.2, §8.2–§8.4](../../new_version/ai_system_design_and_architecture.md)
- [AI Service Integration Contract §3.3, §5.1, §5.2 & §9](../../new_version/ai-service-contract.md)
- [ADR-0001 Ports-and-adapters layering](../../adr/ADR-0001-ports-and-adapters-layering.md)
- [ADR-0002 Workspace isolation](../../adr/ADR-0002-workspace-isolation.md)
- [ADR-0008 Shared Postgres pool, migrations, and checkpointer](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md)
- [ADR-0009 Two-node approval_request and approval_gate split around LangGraph interrupt()](../../adr/ADR-0009-two-node-approval-gate-interrupt.md)
- [Task 3.1 brief](../3.1-postgres-checkpointer/brief.md) and [Task 3.1 plan](../3.1-postgres-checkpointer/plan.md)

## Open decisions

None.
