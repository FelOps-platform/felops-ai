# Feature brief: Approval decision endpoint (Task 3.4)

- **Status:** Done
- **Created:** 2026-12-16 · **Plan:** [plan.md](plan.md) · **Issue:** [#35](https://github.com/FelOps-platform/felops-ai/issues/35)

## Context & goal

A run that needs approval already pauses durably, emits `approval.required`, and locks the conversation (Task 3.2), with the paused job persisted and findable by approval ID (Task 3.5). What is missing is the way back in: the Backend has no endpoint to deliver the approver's decision, so a paused run can never resume over HTTP and the Sara Ali flow stops at the holding reply.

This task adds that endpoint: the Backend posts the decision, the AI Service resumes the paused run from its checkpoint, executes the approved tool (or stops, expires, or hands off on failure), and replies to the customer — unblocking the demo console's approvals view (Task 5.2).

- **Product constraints:**
  - **Backend-side permission:** The Backend checks the "Approve actions" permission before calling; the AI Service only verifies the Backend bearer token and takes `approver_id` as given.
  - **Fresh config decides:** Every decision carries the current `agent_config`; the gate re-checks the tool against that config, the catalog, TTL, and the frozen params snapshot before anything executes.
  - **Fail closed:** An expired, revoked, or malformed decision never calls the tool.
  - **Workspace isolation:** An approval ID is only visible inside its own workspace.

## Non-goals

- **Approver permission enforcement:** Owned by the Backend (Contract §5.2).
- **Webhook delivery to the Backend:** Owned by Task 3.10; this task only emits SSE events.
- **Executor idempotency ledger:** Owned by Task 3.6; the tool's existing idempotency key is the backstop here.
- **Conversation mode change on handoff:** "Assistance requested" mode is Task 4.2; a tool failure here sets handoff state and the customer reply only.
- **Startup recovery of orphaned jobs:** Owned by Task 5.8.
- **Editing the shared contract:** Contract §5.2 already defines this endpoint; plan-only error-shape notes are recorded in [plan.md](plan.md) for the Backend copy if reviewers want them there.

## User flows

1. **Approve and execute:** A member approves in the Backend; the call resumes the paused run, the tool executes through the Backend initiated by the approver, and the customer gets a confirmation.
2. **Reject and stop:** A member rejects; nothing executes and the customer is told the action was stopped.
3. **Decision arrives too late or authority changed:** The approval has expired, or the tool was removed from the agent config meanwhile; the run resumes, fails closed, and the customer gets the matching notice.
4. **Approved tool fails:** The Backend execution fails; the agent hands off with a failure reply and never claims success.
5. **Duplicate or stale decision:** The same decision is sent again while the resume is running or after it finished; it is turned away without executing anything twice.

## Acceptance criteria

- [x] **AC-1 (Approved decision resumes and executes):** An authorized decision with `decision="approved"` returns `202` with the resume job's ID; the paused run resumes, emits `approval.resolved` (`approved`), executes the tool exactly once through the Backend with the approver as initiator and the original idempotency key, and ends with a customer confirmation `message.final`.
- [x] **AC-2 (Rejected decision executes nothing):** A `decision="rejected"` call returns `202`, emits `approval.resolved` (`rejected`), makes zero tool calls, and ends with the stopped-action reply.
- [x] **AC-3 (Expired or revoked approval fails closed):** A decision arriving at or after expiry, or naming an agent config where the tool is no longer allowed, resumes the run but executes nothing, emits `approval.resolved` (`expired` or `rejected`), and sends the localized notice.
- [x] **AC-4 (Unknown, foreign, or consumed/completed approval):** A decision for an approval ID that is unknown, belongs to another workspace, or whose checkpoint was already consumed/completed returns `404` and changes nothing — no execution, no event, no state change (while a paused job that became terminal before checkpoint consumption remains retryable).
- [x] **AC-5 (Duplicate decision cannot execute twice):** A second decision while the resume is still running is turned away with the running job's ID (`409`); after the resume finishes it falls under AC-4. Exactly one resume run and one tool execution occur per approval.
- [x] **AC-6 (Post-approval tool failure hands off):** When the approved tool's Backend execution fails, the run emits `tool.completed` (`failed`) and `handoff.requested` (`tool_failed`, or `connector_not_connected` for that error), sends the localized failure reply, and never claims success.
- [x] **AC-7 (Auth and validation leave the approval pending):** Missing or wrong Backend token returns `401` (or `500` when unconfigured); an invalid decision value, blank approver, or missing/invalid `agent_config` returns `422`. In every rejection case the approval stays pending and a corrected decision can still resume it.
- [x] **AC-8 (Restart durability over HTTP):** A run paused before a full service restart against durable Postgres state can be resumed through this endpoint afterwards, with no duplicate `approval.required` and exactly one execution.
- [x] **AC-9 (Conversation locking):** While a resume is running, a new customer message on the conversation returns `409`; once the resume reaches a terminal state, new messages are accepted again.

## References

- [Execution Plan — Task 3.4](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [Issue #35](https://github.com/FelOps-platform/felops-ai/issues/35)
- [AI System Design & Architecture §6.5, §7.1](../../new_version/ai_system_design_and_architecture.md)
- [AI Service Integration Contract §5.2](../../new_version/ai-service-contract.md)
- [ADR-0009](../../adr/ADR-0009-two-node-approval-gate-interrupt.md)
- [Task 3.2 brief](../3.2-approval-gate/brief.md) and [Task 3.2 plan](../3.2-approval-gate/plan.md)
- [Task 3.5 plan](../3.5-jobs-table-status-endpoint/plan.md)

## Open decisions

None. Judgment calls are settled in the plan's Key decisions table.
