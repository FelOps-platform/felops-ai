# Implementation plan: Approval decision endpoint (Task 3.4)

- **Status:** Done
- **Created:** 2026-12-16 · **Task:** 3.4 · **Brief:** [brief.md](brief.md) · **Issue:** [#35](https://github.com/FelOps-platform/felops-ai/issues/35)

## 1. Goal & key decisions

Add `POST /workspaces/{workspace_id}/approvals/{approval_id}/decision` so the Backend can deliver an approval decision that resumes the paused graph run (executing, rejecting, expiring, or handing off on tool failure), completing the last missing piece of the Sara Ali flow.

- **Owning docs:** [Execution Plan Task 3.4](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [Design §6.5, §7.1, §7.2 & §8.2](../../new_version/ai_system_design_and_architecture.md), [Contract §5.1, §5.2 & §9](../../new_version/ai-service-contract.md), [ADR-0009](../../adr/ADR-0009-two-node-approval-gate-interrupt.md).
- **Code blueprints:** `src/felops/api/routes/messages.py` with `src/felops/services/message_service.py` (202, command object, background spawn, 409 shape), `src/felops/api/routes/jobs.py` (workspace-scoped lookup, machine-code 404), `src/felops/api/routes/agents.py` (StrictAgentConfig body handling).
- **External assumptions:** The Backend sends decisions per Contract §5.2 (no `Idempotency-Key` header shown there) and checks the "Approve actions" permission itself. Whether the real Backend matches §5.2 exactly is Unknown until they confirm.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Resume entrypoint | Add `MessageService.resume_approval()` reusing `run_graph_job(Command(resume=...))` | The service already owns the graph, jobs repository, event bus, and task tracking (incl. shutdown); the runner docstring reserves this seam for 3.4. No new service or container wiring. |
| Which job the 202 returns | A new `resume` job; the paused job is finalized silently to `done` right after the resume task spawns | `run_graph_job` requires `queued → running` (`ALLOWED_FROM` forbids `waiting_approval → running`), and one waiting job per conversation may exist (unique index), so a re-pause inside the resumed turn needs the slot freed first. Events carry the resume job's ID; no second `job.completed` for the original. |
| Locating the pause | `find_by_approval_id` + checkpoint must still show that approval pending; a paused job already terminal is still retryable while its checkpoint remains pending | Job row is the only approval→thread map; verifying the checkpoint prevents resuming a consumed or evicted interrupt (split-brain between the two stores). The checkpoint is authoritative for retry, so a resume job that failed before consuming the interrupt does not strand the conversation. |
| `agent_config` requirement | Required at HTTP as `StrictAgentConfig`, passed into the resume payload as a plain JSON dict | Mirrors messages/agents handling and the proven direct-graph resume shape; the gate's checkpoint fallback stays for internal callers only. Present-but-null can never reach the gate. |
| Duplicate decisions | No `Idempotency-Key` (Design §7.1 `yes` at line 474 is the `Async` column, line 458, and Contract §5.2 shows no header); concurrent duplicate → `409 {job_id}`, after completion → `404` | The shared contract is the Backend boundary; the status guards plus the tool's preserved idempotency key already prevent double execution. |
| Active-resume lookup | Add `JobRepository.find_active_resume_by_approval_id(ctx, conversation_id, approval_id)` | Once the paused job is finalized, the only record of an in-flight resume is its job row; matching the conversation and the resume job's request snapshot keeps duplicates `409` during the run and `404` after, uses the partial conversation index, and needs no schema change. |
| Error shapes | `404 approval_not_found` (unknown, cross-workspace, consumed checkpoint, completed approval); `409 {job_id}` on active-resume conflict | Mirrors `job_not_found` (3.5) and the messages busy shape; neither leaks existence across workspaces. |
| `note` handling | Accepted (bounded), stored in the resume job's request snapshot, forwarded in the resume payload where the gate ignores it | Audit trail without touching the frozen `approval.resolved` event keys (Contract §9). |
| Expiry and revocation | Owned solely by the gate at resume time; the endpoint does not pre-check | Single fail-closed implementation (Task 3.2); the job row carries no expiry to check against. |
| Tool-failure outcome | No graph change: executor already hands off (`tool_failed` / `connector_not_connected`); resume job ends `done` because the graph completed | The failure surfaces via `handoff.requested` + reply events, which is the Contract §5.2/§9 signal; verifying this path end-to-end is the task's "failure hands off" half. |

## 2. Contracts & pre-deploy prerequisites

### Endpoints

- **Auth & scope:** Backend bearer token via `get_workspace_context` (401 on mismatch, 500 when `AUTH__BACKEND_IDENTITY_TOKEN` is unset); every lookup scoped to the path `workspace_id`. Blank approval ID → 400 via `clean_path_id`.

| Method & Path | Contract § | Success | Errors |
| --- | --- | --- | --- |
| `POST /workspaces/{workspace_id}/approvals/{approval_id}/decision` | §5.2 | `202 {job_id}` (resume job) | `400` (blank ID), `401`, `404 approval_not_found`, `409 {job_id}`, `422`, `500` (unconfigured token) |

### New payload & error contracts

Contract §5.2 already defines the request and the `202`; the error shapes and `note` length bound below are new (the contract is silent). Following the 3.5 precedent they ship in code without editing the shared contract doc in this PR:

- [ ] **Follow-up (shared contract sync):** Coordinate with Backend to amend Contract §5.2 (`docs/new_version/ai-service-contract.md` and the `felops-backend` copy) with `404 approval_not_found`, `409 {job_id}`, blank-ID `400`, `422`, and the `note` 2000-character bound.

| Endpoint / Event | Input fields & bounds | Response / Error details |
| --- | --- | --- |
| `POST /workspaces/{workspace_id}/approvals/{approval_id}/decision` | `decision` (`approved` \| `rejected`, required), `approver_id` (non-blank, required), `note` (optional, max 2000 chars), `agent_config` (`StrictAgentConfig`, required) | `202 {job_id}`; `404` detail `approval_not_found`; concurrent duplicate `409 {"job_id": "<resume job>"}`; schema violations `422` (approval stays pending) |

### Dependencies & pre-deploy

- **New packages:** None.
- **Pre-deploy:** None. No new settings, no migration (jobs table `0002_jobs.sql` and the checkpointer already carry pause state), no Compose change. Backend-side: none required to call the endpoint; the Backend only needs to handle the new `404`/`409` shapes.

## 3. Technical design & invariants

### Data, workspace scope & storage

- **Job correlation:** The paused job row is the approval→thread map: `find_by_approval_id(ctx, approval_id)` yields `conversation_id` and `agent_id`; the thread is `make_thread_id(workspace_id, conversation_id)`. Approval IDs are retained on terminal jobs, so a decided approval still resolves to its (now terminal) job and is rejected by status, not by absence.
- **Resume job:** Created with `JobType.RESUME`, no idempotency key, `request` snapshot carrying `approval_id`, `paused_job_id`, `decision`, `approver_id`, `note`, `agent_config`, `locale`, `sender`, plus `channel`/`sub_agent_id` copied from the checkpoint snapshot or paused job's request (runner fallback). Repository rules already allow a resume beside the waiting job and block a second active job on the conversation; `find_active_resume_by_approval_id` locates that resume job for duplicate decisions.
- **Workspace scope:** All repository calls take the path-derived `WorkspaceContext`; unknown and cross-workspace approval IDs are indistinguishable (`404`).
- **Redaction:** Resume payloads and notes are never logged; job errors keep the existing sanitized codes. The resume payload given to LangGraph is plain JSON types (strings + the `agent_config` JSON dict), as in the proven direct-graph resumes.

### Resume flow

- **Service entrypoint (`MessageService.resume_approval`, command dataclass mirroring `SubmitMessageCommand`):**
  1. Strip the approval ID and look up the paused job in the caller's workspace; missing → `ApprovalNotFound`. If the paused job is not `waiting_approval`, an active resume job for that conversation returns `ApprovalResumeBusy` (`409 {job_id}`); otherwise continue to the checkpoint check so a terminal paused job can still be retried when its checkpoint remains pending.
  2. Verify the checkpoint for the job's thread still shows this approval pending (reuse the `_pending_checkpoint_approval` snapshot pattern; also read `channel`/`sub_agent_id` from snapshot values, falling back to the paused job's request, then defaults — never blind defaults, so whatsapp delta suppression stays correct). Mismatch → `ApprovalNotFound`, nothing spawned, job state untouched.
  3. Create the `resume` job; `ActiveJobExists` → busy error carrying the blocking job (route maps to `409 {job_id}`). Re-check the checkpoint after the insert; if another resume consumed it between the check and the insert, fail the just-created job and answer `ApprovalNotFound` instead of spawning a second run.
  4. Spawn the background task with a copied context (workspace bound) and the same registries/cleanup as `submit_message`; build `Command(resume={decision, approver_id, note?, approval_id, agent_config: <JSON dict>})` and call `run_graph_job` through a thin wrapper (the existing `_run_graph` assumes a dict turn input and cannot take a `Command` unchanged). Any spawn failure or cancellation before registration → resume job `failed/internal_error` or `failed/cancelled`, paused job left retryable, error propagates.
  5. Finalize the paused job after the spawn, only while it is still `waiting_approval`: silent `waiting_approval → done` transition (no event, no `job.completed` duplicate); a retry with the paused job already terminal skips this step. If the transition raises or returns `False`, cancel the unstarted resume task (marking it `failed/cancelled`), leave the paused job waiting with its checkpoint pending, and propagate the failure or `404` — the decision remains retryable. Only after a successful finalize is the resume task released to call `run_graph_job`.
  6. Return the resume job; the route answers `202 {job_id}` immediately (never await the graph in-request).
- **Gate consumption (unchanged, Task 3.2):** Approved-and-verified (`params_hash`, TTL, resume-time effective set/catalog/schema) → `executor` with `initiated_by=approver_id` and the pre-pause idempotency key; rejected/expired/revoked/malformed → `responder` with `approval.resolved` and zero Backend calls. Blank/invalid HTTP inputs never reach the gate (422 keeps the approval pending and retryable); the gate's own fail-closed branches remain the backstop for internal callers.
- **Lifecycle after resume:** The resume job follows the runner's normal lifecycle (`running → done`, or `failed` only on internal error/cancel). A clean graph completion — including rejection, expiry, and tool-failure handoff — is `done`; failure is conveyed by events. If the resumed turn pauses again on a second approval, the resume job itself becomes the waiting job (the claim-finalize above freed the slot) and a later decision resolves it the same way. If a resume fails before consuming the interrupt, the checkpoint still names the pending approval and a corrected decision creates a new resume job. In the window between finalize and interrupt consumption, customer messages resolve the active resume job and answer `409 {job_id}` rather than the waiting-approval detail.
- **Shutdown:** Resume tasks register like interactive ones; `shutdown()` waits up to `resume_grace_seconds` (default 10s) for already-started `RUNNING` resume tasks to complete before cancelling remaining tasks, never touches `WAITING_APPROVAL` jobs, and marks any cancelled unstarted/queued resume row `failed/cancelled`. Cancellation during a second-approval checkpoint inspects the checkpoint under `asyncio.shield` and persists `WAITING_APPROVAL` plus buffered events instead of failing the job. A hard crash between claim-finalize and graph completion can still strand a consumed checkpoint over a finished job or an orphaned queued resume row — recovery remains Task 5.8.
- **Events:** `approval.resolved`, `tool.*`, `handoff.requested`, and the final `message.final` publish under the resume job's ID on the conversation's SSE stream (per-conversation `seq` is unaffected); the Backend correlates by `approval_id` in the event data.

### Post-approval tool failure

- Already implemented in the executor node: a failed Backend outcome (or raised execution fault) routes to `responder` with `handoff=tool_failed` — or `connector_not_connected` when the error code says so — emitting `handoff.requested` and the localized failure reply; success claims are structurally impossible on that path.
- Task 3.4's half is verification through the new seam: HTTP decision → resume job → runner → handoff events, with exactly one Backend tool call. The graph-level behavior is already covered by the Task 3.2 tests; the newly verified seam is `Command(resume=...)` driven through `run_graph_job` and the endpoint, which also satisfies Task 3.9's remaining post-approval verification item (`Execution Plan` row 3.9).

## 4. Delivery roadmap

### Slice 1 — Decision endpoint happy path (`seif/feat/3.4-approval-decision-resume`)

- [x] **Done** · **Depends on:** Tasks 3.2, 3.5 (done) · **Satisfies:** `AC-1`, `AC-2`, `AC-9`
- **Scope:** Add the approvals route and request/response schemas; mount the router; implement `resume_approval` (lookup → checkpoint verify → resume job → spawn → claim-finalize) with the approved-executes and rejected-executes-nothing outcomes; update the stale future-work comments in `message_service.py`.
- **Areas:** `src/felops/api/routes/approvals.py`, `src/felops/api/schemas/approvals.py`, `src/felops/api/main.py`, `src/felops/services/message_service.py`
- **Verification:** Route + service tests with a scripted LLM and recording fake connector (pause via a real message turn, then decide over HTTP): approved → one tool call with approver initiation, events on the bus, both jobs terminal; rejected → zero calls. Standard checks per `AGENTS.md`.

### Slice 2 — Guards, duplicates, and tool-failure handoff (`seif/feat/3.4-approval-decision-resume`)

- [x] **Done** · **Depends on:** Slice 1 · **Satisfies:** `AC-3`, `AC-4`, `AC-5`, `AC-6`, `AC-7`
- **Scope:** Map `404 approval_not_found` (unknown, cross-workspace, decided, checkpoint-mismatch) and `409 {job_id}` (concurrent duplicate); expired and revoked decisions through HTTP; post-approval Backend failure and `connector_not_connected` hand off end-to-end through the runner; auth/422 cases leave the approval pending and resumable; `note` bounds and storage.
- **Areas:** `src/felops/api/routes/approvals.py`, `src/felops/services/message_service.py`, `tests/unit/api/`, `tests/unit/services/`
- **Verification:** Unit tests per AC using the fake connector's failure modes and a mutable clock for expiry; concurrency test firing two decisions at one paused approval asserting a single resume job and single tool call.

### Slice 3 — Live verification and docs (`seif/feat/3.4-approval-decision-resume`)

- [x] **Done (#166)** · **Depends on:** Slice 2 · **Satisfies:** `AC-8` (live confirmation of `AC-1`–`AC-7`, `AC-9`, plus online DeepSeek Flash E2E across all 6 scenarios)
- **Scope:** Run the paused-then-restarted flow against real Postgres + mock Backend over HTTP (`test_approval_decision_live.py`), harden post-tool retry/fallback (`reasoner.py`), resume shutdown/cancellation (`message_service.py`), and container shutdown grace (`Dockerfile`, `docker-compose.yml`), validate live online HTTP/SSE + `SIGTERM` restart against DeepSeek Flash, Qdrant, and TEI, and update `docs/project-context.md`, `docs/tree.txt`, `ADR-0009`, and brief/plan records.
- **Areas:** `tests/integration/`, `src/felops/orchestrator/nodes/reasoner.py`, `src/felops/services/message_service.py`, `docker/Dockerfile`, `docker/docker-compose.yml`, `docs/project-context.md`, `docs/tree.txt`, `docs/work/3.4-approval-decision-endpoint/`
- **Verification:** `uv run pytest -m "not live"`, live Postgres suite (`uv run pytest tests/integration/test_approval_decision_live.py tests/integration/test_jobs_live.py -m live`), real DeepSeek Flash online HTTP/SSE E2E scenarios, `uv run ruff check .`, `uv run lint-imports`, `docker compose` config check, and `bash bin/check-agent-workflow.sh`.

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **Job/checkpoint split-brain:** A waiting job whose checkpoint is gone (or the reverse) would resume a non-interrupted thread. Mitigated by the checkpoint verification in step 2 of the flow; mismatch answers `404` and spawns nothing.
  - **Claim-finalize crash window:** Crashing after the paused job is marked `done` but before the graph consumes the decision strands the checkpoint pause. The window is milliseconds (post-spawn, pre-run) versus the whole resume duration for finalize-at-end; recovery of orphans is Task 5.8.
  - **Non-crash resume failures:** A finalize failure aborts the unstarted resume and leaves the pause retryable; a resume that fails before consuming the interrupt leaves the checkpoint pending, and the paused job's terminal status does not block a retry decision. Tests cover both paths.
  - **Duplicate decision after completion:** Returns `404`, not the resume `job_id` — a Backend that lost the first `202` must recover the resume ID from SSE events. Accepted and documented in the Key decisions; execution can never double-fire, and a post-insert checkpoint re-check closes the check-then-create race.
  - **Second approval in one resumed turn:** Handled by claim-finalize freeing the single-waiting slot before the run; covered by `test_second_approval_in_resumed_turn_reuses_the_pause_lifecycle` (`max_tool_steps > 1`).
  - **Design vs contract on idempotency:** Contract §5.2 specifies no `Idempotency-Key` header for this endpoint, and Design §7.1 line 474's `yes` denotes the `Async` column (line 458), not an idempotency requirement. No header is required; status guards and the tool's `idem_key` prevent double execution.
- **Deploy order:** Standard deploy (no pre-deploy steps). The Backend can start calling immediately; paused approvals created before deploy remain decidable after it.
- **Rollback:** Clean `git revert`. No schema or data change to unwind; approvals paused during the rollback window stay paused in their checkpoints and become decidable again on redeploy.
