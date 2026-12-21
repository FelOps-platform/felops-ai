# Phase 3 Integration Review & Fix Report

- **Branch:** `gamal/finalize-phase-3` (based on `dev` at `38814f9`; merged as PR #170, commit `6729540`)
- **Date:** 2026-12-19
- **Plan:** [plan.md](plan.md)
- **Goal checked:** Connect and verify all Phase 3 tasks (`3.1`–`3.12`) live against real Postgres 16, Qdrant, TEI `BAAI/bge-m3` (reusing the cached volume), Mock Backend, SSE streams, webhooks, a live LLM, and a real `api` container restart.

---

## 1. What Phase 3 Does & How All 12 Tasks Connect

Phase 3 delivers the full **Sara Ali end-to-end flow** (Design §8.2): a customer can ask about an order, ask for a sensitive action (like sending an invoice), wait while a human approves or rejects it — **even if the AI Service restarts in the middle** — and receive a safe, verified final answer while the Backend receives every status webhook and knowledge documents stay durable and heading-indexed.

```mermaid
flowchart LR
  B["Backend / Mock Backend"] -->|"POST /messages"| MS["MessageService + Jobs (3.5)"]
  B -->|"POST /knowledge-sources, /retry, DELETE"| KS["KnowledgeSourceService (3.11)"]
  KS --> HC["HeadingAwareChunker (3.12)"]
  HC --> QD["Qdrant + TEI BGE-M3"]
  KS -->|"ingestion.status webhook"| WH["BackendWebhookSender (3.10)"]
  MS --> G["Router -> Planner (3.8) -> Reasoner"]
  G --> TS["tool_selector -> Policy v1 (3.3)"]
  TS -->|"ALLOW"| EX["Executor + Ledger (3.6)"]
  TS -->|"REQUIRE_APPROVAL"| AG["approval_request -> approval_gate (3.2)"]
  AG -->|"approved"| EX
  AG --> PG["Postgres Checkpointer (3.1)"]
  AG -->|"approval.required webhook"| WH
  B -->|"POST /approvals/{id}/decision"| RS["Resume Flow (3.4)"]
  RS --> AG
  EX -->|"Backend tools/call"| B
  EX -->|"failed -> tool_failed (2.4 / 3.8)"| RESP["Responder (never claims success)"]
  MS -->|"job.completed webhook"| WH
```

| Task | What it does | Status after this review |
| --- | --- | --- |
| **3.1** | Shared Postgres pool, SQL migrations (`0001`–`0004`), and LangGraph checkpoint saver | Live-verified across real `api` restart |
| **3.2** | Two-node `approval_request` → `approval_gate` pause/interrupt with fail-closed checks | Live-verified (approve, reject, expire, revoke) |
| **3.3** | Policy v1 (`requires_approval` rule) | Live-verified |
| **3.4** | `POST /approvals/{id}/decision` resume endpoint and pause unlocking | Live-verified after restart + duplicate `404` |
| **3.5** | Postgres `jobs` table + `GET /jobs/{id}` (`waiting_approval`, `409` concurrency guard) | Live-verified |
| **3.6** | Postgres `idempotency_ledger` in the executor | Live-verified (rows persisted for reads & writes) |
| **3.7** | Verifier v0 | Superseded (verification moved to Backend per ADR-0004) |
| **3.8** | Bounded Planner v0 (max 2 steps, pause-safe duration budget, `plan.created`) | Fixed (`G-2`, `G-3`, `G-4`) and live-verified |
| **3.9** | Tool failure path (`handoff=tool_failed` / `connector_not_connected`, never claims success) | Superseded — folded into 2.4 (#155), 3.4 (#166), 3.8 (#165), and 5.3 (post-approval failure test updated & expanded in #170) |
| **3.10** | `BackendWebhookSender` (`job.completed`, `approval.required`, `ingestion.status`) | Live-verified against mock sink |
| **3.11** | Durable Postgres ingestion status machine, retry, delete, agent purge & dedupe | Live-verified across all source types |
| **3.12** | Heading-aware chunking (`heading-v1`) with `heading` and `heading_path` metadata | Live-verified in Qdrant |

---

## 2. Points Found & How Each Was Fixed

We ran two parallel audits first — a **live online audit** (`antigravity`) against the real running stack and a **static seam + SDD audit** (`opencode`) across all Phase 3 code and docs — then fixed every confirmed gap in isolated child worktrees and re-verified everything live.

### G-1 (High) — Live approval integration test broke after Planner v0 was wired in
- **What we found:** `tests/integration/test_approval_decision_live.py` failed deterministically (both tests errored out before even pausing for approval). Its fake LLM script returned a raw tool call directly, which worked before Task `3.8`, but now `Planner v0` runs first and rejects `tool_calls` as invalid planner output. Also, post-approval `provider_error` (`tool_failed`) was not separately tested live.
- **Why it mattered:** The main end-to-end live approval test was broken, hiding whether post-approval resume and Task `3.4`'s post-approval failure checks (folded from superseded `3.9`) actually passed together with `Planner v0`.
- **How we fixed it (`9879cd1`):** Updated `tests/integration/test_approval_decision_live.py` to return real Planner JSON steps via `raw_step(...)`, assert `plan.created` on pause (and no duplicate on resume), and added `test_live_http_approval_decision_post_approval_provider_error_handoff` so BOTH post-approval `connector_not_connected` and `provider_error` (`handoff=tool_failed`, plan marked failed, no replan, never claims success) pass live against Postgres + HTTP mock backend.

### G-2 (High) — Order-status questions bypassed the planner
- **What we found:** Live runs showed `"Where is my order #1042?"` and `"أين طلبي رقم #1042؟"` routed to `question` instead of `task`. They skipped `planner`, never emitted `plan.created`, and pulled 5 unrelated KB chunks before calling `lookup_order`. Meanwhile `"check my order #1042"` went through `planner` cleanly.
- **Why it mattered:** Design §8.2 Steps 1–2 explicitly expect Sara's `"Where is my order #1042?"` to go through the planner and emit `plan.created`.
- **How we fixed it (`e3ffdb5`, `c1d7ee9`):** Added focused EN + AR live status-lookup patterns in `src/felops/orchestrator/nodes/router.py` covering customer-specific order, invoice, case, and ticket lookups (`"Where is my order #1042?"`, `"What is the status of invoice INV-2210?"`, `"أين طلبي رقم #1042؟"`, `"وين طلبي؟"`, `"ما حالة طلبي؟"`, etc.). Policy and how-to questions (`"How can I track my order?"`, `"Where do you ship?"`, and all 40 EN/AR `qa_seed.jsonl` questions) stay on `question`. Updated affected router, graph v2, SSE, and envelope tests.

### G-3 (High) — Short request `"send me the invoice"` refused instead of asking for details
- **What we found:** When Sara typed `"send me the invoice"` (missing `invoice_number`, `amount`, and `recipient_email`), the live LLM planner returned an empty plan `{"steps": []}`. That caused the responder to reply `"I can't perform that action automatically yet. Please contact support..."` instead of asking for the missing details.
- **Why it mattered:** That is the exact wording in Design §8.2 Step 5. A real customer should be asked for the missing invoice number/email/amount, not told the assistant cannot send invoices.
- **How we fixed it (`e3ffdb5`):** Updated both `prompts/platform/planner.md` and `_EMBEDDED_PLANNER_PROMPT` in `src/felops/services/planner.py` so the rule is unmistakable: when a listed effective tool matches the requested action, ALWAYS emit that step with `"arguments": null` whenever required details are missing (so `reasoner` asks one concise clarifying question). Return `{"steps": []}` only when NO effective tool matches the request at all.
- **Live proof after fix:** `"send me the invoice"` now emits `plan.created` (`send_invoice`) and replies asking for the invoice number, amount, and recipient email.

### G-4 (Medium) — Planner had no single retry on transient LLM blips
- **What we found:** During the first live pytest run, `test_planner_v0_live.py::test_live_7_arabic_task_plan` failed once when the upstream LLM returned a transient retryable error. `reasoner.py` already retries once on `retryable=True` `LLMError`, while `Planner` failed straight away.
- **Why it mattered:** A single network or provider hiccup could drop a customer into a `low_confidence` fallback unnecessarily.
- **How we fixed it (`e3ffdb5`):** Added one bounded retry (`_RETRY_BACKOFF_SECONDS = 0.05`) on `retryable=True` `LLMError` inside `Planner._complete_with_json_fallback` (strictly inside the existing `timeout_seconds` budget; non-retryable errors still fail immediately), plus 3 unit tests in `tests/unit/orchestrator/test_planner_v0.py`.

### G-5 (Medium) — Qdrant first-time collection creation could fail on a concurrent race
- **What we found:** Static review found that in `src/felops/adapters/vector/qdrant.py`, if two workers race to create the collection on a fresh Qdrant instance, the second call can get HTTP `409 Conflict` ("already exists") and fail non-retryably.
- **Why it mattered:** Concurrent startups or first-ever ingestions could fail even though the collection was just created cleanly by the other caller.
- **How we fixed it (`9879cd1`):** Wrapped `create_collection` in `_ensure_collection` to catch HTTP `409` conflicts, re-check `collection_exists`, and continue cleanly to payload index creation when the collection exists (still re-raising non-409 errors or 409s where the collection is still missing). Added 4 unit tests in `tests/unit/adapters/test_qdrant_vector_store.py`.

### G-6 (Medium) — Out-of-date SDD docs
- **What we found:** Several docs drifted behind merged code:
  - `#40` (Task `3.9`) was already closed as `Superseded` (folded into `2.4`, `3.4`, `3.8`, and `5.3`; aligned in the follow-up doc update).
  - `docs/tree.txt` missed `0004_knowledge_sources.sql`, `adapters/postgres/knowledge_sources.py`, `ports/knowledge_sources.py`, `heading_chunker.py`, `fingerprint.py`, `retrieval_heading_v1.json`, and work folders `3.11`/`3.12`.
  - `docs/work/2.7-document-parsers/{brief,plan}.md` still said `In Progress`.
  - `docs/work/3.11-ingestion-status/{brief,plan}.md` still said Task `3.10` webhook sink receipt was deferred.
  - `docs/work/3.12-heading-aware-chunking/review-pr-169.md` contained machine-specific `file:///home/gamal/orca/...` links and needed a clear resolved-verdict header above the original `Changes Requested` text.
- **How we fixed it:** Updated all of those SDD docs in Slice C, added the single-replica ingestion lock note to `docs/project-context.md`, and created this report + [plan.md](plan.md).

---

## 3. Behaviors Checked That Are Intentional or Deferred (Not Phase 3 Bugs)

| Behavior observed live / statically | Why it is OK right now |
| --- | --- |
| Single `message.delta` chunk on direct reasoner replies when tools are offered | Intentional safety hold (`reasoner.py`): prevents leaking JSON before knowing if the model chose `tool_calls`. |
| `EventBus` sequence numbers reset to `1` after an `api` restart | Expected in V1: SSE replay is in-memory. Durable Postgres events & `Last-Event-ID` replay is **Task 4.4**. |
| Retried source keeps its original `source_name` in citations | Intentional: `POST .../retry` refreshes only the expired `ref` URL for the same logical source. |
| Orphaned `queued`/`running` jobs or `processing` sources after an abrupt crash | Known gap scheduled for **Task 5.8** (startup recovery). |
| Per-source `asyncio.Lock` only serializes inside one process | Matches Execution Plan §1 single-process V1; noted in `docs/project-context.md` Known gaps. |
| Mock backend dev helpers (`POST /catalog/push`, `GET/DELETE /webhooks/ai`) are unauthenticated | Local dev mock only, not part of the production API. |
| Turn 2 of `9243` (after G-3 clarification) skipped its own `plan.created` and went via `retrieval.completed` → `approval.required` | LLM + deterministic router chose `question` on the raw details message (`"Invoice INV-2210, amount 349 AED..."`), yet still safely paused at `approval.required` with full fail-closed checks. LLM router arrives in **Task 4.7**. |
| Single recovered `WARNING: reasoner stream contained invalid JSON` on `ws=999` empty-RAG query | Isolated LLM formatting blip on zero-chunk query; recovered cleanly to `handoff.requested (low_confidence)` and `job done` with zero leaks. |

---

## 4. Backend Coordination Flags (Contract File Untouched)

`docs/new_version/ai-service-contract.md` was **not edited** here (it is shared with `felops-backend`). Coordinate these items jointly with the Backend team:

1. **Retry `ref` (Contract §6.2):** The AI Service requires a non-blank `{"ref": "..."}` on `POST .../knowledge-sources/{id}/retry` (`422` if omitted); Contract §6.2 still says `"string | omitted"`.
2. **`ingestion.status` envelope (Contract §9):** Sent with `seq: 0`, `conversation_id: null` on wire, ingest `job_id`, and `data` keys `{source_id, agent_id, status, chunks, error}`.
3. **`job.completed` payload (Contract §9):** Sent with `{"status": "done"}` (including silent runs) or `{"status": "failed", "error": "<code>"}`.
4. **Knowledge-source error codes & validation (Contract §6):** `404 source_not_found`, `409 source_not_failed` / `source_agent_mismatch` / `source_metadata_mismatch`, `502 vector_store_unavailable`, `503 ingestion_not_configured`, and sanitized `422` (never echoing `ref`).
5. **Catalog shape & persistence:** Real Backend `GET /catalog?full=true` 8-field shape and Postgres catalog persistence deferral ([ADR-0008](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md)) still need Backend confirmation.

---

## 5. Live Online Verification Results (Rebuilt Stack, 2026-12-19)

The stack ran with real Postgres 16 (migrations `0001`–`0004`), Qdrant, TEI `BAAI/bge-m3` (reusing cached weights from `felops_teidata` with zero redownload), Mock Backend, and the live LLM configured in `.env`.

### Live Docker Compose Scenarios (`S1`–`S10`)

| # | Scenario | Result | Key evidence |
| --- | --- | --- | --- |
| **S1** | Auth, health, catalog push & validate | **PASS** | `/health` `200`, bad token `401`, `/catalog/push` `200 {applied: true}` (6 tools), `config:validate` `200 valid: true` (5 effective tools), migrations `1..4`. |
| **S2** | Ingestion, heading metadata, dedupe, fail+retry, delete & purge | **PASS** | Inline MD `9201` `202 -> ready` (3 chunks in Qdrant with `heading`, `heading_path`, prefixed text); `ingestion.status` webhooks (`processing` + `ready`, int IDs, null `conversation_id`, matching ingest `job_id`); dedupe preserved 3 chunks; `404` source failed (`fetch_failed`) and retried to `ready` (5 chunks); delete `9203` & purge agent `9922` returned `204` (`0` DB & Qdrant rows). |
| **S3** | Fix G-2: `"Where is my order #1042?"` (EN) & `"أين طلبي رقم #1042؟"` (AR) | **PASS** | Both emitted `plan.created(lookup_order)` → `tool.started` → `tool.completed` → streamed deltas → `message.final` (`TRK8812`, EN/AR) → `job.completed`; `Idempotency-Key` replay returned same `job_id`; Postgres `idempotency_ledger` recorded the call. |
| **S4** | Fix G-3: short phrasing `"send me the invoice"` | **PASS** | Turn 1 emitted `plan.created(send_invoice)` and asked for invoice number, amount, and email (no refusal disclaimer). Turn 2 paused cleanly at `waiting_approval` with `approval.required` SSE + webhook and no premature `job.completed`. |
| **S5** | Full Sara Ali pause → **real `api` restart** → approve → follow-up | **PASS** | Turn 2 paused (`waiting_approval`, `409` on concurrent message, `approval.required` webhook, no `job.completed`). After `docker compose restart api` (`7.07s` to healthy): still `waiting_approval` and `409`. Approve (`mem_77`) resumed cleanly: `approval.resolved`, `tool.started`/`tool.completed` (`initiated_by="mem_77"`), `INV-2210` confirmed, `job.completed` webhook for resume job ONLY, ledger recorded `send_invoice`, duplicate decision `404`, Turn 3 answered `TRK8812`. |
| **S6** | Approval rejection & tool revocation (`locale: "en"`) | **PASS** | Rejection (`9245`) and revocation (`9246`, `send_invoice` removed) both emitted `approval.resolved(rejected)`, ran zero tools, returned English refusal replies, and finished `done` (Arabic refusal copy is covered by unit tests). |
| **S7** | Multi-step 2-step plan (`lookup_order` + `create_case`) | **PASS** | `plan.created` had 2 steps; both succeeded (`Order #1042 · shipped`, `Case CASE-5512 · open · high`); final message cited both `TRK8812` and `CASE-5512`. |
| **S8** | EN + AR policy RAG & WhatsApp non-streaming | **PASS** | EN widget `"What is your return policy?"` stayed `question` (no `plan.created`, 5 chunks, grounded citations). AR WhatsApp `"ما هي سياسة الإرجاع؟"` stayed `question`, replied in Arabic, emitted `0` `message.delta` frames, and delivered `message.final` + `job.completed`. |
| **S9** | Workspace isolation (`ws=999`) | **PASS** | Cross-workspace job GET, live/resolved approval decision, and knowledge source GET all returned `404`; RAG query returned `0` chunks with zero leaked text. |
| **S10** | `api` container log check | **WARN (1 recovered line)** | 320 log lines total; 1 recovered `WARNING: reasoner stream contained invalid JSON` on `ws=999` empty-RAG query (`9251`). Zero errors or tracebacks. |

### Live Integration Pytest Suites (All 8 Suites — 40/40 Passed)

| Suite | Result |
| --- | --- |
| `tests/integration/test_postgres_checkpointer_live.py` | **6/6 passed** |
| `tests/integration/test_jobs_live.py` | **4/4 passed** |
| `tests/integration/test_approval_gate_live.py` | **4/4 passed** |
| `tests/integration/test_approval_decision_live.py` (incl. new post-approval `provider_error` test covering Task 3.4's folded failure check) | **3/3 passed** |
| `tests/integration/test_postgres_ledger_live.py` | **5/5 passed** |
| `tests/integration/test_planner_v0_live.py` | **9/9 passed** |
| `tests/integration/test_knowledge_sources_live.py` | **3/3 passed** |
| `tests/integration/test_ingestion_qdrant.py` | **6/6 passed** |
| **Total** | **40 passed, 0 failed, 0 skipped** (`71.23s`) |

---

## 6. Offline Checks & Fresh-Eyes Review

### Offline CI Checks & Post-Polish Verification
- `uv run ruff check .` — **passed**
- `uv run lint-imports` — **7 kept, 0 broken** (`183` files, `929` dependencies)
- `docker compose -f docker/docker-compose.yml --env-file /dev/null config --quiet` — **passed**
- `bash bin/check-agent-workflow.sh` — **passed**
- `uv run pytest -m "not live"` — **`2850 passed, 2 skipped, 50 deselected`** (1 CPU-contention timing flake in `test_messages.py::test_second_turn_keeps_checkpointed_history` during concurrent Docker build; passed **`26/26`** in `2.43s` on immediate rerun)
- Post-polish targeted live re-run (after rebuilding `api`): `test_approval_decision_live.py` (`3/3`) + `test_planner_v0_live.py` (`9/9`) — **`12 passed, 0 failed` in `51.03s`**

### Fresh-Eyes Review Sign-Off
Two independent read-only cross-provider Orca review workers reviewed the full diff and live evidence (neither implemented the code they reviewed):

- **Reviewer 1 (`antigravity`, `ctx_1f70539e371a` — Slice A + report + invariants):** **`PASS WITH MINOR NOTES`** (0 Critical, 0 Major). Re-verified all 5 CI/harness checks and cross-checked S1–S10 claims against `live_p3_reverify_results.json`. Minor polish notes applied:
  1. `src/felops/services/planner.py`: replaced nested retry/fallback helpers with one bounded loop so a transient retry after `json_validate_failed` reuses `json_mode=False` (max 3 calls), plus unit test `test_planner_transient_retry_reuses_downgraded_json_mode`.
  2. `src/felops/orchestrator/nodes/router.py`: added EN policy/meta noun exclusions, removed optional `?` on Arabic feminine noun suffixes, and allowed optional leading Arabic greetings before `ما حالة`, plus matching unit tests.
  3. This report: added `AG -->|"approved"| EX` to the Mermaid diagram and clarified S6 ran in `locale: "en"`.
- **Reviewer 2 (`opencode`, `ctx_e1e96f097b9d` — Slice B + SDD sync + full diff):** **`PASS WITH MINOR NOTES`** (0 Critical, 0 Major). Confirmed `ai-service-contract.md`, `pyproject.toml`, `uv.lock`, `.env`, and `docker/.env` are untouched, zero secrets/stray files, every `docs/tree.txt` entry exists, and every link in `review-pr-169.md` is valid and repo-relative. Minor polish notes applied:
  1. `docs/project-context.md`: restored `(or to responder if tools are unavailable).` sentence ending and updated the Execution Plan progress date to `19 December 2026`.
  2. `tests/integration/test_jobs_live.py`: `_cleanup_workspaces` now also deletes `idempotency_ledger` rows created by live tests.
  3. This report: filled in this sign-off section.
