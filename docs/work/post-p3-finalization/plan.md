# Implementation plan: Post-P3 finalization, live verification, and SDD sync

- **Status:** Done (merged in [#170](https://github.com/FelOps-platform/felops-ai/pull/170))
- **Created:** 2026-12-19 · **Task:** P3 integration finalization (Tasks 3.1–3.12) · **Issue:** None (relates to Tasks 2.4/3.4/3.8; [#40](https://github.com/FelOps-platform/felops-ai/issues/40) already closed as superseded) · **PR:** [#170](https://github.com/FelOps-platform/felops-ai/pull/170)

## 1. Goal & key decisions

Finalize Phase 3 (Tasks `3.1`–`3.12`) in one focused hardening and SDD-sync branch `gamal/finalize-phase-3` (modeled on PR [#129](https://github.com/FelOps-platform/felops-ai/pull/129) and PR [#161](https://github.com/FelOps-platform/felops-ai/pull/161)): verify every Phase 3 workflow live against the real Docker Compose stack (Postgres 16, Qdrant, TEI BGE-M3, Mock Backend, and live LLM), fix every confirmed cross-task gap, and bring all SDD documentation into sync with verified behavior.

- **Owning docs:** [`docs/project-context.md`](../../project-context.md), [`docs/new_version/Felops AI Repo — Execution Plan.md`](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [`docs/new_version/ai_system_design_and_architecture.md`](../../new_version/ai_system_design_and_architecture.md) (§6.5, §8.2, §8.5), [`docs/new_version/ai-service-contract.md`](../../new_version/ai-service-contract.md) (read-only boundary), [`docs/work/post-p3-finalization/phase-3-review-report.md`](phase-3-review-report.md).
- **Code blueprints:** `orchestrator/nodes/router.py`, `prompts/platform/planner.md`, `services/planner.py`, `adapters/vector/qdrant.py`, `tests/integration/test_approval_decision_live.py`, and unit tests for router, graph v2, planner, and Qdrant.
- **External assumptions:** Shared Backend contract changes (`ai-service-contract.md`) are NOT edited here; they are recorded under Backend coordination flags for joint update with `felops-backend`.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Branch scope | Confirmed Phase 3 live/static gap fixes + live E2E verification + SDD doc sync in one branch (`gamal/finalize-phase-3`) | Keeps the Phase 3 baseline cohesive and reviewable before Phase 4 starts, matching PR #161. |
| Order-status lookup routing | Route live EN/AR order/invoice/case status lookups (e.g. `"Where is my order #1042?"`, `"أين طلبي رقم #1042؟"`) to `task` → `planner`, while keeping policy/how-to questions on `question` | Aligns runtime behavior with Design §8.2 Steps 1–2 (`router` → `planner` → `plan.created` → `lookup_order`) without regressing any of the 40 `qa_seed.jsonl` policy questions. |
| Missing-args action phrasing | Clarify `prompts/platform/planner.md` and `_EMBEDDED_PLANNER_PROMPT` so matched tools with missing required args still emit a step with `"arguments": null` | Fixes Sara Ali Step 5 (`"send me the invoice"`) returning `task_fallback` refusal; downstream `reasoner` already handles `arguments: null` with a single clarifying question. |
| Planner transient errors | Add one bounded retry on `retryable=True` `LLMError` inside `Planner` within `timeout_seconds` | Matches `reasoner.py`'s existing single transient retry and prevents flaky single-blip `planner_error` fallbacks against live LLM providers. |
| Shared contract & P4+ items | Do not edit `ai-service-contract.md`; keep P4+ features (4.4 durable SSE, 5.8 crash recovery, 4.10 validation) deferred | Preserves Backend boundary discipline and Phase 3 scope. |

## 2. Contracts & pre-deploy prerequisites

### Dependencies & pre-deploy

- **New packages:** None.
- **Database / Qdrant / Compose changes:** None. Existing migrations `0001`–`0004` and `felops_teidata` volume remain unchanged.
- **Backend coordination flags (not edited here):**
  1. Contract §6.2 `POST /knowledge-sources/{id}/retry` requires non-blank `ref` in implementation (`422` when omitted) while Contract §6.2 still writes `"string | omitted"`.
  2. Contract §9 `ingestion.status` sends `seq: 0`, `conversation_id: null` on wire, ingest `job_id`, and `data` keys `{source_id, agent_id, status, chunks, error}`.
  3. Contract §9 `job.completed` sends `data: {"status": "done"}` (including silent runs) or `{"status": "failed", "error": "<code>"}`.
  4. Knowledge-source error codes and strict validation (`409 source_agent_mismatch`, `source_metadata_mismatch`, `source_not_failed`, `502 vector_store_unavailable`, `503 ingestion_not_configured`, sanitized `422`).
  5. Real Backend `GET /catalog?full=true` 8-field shape and Postgres catalog persistence deferral (ADR-0008).

## 3. Technical design & invariants

- **Routing (`router.py`):** Explicit live lookup questions asking about a specific customer order, invoice, or support case status (EN + AR) route to `task` so `planner` owns `plan.created` and tool dispatch, while general policy/how-to questions (`"How can I track my order?"`, `"Where do you ship?"`, all 40 `qa_seed.jsonl` entries) stay `question`.
- **Planning (`prompts/platform/planner.md`, `services/planner.py`):** When an effective tool matches the requested action but required arguments are missing from conversation history, the planner emits the step with `"arguments": null` so `reasoner` asks one concise clarifying question rather than emitting `{"steps": []}` (`task_fallback`). `Planner.plan()` retries once on a transient `retryable=True` `LLMError` while honoring `timeout_seconds`.
- **Qdrant (`adapters/vector/qdrant.py`):** `_ensure_collection` treats a concurrent `409` / already-exists conflict from `create_collection` as idempotent after verifying the collection now exists, preventing spurious `upsert_failed` errors under concurrent startup.
- **Live approval + post-approval failure tests (Task 3.4) (`tests/integration/test_approval_decision_live.py`):** Updated `ScriptedLLM` scripts to work through the real `Planner v0` + `Reasoner` + `ApprovalGate` + `Executor` path wired by `init_container`, and explicitly verifies both post-approval `connector_not_connected` AND `provider_error` (`handoff=tool_failed`) live against Postgres + HTTP mock backend (covering the folded `3.9` post-approval failure checks on top of the existing `2.4`/`3.8` handoff).
- **SDD sync:** `docs/project-context.md`, `docs/tree.txt`, `docs/work/2.7-document-parsers/`, `docs/work/3.11-ingestion-status/`, `docs/work/3.12-heading-aware-chunking/review-pr-169.md`, and `docs/work/post-p3-finalization/phase-3-review-report.md` all reflect verified runtime state.

## 4. Delivery roadmap

### Confirmed gaps fixed in this PR

| ID | Severity | Finding | Slice | Status |
| --- | --- | --- | --- | --- |
| G-1 | High | `test_approval_decision_live.py` fails deterministically against `Planner v0` auto-wiring; post-approval `tool_failed` (`provider_error`) not separately asserted | Slice B | Done (`9879cd1`) |
| G-2 | High | `router.py` classifies EN/AR live order-status lookups (`"Where is my order #1042?"`, `"أين طلبي رقم #1042؟"`) as `question`, bypassing `planner` and `plan.created` (Design §8.2) | Slice A | Done (`e3ffdb5`, `c1d7ee9`) |
| G-3 | High | Short phrasing `"send me the invoice"` yields `{"steps": []}` → `task_fallback` refusal instead of emitting `arguments: null` for clarification | Slice A | Done (`e3ffdb5`) |
| G-4 | Medium | `Planner` has no single transient retry on `retryable=True` `LLMError` (unlike `reasoner.py`), causing flaky `planner_error` fallbacks live | Slice A | Done (`e3ffdb5`) |
| G-5 | Medium | `QdrantVectorStore._ensure_collection` fails non-retryably on concurrent `409` collection-creation race | Slice B | Done (`9879cd1`) |
| G-6 | Medium | SDD drift: Task `3.9` verification note vs status (row alignment to `Superseded` happens in this follow-up doc update/PR), stale `docs/tree.txt`, `2.7` still `In Progress`, `3.11` stale 3.10 deferral note, `3.12` review absolute local paths, single-replica lock note | Slice C | Done (3.9 row aligned in follow-up doc update) |

### Verification evidence (2026-12-19)

- **Offline suite:** `uv run ruff check .` passed; `uv run lint-imports` passed (`7` kept, `0` broken across `183` files); `docker compose -f docker/docker-compose.yml --env-file /dev/null config --quiet` passed; `bash bin/check-agent-workflow.sh` passed; `uv run pytest -m "not live"` passed (`2850 passed, 2 skipped, 50 deselected`, plus 1 CPU-contention timing flake in `test_messages.py::test_second_turn_keeps_checkpointed_history` that passed `26/26` in `2.43s` on immediate rerun).
- **Live pytest suites (8/8 against local Postgres 16, Qdrant, TEI BGE-M3, Mock Backend, and live LLM):** `40 passed, 0 failed, 0 skipped` in `71.23s` (`test_postgres_checkpointer_live.py` `6/6`, `test_jobs_live.py` `4/4`, `test_approval_gate_live.py` `4/4`, `test_approval_decision_live.py` `3/3`, `test_postgres_ledger_live.py` `5/5`, `test_planner_v0_live.py` `9/9`, `test_knowledge_sources_live.py` `3/3`, `test_ingestion_qdrant.py` `6/6`). After final review polish edits, rebuilt `api` and re-ran `test_approval_decision_live.py` + `test_planner_v0_live.py` (`12/12 passed` in `51.03s`).
- **Live Docker Compose stack (`S1`–`S9` passed behaviorally, real `api` restart, `S10` 1 non-fatal recovered `reasoner` invalid-JSON warning on `ws=999` empty-RAG query):** Full details and plain-English explanation are in [`phase-3-review-report.md`](phase-3-review-report.md).

### Verified intentional / deferred (not defects)

| Item | Reason / Owner |
| --- | --- |
| Single-delta widget reply when tools are offered (`reasoner.py:887`) | Intentional safety hold so gated JSON never leaks before `finish_reason == "tool_calls"` |
| `EventBus` in-process `seq` reset across `api` restart | Known P4 gap — durable Postgres events table & `Last-Event-ID` replay is Task `4.4` |
| Orphaned `queued`/`running` jobs or `processing` sources after crash | Known P5 gap — startup recovery is Task `5.8` |
| Per-source `asyncio.Lock` single-replica ingestion serialization | Matches Execution Plan §1 single-process V1; documented in `project-context.md` |
| Retried source retaining original `source_name` metadata | Intentional: `retry` refreshes only expired `ref` URL for the same logical source |
| Mock backend dev helpers (`POST /catalog/push`, `GET/DELETE /webhooks/ai`) | Dev-only mock server, not production API surface |

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **Router pattern over-matching policy questions:** Guarded by running all 40 EN+AR `qa_seed.jsonl` questions plus explicit policy regression cases (`"How can I track my order?"`, `"Where do you ship?"`, `"What is your return policy?"`) in `test_router_node.py`.
  - **Planner emitting steps for truly unsupported actions:** Prompt explicitly keeps `{"steps": []}` when no listed effective tool matches the action; tested live and in unit tests.
  - **Live LLM non-determinism:** Verified across fresh live runs on the real Compose stack (EN + AR, Sara Ali Steps 1–11 across restart, short-phrasing clarification, rejection, revocation, 2-step plan, RAG, workspace isolation).
- **Deploy order:** Standard deploy; no migrations or config changes required.
- **Rollback:** Clean `git revert` on branch commits; no schema or persisted-data format changes.
