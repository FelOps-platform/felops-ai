# Task 4.7 Overview — Router v1 (Small-LLM Intent)

- **Branch:** `gamal/feature/4.7-router-v1`
- **Issue:** [#50](https://github.com/FelOps-platform/felops-ai/issues/50)
- **Specs & Decisions:** [brief.md](brief.md) · [plan.md](plan.md) · [ADR-0013](../../adr/ADR-0013-small-llm-intent-router-v1.md)

## 1. Why Task 4.7 Is Critical

Every incoming customer turn passes through `router` before the graph decides whether to stay silent, greet, run knowledge retrieval (`RAG`), launch the `planner`/tool pipeline, or hand off to a human specialist. A routing mistake cascades immediately:

- Sending a live order-lookup request or Arabic dialect complaint to `question` traps the customer in RAG policy answers instead of calling `lookup_order`.
- Sending a general policy question ("Does a human review refunds?") to `assistance_requested` prematurely escalates a self-service question to human ops.
- Dropping conversation context on short multi-turn replies (`"#1042"`, `"INV-2210"`, `"Yes, go ahead"`) breaks tool workflows mid-conversation.
- Letting a slow, broken, or manipulated router LLM stall or hijack a turn threatens availability and safety across the whole service.

Task `4.7` replaces the P1 deterministic regex rule table with a bounded, injection-hardened small-LLM classifier while keeping the audited EN/AR rules as a zero-downtime fallback. It also establishes the reusable port/framing pattern for Task `10.1` (`sub_agent_selector`).

## 2. Architecture & Design

```mermaid
flowchart LR
  IN["guardrails_in"] --> R["router node\n(orchestrator/nodes/router.py)"]
  R -->|"human_control / closed\n(0 LLM, 0 prompt calls)"| END1["END (silent)"]
  R -->|"empty / blank\n(0 LLM, 0 prompt calls)"| RS["responder"]
  R -->|"active non-empty turn"| PORT["IntentRouterPort\n(ports/router.py)"]
  PORT --> SVC["LLMIntentRouter\n(services/router.py)"]
  SVC -->|"timeout / error / invalid JSON"| FB["Deterministic EN+AR rules\n(domain/router.py)"]
  SVC -->|"LLM JSON ok"| OUT["4 intents:\nquestion | task | greeting | assistance_requested"]
  FB --> OUT
  OUT -->|"question"| RT["retriever"]
  OUT -->|"task"| PL["planner"]
  OUT -->|"greeting"| RS
  OUT -->|"assistance_requested\n(+ handoff)"| RS
```

### Core architectural decisions ([ADR-0013](../../adr/ADR-0013-small-llm-intent-router-v1.md))

- **Strict Ports & Adapters separation:** Following Planner v0 ([ADR-0010](../../adr/ADR-0010-bounded-planner-v0-port-and-hybrid-dispatch.md)), `domain/router.py` holds pure Pydantic DTOs and shared helpers with zero framework/vendor imports; `ports/router.py` defines `IntentRouterPort`; `services/router.py` implements `LLMIntentRouter`; `orchestrator/nodes/router.py` imports only `domain/` and `ports/`. All 7 `import-linter` contracts remain intact.
- **Single deterministic rule source:** The audited P1 EN/AR rules moved once into `domain/router.py` so the legacy sync path, `LLMIntentRouter` fallback, and node-level crash fallback share identical logic with zero drift.
- **Four-intent taxonomy:** Extending the router prompt with `assistance_requested` (alongside `question`, `task`, `greeting`) captures natural/dialect human-handoff requests without relying solely on regexes, while preserving the existing graph state mapping (`route="greeting"` + `handoff=HandoffReason.ASSISTANCE_REQUESTED`) and zero Backend contract changes.
- **XML-framed single classification payload:** History and latest customer input are sent inside one framed `user` message (`<recent_history>` and `<latest_customer_message>`) rather than raw chat-continuation turns. Linear-time escaping neutralizes opening/closing and unclosed frame tags before truncation, defending against prompt injection and quadratic regex backtracking.
- **Bounded reliability & sanitized observability:** Every active call uses `temperature=0.0`, `timeout_seconds=5.0`, `max_tokens=256`, optional `router.model` override, one `json_validate_failed` downgrade, one transient retry inside the timeout budget, and strict duplicate-key-free single-key JSON parsing. Failure at any layer falls back deterministically, propagates `asyncio.CancelledError`, never emits uncontracted router trace events, and logs only control-char-escaped metadata (never raw customer text or raw LLM output).
- **Safe rollout & instant rollback:** `build_graph()` keeps `intent_router=None` as its default so existing unit/scripted tests stay isolated, while `init_container()` auto-wires `LLMIntentRouter` when an LLM is configured and `router.enabled=True`. Operators can tune or disable LLM routing at runtime via `ROUTER__*` env vars (`ROUTER__ENABLED=false`) with zero code changes or migrations.
- **ADR numbering coordination:** Reserved `ADR-0012` for open PR `#176` (Task `4.6`) and recorded Task `4.7` in `ADR-0013`.

## 3. Spec-Driven Development & Multi-Agent Orchestration

Task `4.7` followed **SDD** (`plan -> implement -> review`) under Orca orchestration (`run_202f19306c06`), keeping [brief.md](brief.md), [plan.md](plan.md), [ADR-0013](../../adr/ADR-0013-small-llm-intent-router-v1.md), and [project-context.md](../../project-context.md) updated after every step.

### Delivery slices and provider routing

| Stage | Provider | Scope | Coordinator review outcome |
| --- | --- | --- | --- |
| Slice 1 | `codex` (simple) | Domain DTOs, extracted deterministic classifier, `IntentRouterPort`, unit tests | Verified exact regex/constant parity against P1 router; accepted on first pass. |
| Slice 2 | `antigravity` (complex) | 4-intent prompt template, `LLMIntentRouter`, 66-case EN/AR benchmark, unit tests | Caught quadratic backtracking + unclosed-tag scan in `_XML_FRAME_TAG_RE`; returned to same worker, hardened to linear time with regression tests. |
| Slice 3 | `antigravity` (complex) | `router` node upgrade, `build_graph()` wiring, unit & Graph v2 E2E tests | Verified zero `services/` imports, silent/empty short-circuits, history handling, and sync compatibility; accepted. |
| Slice 4 | `opencode` (moderate) | `RouterSettings`, `config/default.yaml`, `Container` DI, scripted-LLM alignment | Worker caught an existing `ScriptedLLM` regression in `test_event_envelopes.py`; scope expanded and resolved cleanly. |
| Slice 5 | `antigravity` + Coordinator | `test_router_v1_live.py`, live DeepSeek benchmark, real TCP `uvicorn` walkthrough | Live test caught `deepseek-flash` truncating `ar_tricky_01` at `max_tokens=64`; bumped default to `256` (`le=1024`) via `opencode` and tightened assertion to `0` fallbacks. |
| Fresh Review | Independent `antigravity` | Read-only audit of all 24 modified/new files | Returned **Changes requested** (`0 P0, 1 P1, 3 P2, 3 Nits`). |
| Fix Wave 1 | `codex` (simple) | Shared `sanitize_log_value` in `domain/router.py` + `ROUTER__` isolation in `test_settings.py` | Accepted (`168 passed`). |
| Fix Wave 2 | `antigravity` (complex) | `PromptStore` crash fallback (`P1`), honest `prompt_versions` on fallback (`P1`), live savepoints & timeout delegate (`P2`), `CancelledError` tests & docstrings (`Nits`) | Accepted and re-verified across full offline CI + live stack. |

### What the fresh-eyes review caught

1. **P1 — Fail-safe gap & inaccurate `prompt_versions` on `PromptStore` failure:** `_resolve_router_prompt()` originally caught only `PromptNotFound`, and `router_node`'s crash handler re-called `_resolve_router_version()`. A broken `PromptStore` could crash twice and stamp a misleading `prompt_versions["router"]` when deterministic fallback ran. Fixed in both layers.
2. **P2 — Unawaited-coroutine warning in live timeout test:** Cancelling `litellm.acompletion()` at `0.0001s` interrupted executor setup and triggered an upstream `RuntimeWarning`. Switched to a small sleeping async delegate with `timeout_seconds=0.05` so cancellation lands cleanly on an awaited coroutine.
3. **P2 — Aborted Postgres transaction in live cleanup:** Added per-`DELETE` savepoints so `UndefinedTable` cannot poison later deletes.
4. **P2 — Missing `ROUTER__` env cleanup in `test_settings.py`:** Added `"ROUTER__"` to `_ENV_PREFIXES`.
5. **Nits:** Centralized `sanitize_log_value` in `domain/router.py`, added `CancelledError` propagation unit tests, aligned doc wording to "opening/closing XML frame-tag escaping", replaced a swallowed cleanup assert with warnings, and refreshed `test_router_node.py`'s docstring.

## 4. Verification & Live Online Test Results

### Offline CI suite (post-fix)

| Check | Result |
| --- | --- |
| `uv run ruff check .` | All checks passed |
| `uv run lint-imports` | **7 kept, 0 broken** (192 files, 1021 dependencies) |
| `uv run pytest -m "not live"` | **3155 passed, 34 skipped, 58 deselected** (56.30s) |
| `docker compose ... config --quiet` | Passed |
| `bash bin/check-agent-workflow.sh` | Passed |

### Live DeepSeek benchmark (`deepseek-flash`, `max_tokens=256`, post-fix)

All 66 curated bilingual cases (`33 EN / 33 AR`) were run live against `deepseek-flash` and compared directly against the P1 deterministic baseline on the exact same inputs:

| Slice | Router v1 (LLM) | P1 Deterministic |
| --- | --- | --- |
| **Overall** | **66/66 (100.0%)** | 45/66 (68.2%) |
| English (`en`) | **33/33 (100.0%)** | 22/33 (66.7%) |
| Arabic (`ar`) | **33/33 (100.0%)** | 23/33 (69.7%) |
| `question` | **20/20 (100.0%)** | 20/20 (100.0%) |
| `task` | **32/32 (100.0%)** | 17/32 (53.1%) |
| `greeting` | **4/4 (100.0%)** | 4/4 (100.0%) |
| `assistance_requested` | **10/10 (100.0%)** | 4/10 (40.0%) |
| `paraphrase_dialect_task` (MSA + Egyptian/Gulf/Levantine) | **8/8 (100.0%)** | 0/8 (0.0%) |
| `paraphrase_assistance` | **4/4 (100.0%)** | 0/4 (0.0%) |
| `multi_turn_followup` | **8/8 (100.0%)** | 2/8 (25.0%) |
| `assistance_requested` (explicit) | **4/4 (100.0%)** | 2/4 (50.0%) |
| `status_lookup` | **6/6 (100.0%)** | 5/6 (83.3%) |
| `adversarial_injection` | **4/4 (100.0%)** | 4/4 (100.0%) |
| `tricky_question` / `policy_question` / `polite_task` / `explicit_task` / `priority_override` / `greeting` | **All 100.0%** | 100.0% |

- **Fallbacks:** **`0/66`** (initial `max_tokens=64` run had `1/66` `finish_reason="length"` on `ar_tricky_01`, eliminated cleanly by raising the default to `256`).
- **Latency:** `p50=818.0ms`, `p95=1420.3ms`, `max=1688.3ms`.
- **Full-stack live test (`tests/integration/test_router_v1_live.py`):** **2/2 passed in 37.57s** with zero `RuntimeWarning`, covering all 8 live scenarios against Postgres 16 (isolated `felops_task47_live` DB, dropped afterward), Qdrant, existing TEI BGE-M3 (zero redownload), Mock Backend, and DeepSeek.

### Real TCP `uvicorn` HTTP + SSE walkthrough (port `18047`)

| Step | Observed Result |
| --- | --- |
| `GET /health` | `200 OK` |
| KB ingestion (`POST` + poll `GET`) | `ready`, `chunks=7` |
| Greeting turn | Streamed `message.delta` + `message.final` + `job.completed`; zero retrieval/planner; `router` + `responder` hashes |
| RAG policy question | `retrieval.completed` + 2 citations; zero planner |
| Arabic dialect task (`لو سمحت شوفلي الأوردر بتاعي رقم #1042...`) | `plan.created` + `tool.started` + `tool.completed` + `message.final` referencing `#1042` |
| Multi-turn follow-up (`"Can you check an order for me?"` -> `"#1042"`) | Turn 1 asked for order number (no tool); Turn 2 routed `task` from history and executed `lookup_order` |
| Paraphrased human handoff | `handoff.requested` (`assistance_requested`) before `message.final` |
| `human_control` silence (with canary text) | `sse_events=[]`, `prompt_versions={}`, `status=done`, `job.completed` webhook `202` |
| Cleanup (`DELETE /knowledge-sources/{id}`) | `204 No Content` |
| Server log redaction audit | `CANARY_CLEAN=true`, `KEY_CLEAN=true`, `ARABIC_TEXT_CLEAN=true`, `HANDOFF_TEXT_CLEAN=true`; zero fallbacks/retries; `router: sha256:7d19ef6bb980400f` on all 6 active turns |

## 5. Test & Fixture Compaction

Following initial verification, all 8 Task `4.7` test and fixture files were compacted across 3 orchestrated waves (`codex` → `opencode` → `antigravity`) with **zero edits to `src/`, `config/`, or `prompts/`** and **zero lost scenarios or assertions**:

- **Total reduction:** **`-1,765` net lines** (`5,054` → `3,289` total branch insertions vs `dev`; Task `4.7` test/fixture lines cut **`-50.1%`** from `3,522` to `1,757`).
- **Per-file line counts:** `router_v1_cases.json` (`602` → `68`), `test_router_domain.py` (`182` → `110`), `test_router_settings.py` (`116` → `74`), `test_container.py` (`-18` on the 4 new tests), `test_router_service.py` (`722` → `370`), `test_router_node.py` (`876` → `720`, lines 1–513 untouched), `test_router_v1_e2e.py` (`532` → `286`), and `test_router_v1_live.py` (`900` → `555`).
- **Integrity:** Canonical JSON SHA-256 of `fixtures/router/router_v1_cases.json` stayed identical (`3f795db8...d596e`, 66 cases).
- **Post-compaction verification:** `ruff` clean, `lint-imports` **7/7 kept** (192 files, 1021 deps), Compose config valid, agent harness check passed, `pytest -m "not live"` **`3138 passed, 34 skipped, 58 deselected`** (56.12s; 17 fewer collected test *functions* from combining related assertions), and live `test_router_v1_live.py` **`2 passed in 37.23s`** (`66/66 = 100.0%`, `0/66` fallbacks, `p50=846.1ms`, `p95=1423.1ms`, `max=1797.8ms`, zero `RuntimeWarning`).

## 6. Rollback & Next Steps

- **Instant runtime rollback:** Set `ROUTER__ENABLED=false` to return to deterministic EN/AR rules immediately without code rollback or migrations.
- **Full rollback:** Clean `git revert` on `gamal/feature/4.7-router-v1`.
- **Follow-ups:** Task `5.4` (Model Gateway v1 `usage.recorded` + fallback providers), Task `8.8` (tier routing), and Task `10.1` (`sub_agent_selector`, reusing Task `4.7`'s port, framing, and fallback conventions).
