# Implementation plan: Router v1 — Small-LLM Intent (Task 4.7)

- **Status:** Done
- **Created:** 2026-12-24 · **Task:** 4.7 · **Brief:** [brief.md](brief.md) · **Issue:** [#50](https://github.com/FelOps-platform/felops-ai/issues/50)

## 1. Goal & key decisions

Replace deterministic-only P1 regex routing with a bounded small-LLM intent classifier (`IntentRouterPort` + `LLMIntentRouter`) over four intents (`question`, `task`, `greeting`, `assistance_requested`), backed by the existing deterministic rules as a fail-safe fallback and verified at `>= 90%` accuracy on a live bilingual EN+AR benchmark.

- **Owning docs:** [Execution Plan Task 4.7](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [Design §5.1, §6.2–§6.4, §6.6](../../new_version/ai_system_design_and_architecture.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0002](../../adr/ADR-0002-workspace-isolation.md), [ADR-0006](../../adr/ADR-0006-file-backed-prompts.md), [ADR-0010](../../adr/ADR-0010-bounded-planner-v0-port-and-hybrid-dispatch.md), [ADR-0013](../../adr/ADR-0013-small-llm-intent-router-v1.md).
- **Code blueprints:** `src/felops/domain/plan.py`, `src/felops/ports/planner.py`, `src/felops/services/planner.py`, `src/felops/orchestrator/nodes/router.py`.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Port & service layering | Pure DTOs in `domain/router.py`, `IntentRouterPort` in `ports/router.py`, `LLMIntentRouter` in `services/router.py` | Mirrors Planner v0 ([ADR-0010](../../adr/ADR-0010-bounded-planner-v0-port-and-hybrid-dispatch.md)); preserves all 7 `import-linter` contracts. |
| Single deterministic rule source | Move audited EN/AR regex classifier into `domain/router.py` and share it between `LLMIntentRouter` fallback and `nodes/router.py` | Eliminates duplicated regex tables and keeps fallback parity exact. |
| Four-intent taxonomy | `question`, `task`, `greeting`, `assistance_requested` | Lets small LLM catch natural/dialect handoff requests cleanly while keeping `router → responder` state mapping unchanged. |
| Classification message framing | Single `user` message with `<recent_history>` + `<latest_customer_message>` XML tags and opening/closing XML frame-tag escaping | Prevents chat-continuation confusion on short follow-ups and defends against prompt/tag breakout injections. |
| Optional dedicated model override | `router.model: str | None = None` passed on `LLMRequest.model` | Lets operators pin a smaller/cheaper model once configured without needing full Model Gateway tier routing (Task `8.8`). |
| Opt-in `build_graph()` parameter | `intent_router: IntentRouterPort | None = None` default; `Container` auto-wires when `llm` is configured and `router.enabled=True` | Preserves all existing offline/mock-LLM unit tests without rewriting unrelated queues; enables instant disable via `ROUTER__ENABLED=false`. |
| ADR numbering | Reserve `ADR-0012` for open PR `#176` (Task `4.6`); author [ADR-0013](../../adr/ADR-0013-small-llm-intent-router-v1.md) | Prevents merge conflict when PR `#176` lands on `dev`. |

## 2. Contracts & pre-deploy prerequisites

### Dependencies & pre-deploy

- **New packages:** None (stdlib `asyncio`, `json`, `re`, `logging`, Pydantic 2).
- **Pre-deploy:** New `router:` section in `config/default.yaml` and `RouterSettings` in `src/felops/app/settings.py` (enabled by default; overrideable via `ROUTER__*` env vars). No Postgres migrations, no Compose changes, no Backend contract edits, and no new `.env.example` secrets required.

## 3. Technical design & invariants

### Data, workspace scope & redaction

- **DTOs (`src/felops/domain/router.py`):** Frozen Pydantic v2 models (`RouterMessage`, `RouterRequest`, `RouterResult`) with zero LangChain/LangGraph/vendor imports. `RouterResult` enforces `source="llm" ↔ fallback_reason is None` and `source="fallback" ↔ fallback_reason is not None`.
- **Workspace scope & metadata:** `workspace_id`, `agent_id`, `sub_agent_id`, and `conversation_id` travel on `RouterRequest` and `LLMRequest.metadata`.
- **Redaction:** Logs escape control characters in IDs and emit only metadata (`workspace_id`, `conversation_id`, `sub_agent_id`, `source`, `fallback_reason`, `error_type`, `model`). Raw customer messages and raw model output never enter logs or `execution_trace`.

### Small-LLM classifier & fallback invariants

- **Prompt resolution:** `PromptStore.resolve("router", sub_agent_id)` with embedded fallback on missing/blank template; `prompt_versions["router"]` records the content hash only when `PromptStore` resolved a non-blank template.
- **Bounds & framing:** `max_tokens=256`, `timeout_seconds=5.0`, `temperature=0.0`, `max_history_messages=6`, `max_message_chars=1000`, `max_history_message_chars=300`. History and latest message apply opening/closing XML frame-tag escaping before wrapping in `<recent_history>` / `<latest_customer_message>`.
- **Retry & JSON parsing:** Inside one `asyncio.wait_for(..., timeout=timeout_seconds)` budget: downgrade once to `json_mode=False` on `LLMError(code="json_validate_failed")`; retry once after `0.05s` when `retry_on_transient=True` and `LLMError(retryable=True)`. Unwrap optional fenced JSON, reject duplicate keys via `object_pairs_hook`, and accept only the 4 canonical intents.
- **Fail-safe fallback:** Timeout (`router_timeout`), non-`stop` finish or exception (`router_error`), or invalid JSON/intent (`router_invalid_output`) invokes `classify_intent_deterministic(request.user_message)`.

### Graph node invariants

- **Hard short-circuits:** Silent modes (`human_control`, `closed`) return `route="human_control"` with zero calls to `intent_router` and zero calls to `prompt_store`. Empty/whitespace input returns `route="greeting"` with zero calls to `intent_router`.
- **History extraction:** `_build_router_history` extracts prior `HumanMessage`/`AIMessage` turns excluding the latest `HumanMessage`, bounded to `max_history_messages`.
- **State output:** `assistance_requested` maps to `route="greeting"` + `handoff=HandoffReason.ASSISTANCE_REQUESTED`; other intents map directly to `route`. Zero `execution_trace` events are emitted. Existing sync paths (`make_router_node() is router`, `_contains_any`) stay intact.

## 4. Delivery roadmap

### Slice 1 — Domain models, deterministic classifier & `IntentRouterPort` (`gamal/feature/4.7-router-v1`)

- [x] **Done** · **Depends on:** None · **Satisfies:** `AC-1`
- **Scope:** Create `src/felops/domain/router.py` (frozen models + extracted audited deterministic EN/AR classifier), `src/felops/ports/router.py` (`IntentRouterPort`), `tests/unit/domain/test_router_domain.py`, and `tests/unit/ports/test_router_port.py`.
- **Areas:** `src/felops/domain/`, `src/felops/ports/`, `tests/unit/domain/`, `tests/unit/ports/`.
- **Verification:** `uv run ruff check . && uv run lint-imports && uv run pytest tests/unit/domain/test_router_domain.py tests/unit/ports/test_router_port.py -v`.
- **Worker tier:** `codex` (simple).
- **Session notes:** Codex created all 4 allowed files with zero unrequested edits. Coordinator verified exact constant and compiled regex parity against `src/felops/orchestrator/nodes/router.py` (`EXACT PARITY OK`), `ruff` clean, `lint-imports` 7/7 kept (191 files, 1007 deps), and `53 passed in 0.08s`.

### Slice 2 — `LLMIntentRouter` service, prompt template & bilingual benchmark (`gamal/feature/4.7-router-v1`)

- [x] **Done** · **Depends on:** Slice 1 · **Satisfies:** `AC-2`, `AC-5 (partial)`
- **Scope:** Update `prompts/platform/router.md` to 4-intent bilingual XML-framed classification, create `src/felops/services/router.py` (`LLMIntentRouter`), create ~66-case `fixtures/router/router_v1_cases.json`, and add `tests/unit/services/test_router_service.py`.
- **Areas:** `prompts/platform/`, `src/felops/services/`, `fixtures/router/`, `tests/unit/services/`.
- **Verification:** `uv run ruff check . && uv run lint-imports && uv run pytest tests/unit/services/test_router_service.py -v`.
- **Worker tier:** `antigravity` (heavy/complex).
- **Session notes:** Antigravity implemented all 4 files (66-case balanced fixture: 33 EN / 33 AR, 20 `question`, 32 `task`, 4 `greeting`, 10 `assistance_requested` across all 12 categories in both languages). Coordinator review caught adjacent `\s*` quadratic backtracking and unclosed-tag scanning in `_XML_FRAME_TAG_RE`; returned to the same worker (`ctx_3eee9f2600d3`), hardened to `r"<\s*(?:/\s*)?(?:recent_history|latest_customer_message)\b"` with regression test covering unclosed tags, attributes, and 20k spaces, and re-verified (`ruff` clean, `lint-imports` 7/7 kept across 192 files / 1017 deps, `56 passed in 0.25s`).

### Slice 3 — Orchestrator `router` node upgrade & `build_graph()` wiring (`gamal/feature/4.7-router-v1`)

- [x] **Done** · **Depends on:** Slice 2 · **Satisfies:** `AC-1`, `AC-3`
- **Scope:** Switch `src/felops/orchestrator/nodes/router.py` to shared `felops.domain.router` helpers and integrate `IntentRouterPort`, wire `intent_router` + `router_max_history_messages` in `src/felops/orchestrator/graph.py`, expand `tests/unit/orchestrator/test_router_node.py`, and add `tests/unit/orchestrator/test_router_v1_e2e.py`.
- **Areas:** `src/felops/orchestrator/`, `tests/unit/orchestrator/`.
- **Verification:** `uv run ruff check . && uv run lint-imports && uv run pytest tests/unit/orchestrator/ -v`.
- **Worker tier:** `antigravity` (heavy/complex).
- **Session notes:** Antigravity upgraded `nodes/router.py` (reusing `felops.domain.router`, keeping `_contains_any` and `make_router_node() is router`, silent/empty short-circuits skipping both `intent_router` and `prompt_store`, bounded history extraction excluding latest human turn, `prompt_versions` merging, sanitized exception fallback, zero `execution_trace`), wired `intent_router` + `router_max_history_messages` in `graph.py`, expanded `test_router_node.py`, and added `test_router_v1_e2e.py`. Coordinator reviewed full diff and verified (`ruff` clean, `lint-imports` 7/7 kept across 192 files / 1020 deps, `619 passed in 9.69s`).

### Slice 4 — Settings, defaults, container wiring & test alignment (`gamal/feature/4.7-router-v1`)

- [x] **Done** · **Depends on:** Slice 3 · **Satisfies:** `AC-4`
- **Scope:** Add `RouterSettings` in `src/felops/app/settings.py`, `router:` defaults in `config/default.yaml`, `Container.intent_router` auto-wiring in `src/felops/app/container.py`, add `ROUTER__` env isolation in `tests/unit/api/test_container.py`, disable router auto-wiring in scripted-LLM live tests (`test_approval_decision_live.py`, `test_approval_gate_live.py`), and add `tests/unit/app/test_router_settings.py` + container wiring tests.
- **Areas:** `src/felops/app/`, `config/default.yaml`, `tests/unit/app/`, `tests/unit/api/`, `tests/integration/`.
- **Verification:** `uv run ruff check . && uv run lint-imports && uv run pytest -m "not live"`.
- **Worker tier:** `opencode` (moderate).
- **Session notes:** OpenCode implemented `RouterSettings`, `config/default.yaml`, `Container.intent_router`, `test_router_settings.py`, `test_container.py` tests, and scripted-LLM alignment in `test_approval_decision_live.py` / `test_approval_gate_live.py`. OpenCode also caught one existing offline regression in `tests/unit/services/test_event_envelopes.py::test_init_container_wired_graph_emits_tool_events_once` (2-step `ScriptedLLM` into `init_container`); after coordinator approved expanding scope, OpenCode added `router={"enabled": False}` there and removed two unused `# noqa: SLF001` comments in `test_container.py`. Final checks: `ruff` clean, `lint-imports` 7/7 kept (192 files, 1022 deps), `pytest -m "not live"` **`3141 passed, 34 skipped, 56 deselected in 55.94s`**.

### Slice 5 — Live benchmark & online E2E verification (`gamal/feature/4.7-router-v1`)

- [x] **Done** · **Depends on:** Slice 4 · **Satisfies:** `AC-5`, `AC-6`
- **Scope:** Create `tests/integration/test_router_v1_live.py` (66-case live DeepSeek benchmark vs P1 baseline + full-stack live E2E over Postgres 16, Qdrant, existing TEI BGE-M3, Mock Backend, and DeepSeek), run live pytest AND a real TCP `uvicorn` HTTP+SSE walkthrough on isolated DB `felops_task47_live`, and inspect sanitized logs.
- **Areas:** `tests/integration/`, `docs/work/4.7-router-v1/plan.md`.
- **Verification:** Live `uv run pytest tests/integration/test_router_v1_live.py -v -s` and live TCP `uvicorn` HTTP+SSE walkthrough.
- **Worker tier:** `antigravity` (heavy/complex) + coordinator live execution.
- **Session notes:**
  - Initial live run against `provider=deepseek model=deepseek-flash` (`felops_task47_live`, reusing healthy `felops-postgres-1`, `felops-qdrant-1`, `felops-tei-cpu-1` with zero BGE-M3 redownload, and `felops-mock-backend-1`) passed **2/2 in 41.69s** (`66/66 = 100.0%` vs P1 `45/66 = 68.2%`), **but** surfaced `1/66` fallback (`router_invalid_output`, `p95=6512.2ms`). Diagnostic pinpointed `ar_tricky_01` hitting `finish_reason="length"` (`completion_tokens=64`, `text=""`) under `max_tokens=64`.
  - Dispatched `max_tokens=256` (`le=1024`) update + strict `assert len(fallbacks) == 0` to OpenCode (`ctx_ff97ea590f1b`, `165 passed` targeted, `lint-imports` 7/7 kept).
  - Post-fix live re-run of `tests/integration/test_router_v1_live.py -v -s` passed **2/2 in 38.67s**: **`66/66 (100.0%)`** vs P1 **`45/66 (68.2%)`** (`en`: `33/33` vs `22/33`, `ar`: `33/33` vs `23/33`, `multi_turn_followup`: `8/8` vs `2/8`, `paraphrase_dialect_task`: `8/8` vs `0/8`, `paraphrase_assistance`: `4/4` vs `0/4`, `assistance_requested`: `4/4` vs `2/4`, `status_lookup`: `6/6` vs `5/6`, `adversarial_injection`: `4/4`, `tricky_question`: `8/8`), **`0/66` fallbacks**, `p50=839.9ms`, `p95=2518.6ms`, `max=3478.2ms`, and all **8/8** full-stack E2E scenarios passed.
  - Real TCP `uvicorn felops.api.main:app` walkthrough on port `18047` verified `/health`, KB ingestion (`chunks=7`, `ready`), greeting SSE (`router` + `responder`, zero retrieval/planner), RAG SSE (`retrieval.completed` + 2 citations), Arabic dialect task SSE (`plan.created` + `tool.started` + `tool.completed` + `message.final`), multi-turn `#1042` follow-up SSE, paraphrased handoff SSE (`handoff.requested` before `message.final`), `human_control` silence (`sse_events=[]`, `prompt_versions={}`, `job.completed` webhook `status_code=202`, `elapsed_ms=3.1`), `DELETE` `204`, zero router fallbacks/retries, `'router': 'sha256:7d19ef6bb980400f'` on all 6 active turns, and clean log redaction (`CANARY_CLEAN`, `KEY_CLEAN`, `ARABIC_TEXT_CLEAN`, `HANDOFF_TEXT_CLEAN`).

### Fresh-eyes review & final docs

- [x] **Done** · **Depends on:** Slice 5 · **Satisfies:** All ACs + `AGENTS.md` fresh review
- **Scope:** Independent read-only `antigravity` review of full diff, fix every actionable finding via tier-matched workers, re-run offline CI + live checks, drop `felops_task47_live`, update `docs/project-context.md`, write `docs/work/4.7-router-v1/task-4.7-overview.md`, and mark `brief.md`/`plan.md` `Done`.

### Fresh-eyes review & resolution

An independent read-only `antigravity` reviewer (`ctx_ef72b81eab93`) audited all 24 modified/new Task `4.7` files and returned **Changes requested** (**0 P0, 1 P1, 3 P2, 3 Nits**). Every finding was resolved across two tier-matched fix waves and re-verified offline and live:

- **Fix Wave 1 (`codex`, `ctx_fcb51add5ed4`):** Extracted shared `sanitize_log_value` into `src/felops/domain/router.py` (with focused unit coverage) and added `"ROUTER__"` env isolation to `tests/unit/app/test_settings.py` (`168 passed in 1.45s`, `lint-imports` 7/7 kept).
- **Fix Wave 2 (`antigravity`, `ctx_d98a8a7a34c7`):** Caught unexpected `Exception` inside `LLMIntentRouter._resolve_router_prompt` (sanitized warning + embedded prompt fallback); removed `_resolve_router_version` / `prompt_versions` stamping from `router_node`'s crash fallback; deduplicated `sanitize_log_value` in `services/router.py` and `nodes/router.py`; added `asyncio.CancelledError` propagation unit tests and broken `PromptStore` non-double-crash tests; updated `test_router_node.py` docstring; wrapped live `_cleanup_workspace` deletes in Postgres savepoints (`async with conn.transaction():`); replaced the `0.0001s` live timeout with a sleeping async delegate around `LiteLLMProvider` (eliminating the upstream `litellm.acompletion` `RuntimeWarning`); and replaced the dead swallowed cleanup `assert` with sanitized warnings.
- **Doc wording (`coordinator`):** Updated "closing-tag escaping" → "opening/closing XML frame-tag escaping" in `brief.md`, `plan.md`, and `ADR-0013`.
- **Post-fix offline CI verification:** `uv run ruff check .` clean, `uv run lint-imports` **7/7 kept** (192 files, 1021 deps), `uv run pytest -m "not live"` **`3155 passed, 34 skipped, 58 deselected in 56.30s`**, Compose config valid, `bash bin/check-agent-workflow.sh` passed.
- **Post-fix live re-verification (Coordinator):** `tests/integration/test_router_v1_live.py -v -s` passed **2/2 in 37.57s** with zero `RuntimeWarning` (**`66/66 = 100.0%`** vs P1 **`45/66 = 68.2%`**, **`0/66` fallbacks**, `p50=818.0ms`, `p95=1420.3ms`, `max=1688.3ms`, **8/8** full-stack E2E scenarios passed). Real TCP `uvicorn` HTTP+SSE walkthrough passed **8/8** (`WALKTHROUGH_ALL_PASSED=true`, `sse_events=[]` on `human_control`, `DELETE 204`, `CANARY_CLEAN=true`, `KEY_CLEAN=true`, `ARABIC_TEXT_CLEAN=true`, `HANDOFF_TEXT_CLEAN=true`, `'router': 'sha256:7d19ef6bb980400f'` on all 6 active turns, `prompt_versions={}` on `human_control`). Temporary DB `felops_task47_live` dropped cleanly afterward.
- **Test & fixture compaction (2026-12-25):** Compacted all 8 Task `4.7` test/fixture files across 3 waves (`codex` → `opencode` → `antigravity`) with zero changes to `src/`, `config/`, or `prompts/`: **`-1,765` net lines** (`954 insertions, 2719 deletions`; total branch diff vs `dev` reduced from `5,054` to `3,289` insertions, and Task `4.7` test/fixture additions cut by **`-50.1%`** from `3,522` to `1,757` lines). Canonical JSON SHA-256 of `fixtures/router/router_v1_cases.json` remained identical (`3f795db8283e39a77d11cf8b437b2d91e9eb62660ab8f0d8b01d122db08d596e`, 66 cases); pre-existing lines 1–513 of `test_router_node.py` remained untouched; zero scenarios or assertions were dropped. Post-compaction verification: `ruff` clean, `lint-imports` **7/7 kept** (192 files, 1021 deps), Compose config valid, agent harness check passed, `pytest -m "not live"` **`3138 passed, 34 skipped, 58 deselected in 56.12s`**, and live `tests/integration/test_router_v1_live.py -v -s` **`2 passed in 37.23s`** (`66/66 = 100.0%`, `0/66` fallbacks, `p50=846.1ms`, `p95=1423.1ms`, `max=1797.8ms`, zero `RuntimeWarning`; temp DB dropped).

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **Reasoning/chat models exhausting tight `max_tokens`:** Live verification in Slice 5 caught `deepseek-flash` hitting `finish_reason="length"` (`completion_tokens=64`, `text=""`) on `ar_tricky_01`; bumped default `max_tokens` from `64` to `256` (upper bound `1024`).
  - **Prompt injection or XML tag breakout:** Mitigated by escaping `</recent_history>` and `</latest_customer_message>`, strict single-JSON-object parsing with duplicate-key rejection, and deterministic fallback.
  - **Latency spikes or provider outages:** Mitigated by `timeout_seconds=5.0`, single transient retry inside timeout budget, silent/empty short-circuits, and immediate deterministic fallback.
  - **Scripted-LLM test interference:** Mitigated by keeping `intent_router=None` as default on `build_graph()` and setting `router={"enabled": False}` in scripted-LLM live tests that inject `ScriptedLLM` into `init_container()`.
- **Deploy order:** Standard deploy (no migrations, no Compose changes, no Backend contract edits). `router` defaults to enabled and can be disabled or tuned via `ROUTER__*` env vars or `config/default.yaml`.
- **Rollback:** Instant runtime disable via `ROUTER__ENABLED=false` (cleanly falls back to deterministic rules) or clean `git revert` of Task `4.7` commits.
