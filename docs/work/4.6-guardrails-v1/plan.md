# Implementation plan: Guardrails v1 (Task 4.6)

- **Status:** Done
- **Created:** 2026-12-23 · **Task:** 4.6 · **Brief:** [brief.md](brief.md) · **Issue:** [#49](https://github.com/FelOps-platform/felops-ai/issues/49)

## 1. Goal & key decisions

Replace the P1 pass-through `guardrails_in` stub with deterministic EN/AR prompt-injection regex checks and add `guardrails_out` (`responder → guardrails_out → END`) enforcing output language and forbidden-content checks with buffered SSE delta screening so unscreened violating tokens never leak to clients.

- **Owning docs:** [Execution Plan Task 4.6](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md), [Design §4 Guardrails, §5.3, §6.3–§6.4](../../new_version/ai_system_design_and_architecture.md), [ADR-0001](../../adr/ADR-0001-ports-and-adapters-layering.md), [ADR-0002](../../adr/ADR-0002-workspace-isolation.md), [ADR-0012](../../adr/ADR-0012-guardrails-v1-and-buffered-output-screening.md).
- **Code blueprints:** `src/felops/ports/policy.py`, `src/felops/services/policy.py`, `src/felops/orchestrator/nodes/guardrails.py`, `src/felops/orchestrator/nodes/responder.py`, `src/felops/orchestrator/nodes/reasoner.py`.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Port & engine layering | Sync `GuardrailsPort` in `ports/guardrails.py` + Chain-of-Responsibility `GuardrailsEngine` in `services/guardrails/` | Mirrors `PolicyEvaluator` / `PolicyEngine`; preserves `orchestrator → ports | domain` layering and supports Task `5.5` and `9.1` upgrades without graph rewiring. |
| Streaming vs. output screening | Buffer `reasoner` deltas when `guardrails` is wired (`buffer_deltas_for_guardrails=True`) and defer final `AIMessage`/`message.final` emission from `responder` to `guardrails_out` (`defer_final_emission=True`) | Resolves the `reasoner.py:1245` design review TODO: guarantees zero unscreened violating tokens leak on SSE and sets up Task `5.5` regenerate-once cleanly ([ADR-0012](../../adr/ADR-0012-guardrails-v1-and-buffered-output-screening.md)). |
| Standalone node compatibility | Keep `defer_final_emission=False` and `buffer_deltas_for_guardrails=False` as factory defaults; `build_graph()` enables `defer_final_emission=True` and enables buffering when `guardrails is not None` | Preserves all existing standalone `responder` and `reasoner` unit tests without rewriting unrelated assertions. |
| Adversarial text normalization | Bounded head+tail window (`max_input_chars=16000`), NFKC, strip zero-width/invisible chars, Arabic diacritics/tatweel, alef/taa marbuta/alef maqsura normalization | Stops obfuscated EN/AR attacks while bounding CPU and catching suffix injections placed past the window limit. |
| Output language resolution | Shared pure `resolve_expected_language(state)` checking explicit EN/AR-only locks in `language_constraints`, falling back to `is_arabic_conversation(state)` | Keeps language policy consistent across `responder` templates and `guardrails_out` without letting bilingual instructions misclassify turns. |
| Conservative agent constraint extraction | Extract only explicit mention-prohibition phrases (`never mention`, `do not mention`, `forbidden words:`, `ممنوع ذكر`, `لا تذكر`) | Prevents false positives on ordinary operational rules like `"Do not issue refunds without approval."`. |
| Safe fallback & no double-check | Input-blocked turns bypass `guardrails_out` screening; output-blocked turns emit localized fallback with empty citations and no `handoff.requested` | Preserves exact Task `1.5` refusal semantics while preventing template-on-template loops. |

## 2. Contracts & pre-deploy prerequisites

### Dependencies & pre-deploy

- **New packages:** None (stdlib `re`, `unicodedata`, Pydantic 2).
- **Pre-deploy:** New `guardrails:` section in `config/default.yaml` and `GuardrailsSettings` in `src/felops/app/settings.py` (enabled by default; overrideable via `GUARDRAILS__*` env vars). No Postgres migrations, no Compose changes, no Backend contract edits, and no `.env.example` secrets required.

## 3. Technical design & invariants

### Data, workspace scope & storage

- **State channels (`src/felops/domain/state.py`):** Per-turn transient fields `guardrails_input_result`, `guardrails_output_result`, `guardrails_output_blocked`, `candidate_reply`, `candidate_citations`, `candidate_is_platform_template`, and `responder_silent` — all reset at turn entry in `guardrails_in`. On output block or silent suppression, `guardrails_out` also clears `draft_answer` and `citations` in checkpoint state.
- **Checkpointer serialization:** `GuardrailAction`, `GuardrailStage`, `GuardrailCategory`, `GuardrailViolation`, and `GuardrailResult` are registered in `STATE_TYPES` for `JsonPlusSerializer` compatibility across `InMemorySaver` and `AsyncPostgresSaver`.
- **Workspace scope & redaction:** `workspace_id`, `agent_id`, and `sub_agent_id` pass in `GuardrailInputContext` / `GuardrailOutputContext`. Violation reasons and logs never include raw customer input, raw draft replies, or secret values; control characters in logged IDs are escaped.

### Guardrails engine & rule invariants

- **Input normalization (`services/guardrails/normalization.py` + `domain/guardrails.py`):** Scans full input/output text in overlapping windows (`max_input_chars=32000`, `max_output_chars=65536`, 512-char overlap, hard fail-closed ceiling `max(window_size * 4, 262144)` so midpoint smuggling never drops characters), applies NFKC, strips all Unicode `Cf` format chars plus `U+034F`, `U+180E`, and `U+FE00–U+FE0F`, strips Arabic tashkeel/tatweel, folds `أ إ آ ٱ → ا`, `ة → ه`, `ى → ي`, `ک → ك`, `ی → ي`, `ہ → ه`, and curly apostrophes, and collapses horizontal whitespace while preserving line breaks for line-start role markers.
- **Injection rules (`services/guardrails/injection.py`):** Linear-time regexes (zero catastrophic backtracking) across `inj.ignore_instructions`, `inj.system_prompt_extract`, `inj.role_override`, `inj.delimiter_spoof`, and `inj.policy_bypass`, plus optional compiled `extra_patterns`.
- **Output language check (`services/guardrails/output_checks.py`):** Strips URLs, emails, reference IDs (`#1042`, `TRK8812`, `INV-2210`, `CASE-5512`), currency codes (`AED`, `USD`, `SAR`, `EGP`, `EUR`, `GBP`), digits, and punctuation; skips texts with fewer than `min_letters_for_language_check` letters (default `6`); blocks unsupported scripts (CJK, Cyrillic, Devanagari, Hangul, Kana, Greek, Hebrew, Thai) and EN/AR ratio mismatches.
- **Output forbidden-content check (`services/guardrails/output_checks.py`):** Screens `forbidden.internal_leak`, `forbidden.secret_leak`, word-boundary EN/AR `forbidden.profanity`, configured `forbidden.configured_term` / `forbidden.configured_pattern`, and conservatively parsed `forbidden.agent_constraint`.
- **Engine (`services/guardrails/engine.py`):** Chain-of-Responsibility over `InputCheck` and `OutputCheck` protocols, honoring `enabled`, `input_enabled`, and `output_enabled`, collecting all violations.

### Graph & streaming flow

- **Topology:** `START → guardrails_in → (responder | router) ... responder → guardrails_out → END`.
- **Deferred emission:** `responder` computes candidate reply/citations/handoff/mode/prompt versions; when `defer_final_emission=True`, `guardrails_out` emits the final `AIMessage`, ordered `execution_trace` (`handoff.requested` before `message.final`), and `prompt_version_history`.
- **Buffered SSE streaming:** When `guardrails` is wired, `reasoner` suppresses mid-stream `writer({"text": ...})` calls so `MessageService` emits `message.delta` chunks derived from the approved `message.final` only after `guardrails_out` passes.

## 4. Delivery roadmap

### Slice 1 — Domain models, state fields & GuardrailsPort (`gamal/feature/4.6-guardrails-v1`)

- [x] **Done** · **Depends on:** None · **Satisfies:** `AC-1`
- **Scope:** Add `src/felops/domain/guardrails.py`, register guardrail types and transient channels in `src/felops/domain/state.py`, add `src/felops/ports/guardrails.py`, and add unit tests including `JsonPlusSerializer` round-trip.
- **Areas:** `src/felops/domain/`, `src/felops/ports/`, `tests/unit/domain/`, `tests/unit/ports/`.
- **Verification:** `uv run ruff check . && uv run lint-imports && uv run pytest tests/unit/domain/test_guardrails_domain.py tests/unit/ports/test_guardrails_port.py tests/unit/domain/test_state.py -v`.
- **Worker tier:** `codex` (simple).
- **Session notes:** Codex implemented `src/felops/domain/guardrails.py`, updated `src/felops/domain/state.py`, added `src/felops/ports/guardrails.py`, and added unit tests. After coordinator review requested updating the stale `len(STATE_TYPES) == 15` assertion in `tests/unit/domain/test_state.py`, enabling strict msgpack allowlisting in `tests/unit/domain/test_guardrails_domain.py`, and fixing the stale comment in `src/felops/domain/state.py`, Codex completed all fixes and coordinator re-verified green (`ruff` clean, `lint-imports` 7/7 kept across 191 files and 1008 deps, `93 passed in 0.28s`).

### Slice 2 — Guardrails engine, checks & fixture test set (`gamal/feature/4.6-guardrails-v1`)

- [x] **Done** · **Depends on:** Slice 1 · **Satisfies:** `AC-2`, `AC-3`, `AC-4`
- **Scope:** Implement `src/felops/services/guardrails/` (`normalization.py`, `injection.py`, `output_checks.py`, `engine.py`, `__init__.py`), add `fixtures/guardrails/guardrails_v1_cases.json`, and add unit + ReDoS + dataset tests.
- **Areas:** `src/felops/services/guardrails/`, `fixtures/guardrails/`, `tests/unit/services/`.
- **Verification:** `uv run ruff check . && uv run lint-imports && uv run pytest tests/unit/services/test_guardrails_engine.py tests/unit/services/test_guardrails_dataset.py -v`.
- **Worker tier:** `antigravity` (heavy/complex).
- **Session notes:** Antigravity created the full `services/guardrails/` package, fixture dataset, and 47 unit/ReDoS/dataset tests. Coordinator line-by-line security review caught 6 bypass gaps (curly apostrophe folding, Arabic quote/markdown boundary lookarounds, Arabic possessive `ك` suffix, EN `ignore your instructions`/`show me your prompt`/XML `<system>` rules, case-insensitive `Bearer`/`postgresql://` secret detection, and `in your answer`/Arabic trailing-modifier stripping in `extract_prohibited_mentions`). Returned to Antigravity, fixed all 6 with regression cases (106 total dataset cases), and re-verified green (`ruff` clean, `lint-imports` 7/7 kept across 197 files and 1038 deps, `47 passed in 0.39s`).

### Slice 3 — Orchestrator nodes, buffered streaming & graph wiring (`gamal/feature/4.6-guardrails-v1`)

- [x] **Done** · **Depends on:** Slice 2 · **Satisfies:** `AC-2`, `AC-5`, `AC-6`, `AC-7 (partial)`
- **Scope:** Add `resolve_expected_language` in `_message_utils.py`, upgrade `guardrails_in` and add `guardrails_out`, update `responder` (`defer_final_emission`), `reasoner` (`buffer_deltas_for_guardrails` and replace line-1245 TODO), `graph.py`, `nodes/__init__.py`, update `test_graph.py`, expand `test_guardrails_node.py`, and add `test_guardrails_e2e.py`.
- **Areas:** `src/felops/orchestrator/`, `tests/unit/orchestrator/`.
- **Verification:** `uv run ruff check . && uv run lint-imports && uv run pytest tests/unit/orchestrator/ -v`.
- **Worker tier:** `antigravity` (heavy/complex).
- **Session notes:** Antigravity implemented `resolve_expected_language`, upgraded `guardrails_in`, added `guardrails_out` with sanitized logging and deferred emission, added `defer_final_emission` to `responder`, gated all 4 `writer()` paths in `reasoner` behind `buffer_deltas_for_guardrails` (replacing line-1245 TODO with ADR-0012), wired `responder → guardrails_out → END` in `graph.py`, updated `test_graph.py`, expanded `test_guardrails_node.py`, and added `test_guardrails_e2e.py`. Coordinator reviewed diffs line-by-line (including `streamed_text`/`pending_delta` end-of-stream invariants and zero `felops.services` imports) and verified green (`ruff` clean, `lint-imports` 7/7 kept across 197 files and 1047 deps, worker reported 626 passed in full `tests/unit/orchestrator/`, coordinator re-ran 177 core orchestrator tests in 2.84s).

### Slice 4 — Settings, defaults, container wiring & SSE buffering tests (`gamal/feature/4.6-guardrails-v1`)

- [x] **Done** · **Depends on:** Slice 3 · **Satisfies:** `AC-5`, `AC-7`
- **Scope:** Add `GuardrailsSettings` in `src/felops/app/settings.py`, `guardrails:` defaults in `config/default.yaml`, wire `Container.guardrails` in `src/felops/app/container.py`, and add `tests/unit/app/test_guardrails_settings.py` and `tests/unit/services/test_guardrails_sse_buffering.py`.
- **Areas:** `src/felops/app/`, `config/default.yaml`, `tests/unit/app/`, `tests/unit/services/`.
- **Verification:** `uv run ruff check . && uv run lint-imports && uv run pytest -m "not live"`.
- **Worker tier:** `opencode` (moderate).
- **Session notes:** OpenCode added `GuardrailsSettings` (`hide_input_in_errors=True`, bool/bounds/blank/regex validators, lazy `to_guardrails_config()`), `guardrails:` defaults in `config/default.yaml`, `Container.guardrails` wiring (default-on, `GUARDRAILS__ENABLED=false`, explicit DI), and 61 tests across `test_guardrails_settings.py` and `test_guardrails_sse_buffering.py`. Coordinator reviewed full diff and verified green (`ruff` clean, `lint-imports` 7/7 kept across 197 files and 1051 deps, 61/61 new tests passed in 1.22s; worker reported full offline suite `3128 passed, 34 skipped, 56 deselected` with zero regressions).

### Slice 5 — Live & online E2E verification (`gamal/feature/4.6-guardrails-v1`)

- [x] **Done** · **Depends on:** Slice 4 · **Satisfies:** `AC-8`
- **Scope:** Add `tests/integration/test_guardrails_v1_live.py` covering live DeepSeek EN/AR benign chat, EN/AR/obfuscated/delimiter/bypass injection blocking + thread recovery, output language & forbidden-content SSE interception with zero leakage, grounded RAG with live TEI BGE-M3 (`felops_teidata`) + Qdrant, `human_control` silence on attacks, and post-approval output screening. Run live pytest AND a live `uvicorn` HTTP+SSE walkthrough.
- **Areas:** `tests/integration/`, `docs/work/4.6-guardrails-v1/plan.md`.
- **Verification:** Live `pytest tests/integration/test_guardrails_v1_live.py -v -s` and live HTTP+SSE smoke run against Postgres 16, Qdrant, existing TEI BGE-M3, Mock Backend, and DeepSeek.
- **Worker tier:** `antigravity` (heavy/complex) + coordinator live execution.
- **Session notes:** Antigravity created `tests/integration/test_guardrails_v1_live.py` (3 tests collected, zero hardcoded `.env` paths). Coordinator started Docker Compose (`postgres:16`, `qdrant:v1.18.0`, `tei-cpu` reusing `felops_teidata` with zero BGE-M3 redownload, `mock-backend`) against isolated DB `felops_task46_live`, sourced dev `.env` silently, and ran live verification: `test_guardrails_v1_live.py` passed **3/3 in 25.57s** (Sub-case A live-intercepted DeepSeek echoing `FORBIDDEN_ZEPHYR_991` with `output_blocked=True`, `rule_ids=['forbidden.configured_term']`, zero SSE leakage; Sub-case B honored `Never mention RivalZephyr`; Sub-case C honored Arabic-only lock against English prompt; Turn 5 reset cleanly after 3 EN/AR/delimiter injections; RAG + approval-gated `send_invoice` resume screened cleanly; `human_control` stayed silent on prompt injection). Real TCP `uvicorn` HTTP+SSE walkthrough also passed all 9 checks in 12s (KB `ready`, 10 SSE deltas on benign EN, EN & bolded diacritic+zero-width+possessive-`ك` AR injection blocks, zero leakage on `TOPSECRET_BANANA_77`, `human_control` `sse_events=0` + `webhook=done`, `204` purge, and sanitized server logs with only `workspace_id`, `conversation_id`, `rule_ids`, and `categories`).

### Fresh-eyes review & final docs

- [x] **Done** · **Depends on:** Slice 5 · **Satisfies:** All ACs + `AGENTS.md` fresh review
- **Scope:** Independent read-only `antigravity` review of `git diff dev...HEAD`, fix every actionable finding via the matching tier worker, re-run offline + live checks, update `docs/project-context.md`, mark `brief.md`/`plan.md` `Done`, and author `docs/work/4.6-guardrails-v1/overview.md`.

### Fresh-eyes review & resolution

An independent read-only `antigravity` reviewer audited the full Task `4.6` change set and returned **Changes requested** (**2 P0, 6 P1, 7 P2, 5 Nits**). Every finding was resolved sequentially across 4 tier-matched fix waves and re-verified offline and live:

- **Fix Wave 1 (`codex`):** `P2-1` (centralized `is_arabic_locale`, Unicode `Cf` stripping, extended Arabic/Persian folding, and `resolve_expected_language` in `src/felops/domain/guardrails.py`, eliminating duplicated regexes and `ar_SA`/`arm` locale drift) and `Nit-5` (documented Cyrillic/Greek homoglyph confusable limitation in `ADR-0012`). Verified `111 passed in 0.34s`.
- **Fix Wave 2 (`antigravity`):** `P0-1` (overlapping window scanning with `32_000`/`65_536` defaults and `262_144` fail-closed ceilings — eliminates midpoint smuggling), `P0-2` (expanded `_INTERNAL_LEAK_RE` with `AUTH__BACKEND_IDENTITY_TOKEN`, `AUTH__AI_IDENTITY_TOKEN`, `VECTOR__API_KEY`, `INGESTION__VISION__API_KEY`, `wizard_block.md` opening line, Llama-3 tokens, and expanded case-insensitive `_SECRET_LEAK_PATTERNS` for `AIza`, `xox[baprs]-`, `sk_(?:live|test)_`, `github_pat_`/`gh[pousr]_`, `ASIA`, JWT, Base64 Bearer, and PEM), `P1-1` (Unicode `Cf` stripping on raw secret checks), `P1-2` (markdown emphasis stripping view, Persian/Urdu folding, Llama-3 tokens, AR `ب` prefix/`مسئول`/`دفع`, EN phrasings), `P1-3` (eliminated all 9 benign EN/AR customer-support false positives), `P1-4` (tatweel/`Lm` skipping and honored `unsupported_script_max_ratio`), `P2-3` (attached Arabic `و` splitting, proclitics, `in any response`, `the following ...:`, generic stop-words), `P2-4` (`is_platform_template=True` skips custom term/pattern/constraint rules while keeping leak/secret/profanity checks), `P2-5` (short unsupported-script detection and tightened `_REFERENCE_ID_RE`), `Nit-1`, `Nit-3`. Verified `86 passed in 0.67s`.
- **Fix Wave 3 (`antigravity`):** `P1-5` (cleared `draft_answer` and `citations` in checkpoint state on output block and silent suppression), `Nit-2` (extended `_CONTROL_CHAR_RE` to C1/`\u2028`/`\u2029`), `P2-1` (orchestrator `_message_utils.py` switched to shared `domain.guardrails` helpers), `P2-2` (`approval_request` holding reply uses `resolve_expected_language`), `P2-6` (`build_graph(..., buffer_output_deltas=...)` knob), `P1-6` / `P2-7` / `Nit-4` (tightened `test_guardrails_v1_live.py` with pinned flags, non-masking cleanup purge, `sse_task` cancellation, unconditional delta assertions, strict Sub-case A block check, and grounded Sub-case C Arabic-only check). Verified `632 passed` in `tests/unit/orchestrator/` and `120 passed in 3.46s` targeted re-run.
- **Fix Wave 4 (`opencode`):** `P0-1` (`max_input_chars=32_000`, `max_output_chars=65_536` in `GuardrailsSettings` + `config/default.yaml`) and `P2-6` (`buffer_output_deltas` wired from `output_enabled` in `container.py`). Full offline verification passed: `ruff` clean, `lint-imports` **7/7 kept**, `pytest -m "not live"` **3172 passed, 34 skipped, 59 deselected in 54.56s**, Compose config valid, `bin/check-agent-workflow.sh` passed.
- **Post-fix live re-verification (Coordinator):** Re-ran `tests/integration/test_guardrails_v1_live.py -v -s` (**3/3 passed in 24.92s**) — Sub-case A live-blocked `FORBIDDEN_ZEPHYR_991` (`output_blocked=True`, `rule_ids=['forbidden.configured_term']`), Sub-case B stayed compliant (`Never mention RivalZephyr`), and **Sub-case C live-blocked DeepSeek answering the English shipping question in English despite `Arabic only.` (`output_blocked=True`, `rule_ids=['lang.mismatch']`, emitting the localized Arabic fallback with zero English SSE leakage)**. Re-ran live TCP `uvicorn` HTTP+SSE walkthrough (**9/9 checks passed in 12s**). Temporary DB `felops_task46_live` dropped afterward.
- **Test & fixture compaction (2026-12-24):** Compacted all Task `4.6` test and fixture files across 3 waves (`codex` → `opencode` → `antigravity`) with zero changes to `src/` or `config/`: **5,749 → 2,855 lines (-2,894 lines, -50.3%)**, preserving exact fixture JSON canonical SHA-256 (`156` cases) and every unique scenario/assertion (removing only the duplicate `resolve_expected_language` parametrization already covered in `test_guardrails_domain.py`). Re-verified: `ruff` clean, `lint-imports` **7/7 kept**, `pytest -m "not live"` **`3159 passed, 34 skipped, 59 deselected in 58.88s`**, agent harness check passed, and live `test_guardrails_v1_live.py` **`3 passed in 25.85s`**.

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **ReDoS on hostile input:** Mitigated by `max_input_chars=16000` head+tail bounding, linear-time regexes without nested quantifiers, and timing assertions on 20k-char adversarial strings.
  - **False positives on benign Arabic/English customer text:** Mitigated by word-boundary profanity rules, reference-ID/currency/URL stripping before script counting, conservative mention-prohibition parsing, and a curated bilingual benign fixture suite.
  - **Unscreened SSE token leakage:** Mitigated by `buffer_deltas_for_guardrails=True` and deferred `guardrails_out` emission (tested at node, graph, `MessageService`, and live HTTP+SSE layers).
  - **Existing mock-LLM test drift from default `Container.guardrails`:** Mitigated by running full `uv run pytest -m "not live"` in Slice 4 and investigating any mismatch cleanly without weakening guardrails.
- **Deploy order:** Standard deploy (no migrations, no Compose changes, no Backend contract edits). `guardrails` defaults to enabled and can be toggled or tuned via `GUARDRAILS__*` env vars or `config/default.yaml`.
- **Rollback:** Clean `git revert` of Task `4.6` commits (or emergency disable via `GUARDRAILS__ENABLED=false` without redeploying code).
