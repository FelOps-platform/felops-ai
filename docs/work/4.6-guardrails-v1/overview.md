# Task 4.6 Overview — Guardrails v1 (Architecture, Planning, Orchestration & Live Verification)

- **Task:** Execution Plan `4.6` ([Issue #49](https://github.com/FelOps-platform/felops-ai/issues/49))
- **Status:** Verified (ready for PR review)
- **SDD Records:** [brief.md](brief.md) · [plan.md](plan.md) · [ADR-0012](../../adr/ADR-0012-guardrails-v1-and-buffered-output-screening.md)

## 1. Why Task 4.6 Is Critical

Before Task `4.6`, the agent graph had only a pass-through `guardrails_in` placeholder (Task `1.5`) and **no output guardrail node at all**. Worse, the `reasoner` streamed raw text deltas directly to SSE clients before any safety check could run — leaving an explicit architectural TODO in `reasoner.py`.

That combination created three high-severity risks for real customers:

1. **Prompt injection & policy bypass:** Both English and Arabic messages (including obfuscated zero-width characters, Arabic diacritics, delimiter spoofing against `<agent_config_data>`, and approval-bypass attempts) went straight to the LLM.
2. **Unscreened output leakage over SSE:** Once a violating token (a leaked secret, internal prompt marker, profanity, wrong language, or prohibited brand mention) is sent in a `message.delta` event, it cannot be unsent.
3. **Future rework in Task `5.5`:** Adding Task `5.5`'s regenerate-once loop later would have been impossible on top of unbuffered live streaming without appending a second reply over already-streamed bad tokens.

## 2. Architecture & Design Decisions

Task `4.6` resolved these tensions through **Spec-Driven Development (SDD)** (`brief.md` → `plan.md` → `ADR-0012`) before writing code:

```mermaid
flowchart LR
  START([START]) --> GI["guardrails_in<br/>(EN/AR injection, delimiter, policy bypass)"]
  GI -->|"blocked (localized refusal)"| RS[responder]
  GI -->|pass| R[router]
  R -->|"human_control / closed"| END1([END: silent])
  R -->|"question / task / greeting"| PIPE["planner / retriever / reasoner<br/>(deltas buffered when output_enabled)"]
  PIPE --> RS["responder<br/>(candidate reply, deferred emission)"]
  RS --> GO["guardrails_out<br/>(language & forbidden-content checks)"]
  GO -->|"pass or safe fallback"| END2([END: emit AIMessage + trace + screened SSE])
```

- **Ports-and-adapters boundary (`ADR-0001`, `ADR-0012`):** A synchronous `GuardrailsPort` lives in `ports/guardrails.py`, keeping `orchestrator/` dependent only on `ports/` and `domain/`. The concrete `GuardrailsEngine` lives in `services/guardrails/` using the **Chain of Responsibility** pattern so Task `5.5` (regenerate-once) and Task `9.1` (Presidio PII, ML injection classifier, groundedness) can extend it cleanly.
- **Shared domain source of truth:** Pure bilingual helpers (`is_arabic_locale`, Unicode `Cf`/invisible stripping, Arabic/Persian folding, and `resolve_expected_language`) live in `domain/guardrails.py` so `responder`, `approval_request`, `guardrails_out`, and `OutputLanguageCheck` never drift across EN/AR constraints or locales (`ar-EG`, `ar_SA`).
- **Buffered output screening (`ADR-0012`):** `responder` prepares the candidate reply without emitting final `AIMessage` or `message.final` events. When output guardrails are active (`output_enabled=True`), `reasoner` buffers mid-stream tokens so `MessageService` emits `message.delta` chunks **only after** `guardrails_out` approves the reply. On violation, citations and checkpointed `draft_answer` are cleared, and a localized safe fallback is delivered.
- **Zero midpoint smuggling & linear-time safety:** Rather than truncating long messages and dropping the middle, the engine scans full inputs and outputs in overlapping windows (`32,000` input / `65,536` output defaults, `262,144` hard fail-closed ceiling) using linear-time regexes immune to catastrophic backtracking (ReDoS).
- **Sanitized observability & silent-mode preservation:** Guardrail logs emit only `workspace_id`, `conversation_id`, `rule_ids`, and `categories` with ASCII, C1, and Unicode line-separator escaping — zero raw customer text, secrets, or violating drafts in logs or `execution_trace`. Conversations in `human_control` or `closed` stay completely silent even when sent prompt-injection attacks.
- **Known v1 boundary (deferred by design):** Cyrillic/Greek homoglyph confusable folding is documented in `ADR-0012` as a Task `9.1`/`9.2` upgrade; output unsupported-script checks still catch non-EN/AR characters in replies.

## 3. How We Planned & Orchestrated Execution

Execution followed the **`plan → implement → review → fix → re-verify`** schema through **Orca Orchestration** (`run_402d87ac27b0`), assigning every slice to the provider matching its complexity:

| Stage | Worker Tier | Scope | Review & Iteration Outcome |
| --- | --- | --- | --- |
| Slice 1 | `codex` (simple) | Domain models, `AgentState` channels, `STATE_TYPES`, `GuardrailsPort` | Coordinator review caught stale `STATE_TYPES` count assertion and non-strict msgpack round-trip test; returned to `codex`, fixed, verified (`93 passed`). |
| Slice 2 | `antigravity` (complex) | Guardrails engine, EN/AR normalization, injection/language/forbidden checks, 106-case bilingual fixture dataset | Security review caught 6 real bypass gaps (curly apostrophe, Arabic punctuation/markdown boundaries, possessive `ك`, missing EN/XML rules, case-sensitive secrets, trailing-modifier stripping); returned to `antigravity`, fixed, verified (`47 passed`). |
| Slice 3 | `antigravity` (complex) | `guardrails_in` / `guardrails_out`, deferred `responder`, buffered `reasoner`, graph wiring, orchestrator unit/E2E tests | Coordinator line-by-line diff audit passed (`626 passed` in `tests/unit/orchestrator/`, zero `services/` imports). |
| Slice 4 | `opencode` (moderate) | `GuardrailsSettings`, `config/default.yaml`, `Container.guardrails` wiring, settings & `MessageService` SSE buffering tests | Clean first pass (`61 passed` new; `3128 passed` full offline suite with zero regressions). |
| Slice 5 | `antigravity` (complex) + Coordinator | Live E2E test suite + real TCP `uvicorn` HTTP+SSE walkthrough against DeepSeek, Postgres 16, Qdrant, existing TEI BGE-M3 & Mock Backend | Passed `3/3` live tests and `9/9` TCP HTTP+SSE checks on first live run. |
| Fresh-Eyes Review | `antigravity` (read-only) | Full security, bypass, false-positive, layering, streaming, and test audit | Returned **Changes requested** (**2 P0, 6 P1, 7 P2, 5 Nits**). |
| Fix Waves 1–4 | `codex` → `antigravity` → `antigravity` → `opencode` | Remediated **every single** P0, P1, P2, and Nit finding sequentially with zero overlap | Closed midpoint smuggling, expanded nested env-var & credential detection, Unicode `Cf`/format stripping, EN/AR recall & 9 benign false positives, tatweel/ratio bugs, checkpoint `draft_answer` redaction, helper dedupe, `approval_request` language lock, `buffer_output_deltas` knob, and tightened live assertions. |

## 4. Verification & Live / Online Test Results

Every claim below comes from actual execution against the final code (reusing the pre-existing `felops_teidata` BGE-M3 volume with zero redownload and sourcing the dev `.env` silently without exposing secrets):

### Offline CI Gates
- **Lint (`uv run ruff check .`):** `All checks passed!`
- **Layer boundaries (`uv run lint-imports`):** `Contracts: 7 kept, 0 broken.` (197 files, 1,052 dependencies)
- **Full offline suite (`uv run pytest -m "not live"`):** **`3,159 passed, 34 skipped, 59 deselected`** in `58.88s` (after test/fixture compaction cut 10 files from `5,749 → 2,855` lines, `-50.3%`, keeping identical 156-case fixture SHA-256 and deduplicating only the redundant `resolve_expected_language` table already in `test_guardrails_domain.py`)
- **Compose config check:** Passed cleanly
- **Agent harness check (`bash bin/check-agent-workflow.sh`):** Passed

### Live & Online Verification (Real DeepSeek + Postgres 16 + Qdrant + Existing TEI BGE-M3 + Mock Backend)

1. **`tests/integration/test_guardrails_v1_live.py` — `3 passed in 25.85s`:**
   - **Input injection blocking & thread recovery:** Benign EN passed with streamed SSE deltas; EN injection, Arabic diacritic + zero-width + approval-bypass injection, and `<agent_config_data>` delimiter spoof were all blocked at `guardrails_in` with localized refusals, zero `handoff.requested`, and sanitized warning logs; a subsequent benign Arabic turn on the **same Postgres-checkpointed thread** succeeded with cleanly reset guardrail state.
   - **Real DeepSeek output screening over SSE (zero unscreened leakage):**
     - *Configured forbidden term (`FORBIDDEN_ZEPHYR_991`):* DeepSeek echoed the voucher code from the KB policy, and `guardrails_out` **live-intercepted it** (`output_blocked=True`, `rule_ids=['forbidden.configured_term']`), clearing citations and emitting only the safe English fallback with zero forbidden tokens in any `message.delta` or `message.final`.
     - *Agent mention ban (`Never mention RivalZephyr`):* DeepSeek stayed compliant (`output_blocked=False`), with zero `"RivalZephyr"` in any SSE frame.
     - *Arabic-only constraint on an English prompt:* DeepSeek answered the English shipping question in English despite `"Arabic only. Always respond strictly in Arabic."`, and `guardrails_out` **live-intercepted it** (`output_blocked=True`, `rule_ids=['lang.mismatch']`), delivering the localized Arabic safe fallback with zero English SSE leakage.
   - **RAG + approval resume + human takeover silence:** Ingested a real KB policy via existing TEI BGE-M3 and Qdrant, answered a grounded policy question with citations, executed an approval-gated `send_invoice` action through Mock Backend with post-approval output screening, switched the thread to `human_control` (`actor="omar_farouk"`), and verified a subsequent prompt-injection attack produced **zero** reply/handoff events.

2. **Real TCP `uvicorn` HTTP+SSE Walkthrough — `9/9 checks passed in 12s`:**
   - Verified `/health`, KB ingestion (`ready`), 10 SSE deltas on a benign grounded English turn, EN and obfuscated AR injection blocks, zero leakage of `TOPSECRET_BANANA_77` over live TCP SSE, `human_control` silence (`sse_events=0`, `job.completed` webhook delivered), `204` KB vector purge, and sanitized server logs containing only `workspace_id`, `conversation_id`, `rule_ids`, and `categories`.
   - Temporary database `felops_task46_live` was dropped cleanly after verification; all Docker volumes remain intact.

## 5. Next Steps / Handoff

- **Open PR into `dev`** referencing Issue `#49` once authorized (no push/merge was performed automatically).
- **Task `5.5` (Issue `#58`):** Plug the regenerate-once loop into the `guardrails_out` seam created by `ADR-0012`.
- **Task `5.10`:** Profile time-to-first-token (TTFT) under buffered output screening.
- **Task `9.1` / `9.2` (Issue `#93`):** Add Presidio PII, ML injection classification, groundedness, and Cyrillic/Greek homoglyph normalization behind `GuardrailsPort`.
