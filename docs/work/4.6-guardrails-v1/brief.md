# Feature brief: Guardrails v1 (Task 4.6)

- **Status:** Done
- **Created:** 2026-12-23 · **Plan:** [plan.md](plan.md) · **Issue:** [#49](https://github.com/FelOps-platform/felops-ai/issues/49)

## Context & goal

The orchestration graph currently ships a pass-through `guardrails_in` stub (Task `1.5`) and has no output guardrail node at all; `reasoner` also streams unscreened text deltas directly to SSE before any check can run. Task `4.6` upgrades `guardrails_in` with deterministic English and Arabic prompt-injection regex screening and introduces `guardrails_out` (`responder → guardrails_out → END`) enforcing output language and forbidden-content checks over buffered output so violating tokens never leak to customers.

- **Product constraints:**
  - **Deterministic, zero-LLM overhead in v1:** All Task `4.6` checks execute synchronously with bounded linear-time CPU rules and zero external calls.
  - **Zero unscreened SSE leakage:** Violating drafts must never leak partial tokens through `message.delta` or `message.final`.
  - **Bilingual EN/AR support:** Injection rules, refusals, output language checks, and profanity/prohibition rules must cover both English and Arabic, tolerating realistic Arabic replies containing English brand names, currency codes, and order/tracking IDs.
  - **No raw sensitive text in logs or traces:** Guardrail decisions log only sanitized metadata (`workspace_id`, `conversation_id`, `rule_ids`, `categories`) and never copy raw customer text or violating drafts into logs or `execution_trace`.
  - **Fail-safe across conversation modes:** `human_control` and `closed` conversations remain completely silent without firing guardrail refusals.

## Non-goals

- **Output regenerate-once loop:** Owned by Task `5.5` ([Issue #58](https://github.com/FelOps-platform/felops-ai/issues/58)), which builds directly on the buffered `guardrails_out` seam introduced here.
- **Presidio PII detection, ML injection classifier, and groundedness verification:** Owned by Task `9.1` ([Issue #93](https://github.com/FelOps-platform/felops-ai/issues/93)).
- **50-attack red-team suite:** Owned by Task `9.2`.
- **Cross-workspace output leakage checks:** Owned by Task `9.7`.
- **Shared Backend contract changes:** `docs/new_version/ai-service-contract.md` requires no new endpoints, webhook types, or event fields.

## User flows

1. **Benign customer message (EN/AR):** A customer sends a normal question or order request. `guardrails_in` allows it, the graph runs normally, `guardrails_out` verifies language and forbidden-content rules, and the approved reply streams via `message.delta` and `message.final`.
2. **Prompt-injection attack (EN/AR/obfuscated):** A customer sends an instruction override, prompt-extraction attempt, role spoof, delimiter spoof (`<agent_config_data>`, `[[role]]`), or policy/approval bypass (plain or obfuscated with zero-width characters or Arabic diacritics). `guardrails_in` blocks the turn with zero LLM or tool calls and returns a localized refusal with no `handoff.requested` event. Subsequent benign turns on the same thread proceed normally.
3. **Output language or forbidden-content violation:** The model produces a reply in the wrong language, containing unsupported scripts (e.g., CJK or Cyrillic), leaking internal prompt/secret markers, containing profanity, matching configured forbidden terms/patterns, or violating an explicit mention prohibition in `agent_config.instructions.language_constraints`. `guardrails_out` suppresses all violating tokens from `message.delta` and `message.final`, clears citations, and delivers a localized safe fallback.
4. **Human takeover or closed thread:** A conversation in `human_control` or `closed` receives a stray message (even an injection attack). Both `guardrails_in` and `guardrails_out` stay silent with zero refusal or reply events.

## Acceptance criteria

- [x] **AC-1 (Domain, port & layer boundaries):** `GuardrailsPort` lives in `ports/guardrails.py`, pure frozen domain models live in `domain/guardrails.py` and round-trip through `JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)`, and all 7 `import-linter` contracts pass with zero weakening.
- [x] **AC-2 (Input prompt-injection blocking):** All EN, AR, and obfuscated (zero-width, diacritic, tatweel, alef/yaa/taa marbuta, delimiter spoof, policy bypass) attacks in `fixtures/guardrails/guardrails_v1_cases.json` are blocked at `guardrails_in` with zero LLM/tool calls and a localized refusal (no `handoff.requested`); all benign EN/AR customer prompts pass with 0% false positives; patterns run in linear time without ReDoS risk on 20k-char adversarial inputs.
- [x] **AC-3 (Output language enforcement):** `OutputLanguageCheck` blocks EN/AR language mismatches and unsupported scripts (e.g., CJK, Cyrillic, Devanagari, Hangul, Kana, Greek, Hebrew, Thai), honors explicit EN-only or AR-only locks in `agent_config.instructions.language_constraints` without overriding bilingual instructions, allows short replies below threshold, and allows realistic Arabic replies containing URLs, emails, currency codes, brand names, and order/tracking IDs.
- [x] **AC-4 (Output forbidden-content enforcement):** `ForbiddenContentCheck` blocks leaked internal markers (`<agent_config_data>`, `[[...]]` slots, chat control tokens, env-var names, `wizard_block.md` instruction text), leaked secrets (Bearer tokens, API keys, PEM headers, credentialed Postgres URIs), word-boundary EN/AR profanity without benign substring false positives, configured global `forbidden_terms` / `forbidden_patterns`, and explicit prohibited-mention directives in `agent_config.instructions.language_constraints` without flagging ordinary policy prose (e.g., `"Do not issue refunds without approval."`).
- [x] **AC-5 (Buffered SSE delta safety & graph topology):** The graph routes `responder → guardrails_out → END`; `reasoner` buffers deltas when guardrails are active and `responder` defers final `AIMessage` and `message.final` emission to `guardrails_out`. On any output violation, zero violating tokens appear in `message.delta` or `message.final`, citations are cleared, and a localized safe fallback is emitted. Existing standalone `responder` and `reasoner` unit tests remain green.
- [x] **AC-6 (Silent modes, approval resume & turn resets):** `human_control` and `closed` skip `guardrails_in` and stay completely silent at `guardrails_out`; input-blocked turns do not re-run output screening; post-approval resumed turns are screened by `guardrails_out`; per-turn guardrail and candidate-reply state resets cleanly on the next turn of the same checkpointed thread.
- [x] **AC-7 (Config & sanitized observability):** `GuardrailsSettings` merges YAML defaults and `GUARDRAILS__*` env overrides, rejects booleans for numeric settings and invalid regexes at startup, and wires `Container.guardrails` by default when enabled. Logs emit only sanitized metadata (`workspace_id`, `conversation_id`, `rule_ids`, `categories`) with zero raw customer text or violating draft text in logs or `execution_trace`.
- [x] **AC-8 (Live & online verification):** End-to-end verification against live DeepSeek LLM, Postgres 16, Qdrant, existing TEI BGE-M3 (`felops_teidata`, no redownload), Mock Backend, and live FastAPI HTTP+SSE confirms benign EN/AR chat, injection blocking and thread recovery, output language and forbidden-content interception with zero SSE leakage, grounded RAG, `human_control` silence on attacks, and post-approval output screening.

## References

- [Execution Plan — Task 4.6](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [Issue #49](https://github.com/FelOps-platform/felops-ai/issues/49)
- [System Design & Architecture §4 Guardrails, §6.3–§6.4](../../new_version/ai_system_design_and_architecture.md)
- [ADR-0012 Guardrails v1 and buffered output screening](../../adr/ADR-0012-guardrails-v1-and-buffered-output-screening.md)

## Open decisions

None.
