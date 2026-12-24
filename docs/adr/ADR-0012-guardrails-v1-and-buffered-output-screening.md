# ADR-0012: Guardrails v1 port and buffered output screening

Status: Accepted
Date: 2026-12-23
Deciders: AI Service engineering team (Task 4.6)
Area: architecture, security

## Context

Task `4.6` replaces the P1 pass-through `guardrails_in` stub with deterministic English and Arabic prompt-injection regex checks and adds output language and forbidden-content screening (`guardrails_out`).

Two design pressures must be resolved cleanly:

1. **Layer isolation and evolution:** `orchestrator/` may only import `ports/` and `domain/` (enforced by `import-linter`). Guardrails v1 must stay deterministic and zero-LLM while leaving a clean seam for Task `5.5` (regenerate-once loop) and Task `9.1` (Presidio PII, ML injection classifier, groundedness).
2. **Streaming vs. output screening (`reasoner.py:1245`):** Previously, `reasoner` emitted `writer({"text": ...})` SSE deltas mid-stream before any output check could run. Once a violating token is emitted as `message.delta`, it cannot be unsent, making output guardrails unenforceable on streaming channels and corrupting SSE output if Task `5.5` later regenerates a draft.

## Decision

1. **Introduce `GuardrailsPort` (`ports/guardrails.py`) and a Chain-of-Responsibility `GuardrailsEngine` (`services/guardrails/`).**
   - `GuardrailsPort` exposes synchronous `check_input(text, ctx) -> GuardrailResult` and `check_output(draft, ctx) -> GuardrailResult`, matching `PolicyEvaluator` (`ports/policy.py`).
   - Pure frozen domain models (`GuardrailAction`, `GuardrailStage`, `GuardrailCategory`, `GuardrailViolation`, `GuardrailResult`, `GuardrailInputContext`, `GuardrailOutputContext`) live in `domain/guardrails.py` and are registered in `STATE_TYPES` for checkpoint serialization.
   - Deterministic rules execute in ordered `InputCheck` / `OutputCheck` chains with zero vendor imports and bounded linear-time CPU cost.

2. **Route `responder → guardrails_out → END` with deferred final emission and buffered SSE deltas.**
   - `responder` computes the candidate reply, citations, handoff, mode, and prompt versions; in `build_graph()`, `defer_final_emission=True` instructs `responder` to store candidate state instead of emitting `AIMessage`, `execution_trace`, or `prompt_version_history`.
   - `guardrails_out` runs after `responder`. For non-silent, non-input-blocked turns it executes `check_output(...)`; on violation it substitutes a localized safe fallback, clears citations, and logs only sanitized rule/category metadata. `guardrails_out` then emits the final `AIMessage`, ordered `execution_trace` (`handoff.requested` before `message.final`), and `prompt_version_history`.
   - When `guardrails` is wired in `build_graph()`, `reasoner` runs with `buffer_deltas_for_guardrails=True`, suppressing mid-stream `writer({"text": ...})` calls. `MessageService` emits `message.delta` chunks from the approved `message.final` only after `guardrails_out` completes.
   - Both `defer_final_emission` and `buffer_deltas_for_guardrails` default to `False` on the standalone node factories so existing unit tests stay intact.

## Alternatives considered

### Option A: Stream raw `reasoner` deltas and screen only `message.final`

- **Benefits:** Lower time-to-first-token (TTFT).
- **Costs:** Violating tokens (secrets, internal markers, profanity, wrong language) reach clients over SSE before `guardrails_out` runs; Task `5.5` regeneration would append a second reply after partial bad output.
- **Reason rejected:** Breaks Task `4.6`'s core safety guarantee and conflicts with Task `5.5`.

### Option B: Put regex rules directly inside `orchestrator/nodes/guardrails.py`

- **Benefits:** Fewer files.
- **Costs:** Couples orchestration to policy rules and configuration; harder to swap in Task `9.1` classifiers or inject custom rules via config/DI.
- **Reason rejected:** Violates the ports-and-adapters pattern (`ADR-0001`).

### Option C: Async `GuardrailsPort` in v1

- **Benefits:** Ready for network/ML classifiers without changing the signature in Task `9.1`.
- **Costs:** Complicates sync `guardrails_in` / `responder` / standalone test paths unnecessarily when every v1 check is pure deterministic CPU work.
- **Reason selected/rejected:** Rejected for v1 to mirror `PolicyEvaluator` cleanly; Task `9.1` can introduce an async adapter seam when ML/PII I/O arrives.

## Consequences

### Benefits

- Zero unscreened token leakage across SSE `message.delta` and `message.final` on output violations.
- Clean seam for Task `5.5` (add a conditional edge from `guardrails_out` back to `reasoner` once without polluting SSE).
- Strict layer isolation preserved across all 7 `import-linter` contracts.
- Safe rollback via `GUARDRAILS__ENABLED=false` without redeploying code.

### Trade-offs and risks

- **Higher TTFT when output guardrails are active:** Full drafts are buffered until `guardrails_out` clears them. Acceptable for MVP safety; Task `5.10` latency work can benchmark chunked/sentence-level streaming or fast-path optimizations while preserving the safety invariant.
- **New transient state channels:** `candidate_reply`, `candidate_citations`, `candidate_is_platform_template`, `responder_silent`, and guardrail result fields must be reset on every turn in `guardrails_in`.
- **Homoglyph confusables:** Cyrillic/Greek lookalike normalization is a known v1 limitation deferred to Tasks `9.1` / `9.2`; output unsupported-script checks still catch non-EN/AR characters in replies.

### Operations

- **Migration:** None (additive checkpoint fields with safe defaults; old checkpoints load cleanly).
- **Rollback:** Set `GUARDRAILS__ENABLED=false` or `git revert` Task `4.6`.
- **Monitoring:** Sanitized `WARNING` logs containing `workspace_id`, `conversation_id`, `rule_ids`, and `categories` only (zero raw text or draft content).
- **Documentation:** Update `docs/project-context.md` and `docs/work/4.6-guardrails-v1/`.

## Follow-ups

- [ ] Task `5.5`: Add regenerate-once loop on `guardrails_out` violation before falling back to the safe reply.
- [ ] Task `5.10`: Profile TTFT under buffered output screening.
- [ ] Task `9.1`: Evaluate async port extension for Presidio PII, ML injection classifier, and groundedness checks.

## References

- [Feature brief](../work/4.6-guardrails-v1/brief.md)
- [Implementation plan](../work/4.6-guardrails-v1/plan.md)
- [Issue #49](https://github.com/FelOps-platform/felops-ai/issues/49)
- [Issue #58 (Task 5.5)](https://github.com/FelOps-platform/felops-ai/issues/58)
- [ADR-0001 Ports and adapters layering](ADR-0001-ports-and-adapters-layering.md)
