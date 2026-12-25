# ADR-0013: Small-LLM Intent Router v1, Port Separation, and Deterministic Fallback

Status: Accepted
Date: 2026-12-24
Deciders: FelOps AI Service team (Task 4.7)
Area: architecture, orchestration, prompts

> Note: `ADR-0012` is reserved by open PR `#176` (Task `4.6`, Guardrails v1).

## Context

Task `4.7` (`Router v1: small-LLM intent`, [Issue #50](https://github.com/FelOps-platform/felops-ai/issues/50)) upgrades intent routing from the P1 deterministic EN/AR rule table (`src/felops/orchestrator/nodes/router.py`, Task `1.5`) to a small-LLM classifier capable of at least `90%` accuracy across English, Modern Standard Arabic, regional Arabic dialects, paraphrased tasks, multi-turn follow-ups, and natural human-handoff requests.

Three architectural decisions are expensive to unwind once downstream nodes (including Task `10.1` `sub_agent_selector`) and runtime configs depend on them:

1. **Layer isolation and shared fallback:** `import-linter` forbids `felops.ports` from importing LangChain/LangGraph and forbids `felops.orchestrator` from importing `felops.services` ([ADR-0001](ADR-0001-ports-and-adapters-layering.md)). Duplicating the audited P1 regex rules in both `services/router.py` (for fallback) and `orchestrator/nodes/router.py` (for legacy/disabled paths) would cause drift.
2. **Intent taxonomy and prompt-injection framing:** The P1 router used 3 prompt intents (`question`, `task`, `greeting`) plus regexes for human-assistance requests. Paraphrased human handoff ("connect me to someone who can actually help") fails if left to regexes alone, while multi-turn bare replies (`"#1042"`) fail if sent as chat-continuation messages instead of a framed classification payload.
3. **Failure handling, silent modes, and safe rollout:** Routing sits on the critical path of every turn. A slow or broken LLM call must never crash a message turn or leak customer text into logs, and `human_control`/`closed` conversations must remain silent with zero LLM calls. Existing mock-LLM unit tests and scripted-LLM live tests also assume deterministic routing unless an intent router is explicitly wired.

## Decision

1. **Mirror Planner v0 port separation and centralize deterministic rules in `domain/router.py`:**
   - Place pure frozen Pydantic v2 DTOs (`RouterMessage`, `RouterRequest`, `RouterResult`) and the single audited EN/AR deterministic classifier (`classify_intent_deterministic`, `contains_any_term`, `normalize_router_text`) in `src/felops/domain/router.py` with zero LangChain, LangGraph, or vendor imports.
   - Define runtime-checkable `IntentRouterPort` (`async def classify(self, request: RouterRequest) -> RouterResult`) in `src/felops/ports/router.py`, importing only `felops.domain.router` and stdlib.
   - Implement `LLMIntentRouter` in `src/felops/services/router.py` so `orchestrator/nodes/router.py` depends solely on `felops.ports.router` and `felops.domain.router`.
2. **Use a four-intent taxonomy and XML-framed single-message classification:**
   - Extend `prompts/platform/router.md` to emit exactly one JSON object over `question`, `task`, `greeting`, and `assistance_requested`, keeping `assistance_requested` mapped in the router node to `route="greeting"` + `handoff=HandoffReason.ASSISTANCE_REQUESTED` with zero contract changes and zero router trace events.
   - Send one `user` classification message enclosing untrusted `<recent_history>` and `<latest_customer_message>` blocks with opening/closing XML frame-tag escaping, bounded truncation, `temperature=0.0`, tight `max_tokens` (`256`, bumped from `64` after live `deepseek-flash` verification hit `finish_reason="length"` on `ar_tricky_01`), `timeout_seconds` (`5.0`), optional `router.model` override, one `json_validate_failed` downgrade, one transient retry inside the timeout budget, and strict duplicate-key-rejecting JSON parsing.
3. **Enforce hard short-circuits, sanitized fallback, and opt-in `build_graph()` wiring:**
   - Short-circuit `human_control` and `closed` modes before calling `intent_router` or `prompt_store`; short-circuit blank input before calling `intent_router`.
   - Fall back seamlessly to `classify_intent_deterministic(request.user_message)` on timeout, provider error, non-`stop` finish, invalid JSON, or unexpected node exception, logging only escaped IDs and non-sensitive metadata (`source`, `fallback_reason`, `error_type`, `model`).
   - Keep `intent_router: IntentRouterPort | None = None` as the default on `build_graph()`, while `init_container()` auto-wires `LLMIntentRouter` when `llm` is configured and `router.enabled=True` (tunable/disableable via `ROUTER__*`).

## Alternatives considered

### Option A: Call `LLMProvider` directly inside `orchestrator/nodes/router.py`

- Benefits: Fewer files than adding `domain/router.py`, `ports/router.py`, and `services/router.py`.
- Costs: Couples prompt framing, JSON validation, retry/fallback policy, and model overrides directly inside the LangGraph node; diverges from Planner v0 ([ADR-0010](ADR-0010-bounded-planner-v0-port-and-hybrid-dispatch.md)) and makes standalone benchmark evaluation harder.
- Reason selected or rejected: Rejected. Violates the ports-and-adapters pattern established across `planner`, `policy`, and `tools`.

### Option B: Keep 3 LLM intents and handle `assistance_requested` via regex only

- Benefits: Leaves `prompts/platform/router.md` schema unchanged.
- Costs: Misses natural/paraphrased and dialect human-handoff requests ("connect me to someone real", "ممكن حد من الفريق يكلمني"), undermining the primary reason to move off regexes.
- Reason selected or rejected: Rejected. A 4-intent schema solves paraphrased handoff cleanly with zero Backend contract changes.

### Option C: Pass conversation turns as raw multi-turn chat messages to the router LLM

- Benefits: Avoids formatting `<recent_history>`.
- Costs: Causes small models to continue the support conversation instead of emitting strict classification JSON, especially on bare follow-ups like `"#1042"`.
- Reason selected or rejected: Rejected. Single XML-framed classification input keeps instruction adherence high and isolates untrusted text.

### Option D: Port-separated `LLMIntentRouter` + shared `domain/router.py` fallback (Selected)

- Benefits: Clean layer contracts, zero regex duplication, strong injection/tag-breakout defense, deterministic fallback under outages, exact `prompt_versions["router"]` tracking, and zero-code rollback via `ROUTER__ENABLED=false`.
- Costs: One extra small-model LLM call on active non-empty turns (bounded by `timeout_seconds` and `max_tokens`).
- Reason selected or rejected: Selected.

## Consequences

### Benefits

- Handles paraphrased requests, Arabic dialects, implicit live-lookup complaints, multi-turn follow-ups, and natural human handoffs without brittle regex expansion.
- `LLMIntentRouter` is directly reusable by Task `10.1` (`sub_agent_selector`) patterns and offline/live evaluation harnesses.
- Silent modes stay completely free of LLM latency and cost.

### Trade-offs and risks

- **Small added latency per active turn:** Mitigated by tight `max_tokens=256`, `temperature=0.0`, `timeout_seconds=5.0`, and optional `router.model` override.
- **No router-level `usage.recorded` yet:** Deferred to Task `5.4` (Model Gateway v1).

### Operations

- Migration: None; no Postgres table or Backend contract changes.
- Rollback: Set `ROUTER__ENABLED=false` for instant runtime fallback to deterministic rules, or `git revert` Task `4.7` commits.
- Monitoring: Sanitized `services.router` / `nodes.router` warning logs (`fallback_reason`, `error_type`, `model`) and `prompt_versions["router"]` logged on job completion.
- Documentation: Tracked in [Task 4.7 brief](../work/4.7-router-v1/brief.md), [Task 4.7 plan](../work/4.7-router-v1/plan.md), and [ADR index](README.md).

## Follow-ups

- [ ] Reuse `domain/router.py` framing and fallback conventions in Task `10.1` (`sub_agent_selector`).
- [ ] Route `LLMIntentRouter` through Model Gateway v1/v2 (`usage.recorded`, fallback provider, tier routing) in Tasks `5.4` and `8.8`.

## References

- [Execution Plan — Task 4.7](../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md) and [Issue #50](https://github.com/FelOps-platform/felops-ai/issues/50)
- [AI System Design & Architecture §5.1, §6.2–§6.4, §6.6](../new_version/ai_system_design_and_architecture.md)
- [ADR-0001 Ports-and-adapters layering](ADR-0001-ports-and-adapters-layering.md), [ADR-0006 File-backed prompts](ADR-0006-file-backed-prompts.md), [ADR-0010 Bounded Planner v0](ADR-0010-bounded-planner-v0-port-and-hybrid-dispatch.md)
