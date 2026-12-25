# Feature brief: Router v1 — Small-LLM Intent (Task 4.7)

- **Status:** Done
- **Created:** 2026-12-24 · **Plan:** [plan.md](plan.md) · **Issue:** [#50](https://github.com/FelOps-platform/felops-ai/issues/50)

## Context & goal

The orchestration graph currently ships a deterministic P1 regex rule table in `src/felops/orchestrator/nodes/router.py` (Task `1.5`). Regex routing breaks down on paraphrased requests, regional Arabic dialects (Egyptian, Gulf, Levantine), implicit complaints that require live tool lookups, multi-turn follow-ups such as bare order numbers (`"#1042"`), and natural human-handoff requests. Task `4.7` replaces deterministic primary routing with a bounded small-LLM intent classifier (`IntentRouterPort` + `LLMIntentRouter`) backed by the existing deterministic rules as a fail-safe fallback, targeting at least `90%` accuracy on a curated bilingual EN+AR benchmark while preserving silent-mode safety and layer isolation.

- **Product constraints:**
  - **Four-intent taxonomy:** Classify every non-silent, non-empty turn into exactly one of `question`, `task`, `greeting`, or `assistance_requested`.
  - **Bilingual EN/AR & multi-turn accuracy:** Handle MSA and common Arabic dialects, polite/paraphrased action requests, policy-vs-task traps, and multi-turn follow-up answers (`"#1042"`, `"INV-2210"`, `"Yes, go ahead"`).
  - **Latency, token & failure resilience:** Enforce tight `temperature=0.0`, `max_tokens`, and `timeout_seconds` bounds with graceful deterministic fallback on timeout, provider error, or malformed output so routing never crashes a turn.
  - **Silent-mode & privacy safety:** `human_control` and `closed` conversations must make zero LLM calls and zero prompt resolutions; raw customer text and raw model output must never be logged or written into `execution_trace`.
  - **No uncontracted router trace events:** Preserve the existing contract prohibiting trace events from the router node.

## Non-goals

- **`sub_agent_selector` node:** Owned by Task `10.1` ([Issue #104](https://github.com/FelOps-platform/felops-ai/issues/104)); `agent_ref` stays pinned at ingress in V1.
- **Model Gateway tier routing, fallback chains, and `usage.recorded` emission:** Owned by Tasks `5.4` and `8.8`.
- **Shared Backend contract changes:** `docs/new_version/ai-service-contract.md` requires no new endpoints, webhook types, or event fields.
- **Adding `router.*` trace events:** Prohibited by existing tests and Contract §9.

## User flows

1. **Bilingual policy or FAQ question (`question`):** A customer asks a general policy, eligibility, or how-to question in English or Arabic (including questions that mention a human, agent, or order). The router classifies `question`, sending the turn to `retriever → reasoner`.
2. **Explicit, paraphrased, or dialect task (`task`):** A customer requests an action, live order/invoice lookup, or complaint check using natural phrasing or Egyptian/Gulf/Levantine Arabic. The router classifies `task`, sending the turn to `planner` (or `reasoner` / `responder` per graph wiring).
3. **Multi-turn follow-up (`task` or `question`):** After the assistant asks for missing details (e.g., an order ID or email), the customer replies `"#1042"` or `"Yes, go ahead"`. Using bounded recent history, the router classifies `task` so the turn proceeds into the tool flow.
4. **Greeting or empty input (`greeting`):** A customer sends `"hi"`, `"شكرا"`, or whitespace. Blank input skips the LLM entirely; pure greetings route to `responder` without retrieval or tool calls.
5. **Explicit or paraphrased human handoff (`assistance_requested`):** A customer asks to speak with a person using explicit or natural phrasing. The router classifies `assistance_requested`, mapping to `route="greeting"` and `handoff=HandoffReason.ASSISTANCE_REQUESTED` so `responder` emits `handoff.requested` and transitions `active → assistance_requested`.
6. **Silent takeover or closed thread:** A stray message reaches a `human_control` or `closed` thread. The router short-circuits straight to `END` with zero LLM calls and zero prompt resolutions.
7. **LLM outage, timeout, or invalid JSON:** The classifier fails or times out within `timeout_seconds`, logs sanitized metadata only, and falls back to the audited deterministic rule table to complete the turn cleanly.

## Acceptance criteria

- [x] **AC-1 (Domain, port & layer boundaries):** `src/felops/domain/router.py` holds pure frozen Pydantic models (`RouterMessage`, `RouterRequest`, `RouterResult`, literals, validators) and the single shared deterministic EN/AR classifier with zero LangChain/LangGraph/vendor imports; `src/felops/ports/router.py` defines runtime-checkable `IntentRouterPort` importing only `felops.domain.router` and stdlib; all 7 `import-linter` contracts pass with zero weakening.
- [x] **AC-2 (Small-LLM intent classifier & prompt):** `LLMIntentRouter` resolves `prompts/platform/router.md` by `sub_agent_id` (falling back to an embedded prompt), bounds and truncates history/input, frames untrusted text inside XML tags with opening/closing XML frame-tag escaping, calls `LLMProvider` with `temperature=0.0`, tight `max_tokens`/`timeout_seconds`, and optional `model` override, handles one `json_validate_failed` downgrade and one transient retry inside the timeout budget, parses strict duplicate-key-free JSON over the 4 intents, and falls back deterministically on timeout/error/invalid output while logging sanitized metadata only.
- [x] **AC-3 (Graph node & backward compatibility):** `make_router_node` integrates `IntentRouterPort`, short-circuits silent modes (`human_control`, `closed`) with zero LLM and zero prompt-store calls, short-circuits empty input with zero LLM calls, passes bounded prior history excluding the latest human message, maps `assistance_requested` to `route="greeting"` + `handoff=HandoffReason.ASSISTANCE_REQUESTED`, merges `prompt_versions["router"]`, emits zero `execution_trace` entries, catches unexpected router exceptions into deterministic fallback, and keeps `make_router_node() is router`, `_contains_any`, and existing unit tests green.
- [x] **AC-4 (Configuration & Container DI):** `RouterSettings` in `src/felops/app/settings.py` and `router:` defaults in `config/default.yaml` define `enabled`, `model`, `timeout_seconds`, `max_tokens`, `max_history_messages`, `max_message_chars`, `max_history_message_chars`, and `retry_on_transient` with boolean rejection and range bounds; `Container.intent_router` auto-wires `LLMIntentRouter` when an LLM is configured and `router.enabled=True` and disables cleanly via `ROUTER__ENABLED=false`.
- [x] **AC-5 (Bilingual benchmark ≥ 90% accuracy):** A curated bilingual EN+AR benchmark in `fixtures/router/router_v1_cases.json` (~66 cases spanning policy questions, traps, status lookups, explicit/polite/paraphrased/dialect tasks, multi-turn follow-ups, greetings, natural assistance requests, priority overrides, and prompt-injection attempts) achieves `>= 90%` accuracy on live DeepSeek LLM.
- [x] **AC-6 (Live & online end-to-end verification):** Both `tests/integration/test_router_v1_live.py` and a live TCP `uvicorn` HTTP+SSE walkthrough run against live DeepSeek, Postgres 16, Qdrant, existing TEI BGE-M3 (without redownloading), and Mock Backend, verifying greeting, grounded RAG question, dialect/paraphrase tool task, multi-turn `"#1042"` follow-up, natural handoff, `human_control` zero-LLM silence, and timeout fallback with sanitized logs.

## References

- [Execution Plan — Task 4.7](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [Issue #50](https://github.com/FelOps-platform/felops-ai/issues/50)
- [System Design & Architecture §5.1, §6.2–§6.4](../../new_version/ai_system_design_and_architecture.md)
- [ADR-0013 Small-LLM Intent Router v1](../../adr/ADR-0013-small-llm-intent-router-v1.md)

## Open decisions

None.
