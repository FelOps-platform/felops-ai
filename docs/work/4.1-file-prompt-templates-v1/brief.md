# Feature brief: File prompt templates v1

- **Status:** Done
- **Created:** 2026-12-19 · **Plan:** [plan.md](plan.md) · **Issue:** [#44](https://github.com/FelOps-platform/felops-ai/issues/44)

## Context & goal

Prompt instructions are currently split between six Markdown files under `prompts/` and hardcoded strings inside the planner and reasoner. Only the planner and reasoner resolve templates by `sub_agent_id`, and resolved template versions are not persisted on run state or traces.

Task 4.1 makes file-backed prompt templates the single source of truth across all prompt-bearing nodes (`planner`, `router`, `reasoner`, `responder`), extracts general tool-block slots into template files, and records SHA-256 content-hash versions for every template resolved during a turn. This gives Task `4.4` (`/trace`), Task `4.7` (LLM router v1), and Task `8.9` (prompt CI eval gate) consistent template resolution and version traceability.

- **Product constraints:**
  - `router` and `responder` remain deterministic in Task 4.1; LLM routing belongs to Task `4.7`.
  - No `router` event is emitted on the conversation stream.
  - External SSE `message.final` payloads remain unchanged from Contract §9 (`message_id`, `text`, `citations`).
  - Templates are resolved strictly by `sub_agent_id` with fallback to `platform`; they are never workspace-scoped.

## Non-goals

- Switching `router` or `responder` to live LLM calls (router LLM v1 is Task `4.7`).
- Building the durable Postgres events table or `GET /trace` endpoint (Task `4.4`).
- Adding new Contract §9 webhook or SSE event types.
- Adding a prompt CI eval gate or Langfuse prompt tracing (Tasks `8.6`, `8.9`).
- Rewriting or adding sub-agent overrides beyond existing `customer_support` templates.

## User flows

1. **Sub-agent prompt override:** A platform engineer places an override file under `prompts/<sub_agent_id>/`. On the next turn for that sub-agent, the matching node resolves the override without a service restart and records the new content hash; templates without an override fall back to `prompts/platform/`.
2. **Tool-block template rendering:** On a turn with effective tools, the planner and reasoner load their tool-block templates, insert the runtime tool list/IDs in a single safe pass, and record the template hashes alongside the other resolved prompt hashes.
3. **Traceable prompt versions:** After a turn runs through the graph, the recorded prompt version map contains every resolved template name and its `sha256:<16 hex>` hash, reset cleanly on the next turn.

## Acceptance criteria

- [x] **AC-1 (All prompt-bearing nodes resolve by `sub_agent_id`):** On a turn with a configured prompt store, `router`, `planner`, `reasoner`, and `responder` each resolve their templates using the active `sub_agent_id` with fallback to `platform`, and prefer `prompts/<sub_agent_id>/<name>.md` when present.
- [x] **AC-2 (Tool-block templates exist and render safely):** `planner_tool_block` and `tool_block` file templates exist under `prompts/platform/`, render runtime tool slots (`[[tools_list]]`, `[[tool_ids]]`) in one pass without re-scanning inserted values, and drop/log unknown slots.
- [x] **AC-3 (Content-hash versions recorded and isolated per turn):** Every template applied on a turn records its `sha256:<16 hex>` hash in `prompt_versions` without leaking hashes from a previous checkpointed turn; `responder` appends a per-turn snapshot to `AgentState.prompt_version_history` so prior turns remain traceable in the checkpointer, and `message_service.py` logs the turn's map on job completion. Editing a template file changes its recorded hash on the next run without restarting.
- [x] **AC-4 (Fallback and missing-store resilience):** When `prompt_store` is unconfigured or a template file is missing, nodes fall back to their existing embedded instructions without crashing or failing the turn.
- [x] **AC-5 (Existing behavior and contracts preserved):** `router` stays deterministic and emits no trace event, `responder` stays deterministic with localized EN/AR copy, and external `message.final` SSE payloads keep the exact Contract §9 shape.

## References

- [Execution Plan](../new_version/Felops%20AI%20Repo%20—%20Execution%20Plan.md) — Task 4.1 row
- [AI System Design and Architecture](../new_version/ai_system_design_and_architecture.md) — §2.3, §4 Prompt Registry, §4.2, §4.3, §5.1, §5.2, §6.2
- [Project context](../../project-context.md)

## Open decisions

- **Issue #44 body verification:** GitHub CLI returned `401 Bad credentials`, so confirm whether issue #44 lists any additional requirements beyond the Execution Plan row.
- **SSE vs. internal-only `prompt_versions`:** Plan defaults to storing `prompt_versions` on `AgentState` (and `PlanResult`) only, keeping Contract §9 `message.final` SSE payloads untouched until Task `4.4` exposes `/trace`. Confirm if you also want it attached to internal `TraceEvent.data`.
- **Tool-block extraction depth:** Plan extracts `tool_block.md` (reasoner) and `planner_tool_block.md` (planner). Confirm if the four secondary reasoner instruction strings (`_NO_LIVE_TOOLS_INSTRUCTION`, `_TOOL_ONLY_INSTRUCTION`, `_CLARIFICATION_NO_TOOLS_INSTRUCTION`, `_format_active_plan_step_instruction`) should stay embedded for now or move into `prompts/platform/` in this task.
