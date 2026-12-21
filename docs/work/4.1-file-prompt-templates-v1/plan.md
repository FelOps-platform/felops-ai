# Implementation plan: File prompt templates v1

- **Status:** Done
- **Created:** 2026-12-19 · **Task:** 4.1 · **Brief:** [brief.md](brief.md) · **Issue:** [#44](https://github.com/FelOps-platform/felops-ai/issues/44)

## 1. Goal & key decisions

Wire file-backed prompt resolution (`sub_agent_id → platform`) into every prompt-bearing node (`router`, `planner`, `reasoner`, `responder`), extract general tool-block templates using `[[slot]]` placeholders, and record SHA-256 content-hash versions in `AgentState.prompt_versions` and `PlanResult.prompt_versions` without breaking existing contracts or deterministic behavior.

- **Owning docs:** `docs/new_version/ai_system_design_and_architecture.md` (§2.3, §4 Prompt Registry, §4.2, §4.3, §5.1, §5.2, §6.2), `docs/project-context.md`.
- **Code blueprints:** `src/felops/adapters/prompts/file_store.py`, `src/felops/domain/prompts.py`, `src/felops/orchestrator/nodes/reasoner.py`, `src/felops/services/planner.py`.
- **External assumptions:** GitHub issue #44 could not be fetched (`gh` returned `401 Bad credentials`); confirm no extra requirements exist on the issue body.

### Key decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Router & responder execution | Keep deterministic; wire `prompt_store` to resolve templates and record hashes | LLM router v1 is Task `4.7` (depends on `4.2`); keeps existing behavior and tests intact |
| Version storage location | Add `prompt_versions: dict[str, str]` (overwrite, reset in `guardrails_in`) and append-only `prompt_version_history` (appended in `responder`) on `AgentState`, plus `PlanResult.prompt_versions` | Captures all hashes sequentially and preserves multi-turn history without new `STATE_TYPES` or uncontracted `EventType` values |
| External SSE payloads | Keep `message.final` strictly at Contract §9 (`message_id`, `text`, `citations`) | Avoids drifting the shared Backend contract; Task `4.4` (`/trace`) exposes internal run metadata |
| Router trace event | Emit no `TraceEvent` from `router`; return `prompt_versions` on state update | Preserves the explicit invariant in `nodes/router.py` ("tests intentionally prohibit a router event") |
| Slot syntax | Generalize single-pass `render_slots(template, values)` in `domain/prompts.py` using `[[slot]]` | Reuses `wizard_block.md` convention and avoids `str.format` brace collisions with JSON inside prompts |
| Tool-block templates | Add `prompts/platform/tool_block.md` (`[[tool_ids]]`) and `prompts/platform/planner_tool_block.md` (`[[tools_list]]`) | Covers planner and reasoner general tool-block slots while keeping secondary safety/fallback strings intact |

## 2. Contracts & pre-deploy prerequisites

### Dependencies & pre-deploy

- **New packages:** None.
- **Pre-deploy:** None. All new templates live under the existing `prompts/platform/` directory read by `PromptSettings.root`. No settings, env keys, Compose services, Postgres migrations, or Backend changes are required.

## 3. Technical design & invariants

### Data, workspace scope & storage

- **State & storage:**
  - `AgentState.prompt_versions: dict[str, str]` defaults to `{}` and uses plain overwrite semantics (each node returns `{**state.prompt_versions, ...}`).
  - `AgentState.prompt_version_history: Annotated[list[dict[str, Any]], operator.add]` defaults to `[]` and receives one `{message_id, sub_agent_id, versions}` snapshot per finalized turn in `responder`, preserving multi-turn hashes across `guardrails_in` resets without adding uncontracted `EventType` entries to `execution_trace`. `message_service.py` also logs the latest `prompt_versions` at `INFO` when a job completes.
  - `PlanResult.prompt_versions: dict[str, str]` defaults to `{}` while retaining `PlanResult.prompt_version: str | None = None` for backward compatibility.
  - No new Pydantic classes or `StrEnum` types are added, so `STATE_TYPES` for checkpoint serialization stays unchanged.
- **Per-turn isolation:** `guardrails_in._reset_transient_state()` resets `prompt_versions` to `{}` on every turn so checkpointed conversations never retain stale hashes.
- **Workspace scope:** Prompt templates are platform- or sub-agent-scoped (`prompts/<sub_agent_id>/<name>.md` → `prompts/platform/<name>.md`), never workspace-scoped (design §2.3).
- **Redaction & I/O:** Only template names and `sha256:<16 hex>` digests are stored in state; raw template text is never copied into `prompt_versions` or events. `FilePromptStore` already validates path segments against `_SAFE_ID` and checks root containment.

### Template rendering & node resolution

- **Shared slot renderer:** `render_slots(template, values, *, label="template")` in `domain/prompts.py` substitutes `[[slot]]` placeholders in one pass so inserted values are never re-scanned. Unknown slots are logged and dropped. `render_wizard_block` reuses the same regex and escaping rules.
- **Prompt templates added:**
  - `prompts/platform/tool_block.md` — reasoner tool-use instruction block with `[[tool_ids]]`.
  - `prompts/platform/planner_tool_block.md` — planner effective-tools block with `[[tools_list]]`.
- **Node resolution:**
  - `router`: `make_router_node(prompt_store=None)` resolves `"router"` by `state.sub_agent_id`; keeps `router(state)` wrapper for existing callers; emits no trace event.
  - `services/planner.py`: resolves `"planner"`, `"persona"`, `"wizard_block"`, and `"planner_tool_block"` by `request.sub_agent_id`; populates `PlanResult.prompt_versions` and `PlanResult.prompt_version`.
  - `nodes/planner.py`: merges `result.prompt_versions` (or fallback `{"planner": result.prompt_version}`) into `state.prompt_versions`.
  - `reasoner`: resolves `"default"`, `"persona"`, `"wizard_block"`, and (when `effective_specs` is non-empty) `"tool_block"` by `state.sub_agent_id`; merges all resolved hashes into `state.prompt_versions`.
  - `responder`: `make_responder_node(*, llm_configured=False, prompt_store=None)` resolves `"responder"` by `state.sub_agent_id` and merges its hash into `state.prompt_versions`; keeps deterministic EN/AR replies and Contract §9 `message.final` payload.
  - `graph.py`: passes `prompt_store` into `make_router_node`, `make_reasoner_node`, and `make_responder_node`.
- **Fallback rule:** Every node catches `PromptNotFound` (and handles `prompt_store=None`), logs at debug level, and falls back to its embedded default without failing the turn.

## 4. Delivery roadmap

### Slice 1 — Domain helpers, tool-block templates & Planner (`seif/feat/4.1-file-prompt-templates-v1`)

- [x] **Done (local, unpushed)** · **Depends on:** None · **Satisfies:** `AC-2`, `AC-3 (partial)`, `AC-4 (partial)`
- **Scope:** Add `render_slots` in `domain/prompts.py`; add `prompt_versions` to `PlanResult` and `AgentState`; add `prompts/platform/tool_block.md` and `prompts/platform/planner_tool_block.md`; wire `planner_tool_block` and full `prompt_versions` collection in `services/planner.py`.
- **Areas:** `src/felops/domain/{prompts,plan,state}.py`, `prompts/platform/`, `src/felops/services/planner.py`, unit tests.
- **Verification:** Unit tests for `render_slots`, `FilePromptStore` resolution of all templates, and `Planner` returning `prompt_versions` with `[[tools_list]]` rendered and fallback on missing store/templates.

### Slice 2 — Graph node wiring, version accumulation & docs (`seif/feat/4.1-file-prompt-templates-v1`)

- [x] **Done (local, unpushed)** · **Depends on:** Slice 1 · **Satisfies:** `AC-1`, `AC-3`, `AC-4`, `AC-5`
- **Scope:** Reset `prompt_versions` in `guardrails_in`; add `make_router_node(prompt_store=...)`; merge `result.prompt_versions` in `nodes/planner.py`; resolve `tool_block` and merge hashes in `reasoner`; accept `prompt_store` and merge `"responder"` hash in `responder`; wire `prompt_store` in `graph.py`; update `docs/project-context.md` verified state.
- **Areas:** `src/felops/orchestrator/nodes/{guardrails,router,planner,reasoner,responder}.py`, `src/felops/orchestrator/graph.py`, unit/integration tests, `docs/project-context.md`.
- **Verification:** 18/18 Task 4.1 tests pass, `test_guardrails_node.py` 11/11 pass, targeted orchestrator suite 345/345 pass, `ruff check .` clean, `lint-imports` 7/7 kept; fresh-eyes reviewer returned Go-with-fixes and all minor findings were resolved.
- **Session notes:** Local Windows environment blocked `psycopg_binary` DLL (16 collection errors) and raised symlink/case-sensitivity errors in 4 pre-existing tests (`test_file_prompt_store.py`, `test_image_store.py`). CI on Linux will run the full suite.
- **Review-fix pass (2026-12-19):** Addressed docs-grounded review findings: added `AgentState.prompt_version_history` (written in `responder`) + `INFO` log in `message_service.py` (Major #1); gated `reasoner` `tool_block` hash on the winning `_run_once` attempt (Mid #2); gated `wizard_block` hash on non-empty rendered output in `planner` and `reasoner` (Mid #3); documented deterministic resolution-only behavior on `router`/`responder` (Mid #4); skipped `router` prompt resolution in `human_control` mode (Small #5); added `tool_block.md` ↔ `_format_tool_use_instruction` parity test (Small #7); synced Design §6.1 `AgentState` sketch (Small #8). Secondary reasoner instruction constants stay embedded pending scope decision (Small #6); GitHub issue #44 body still requires manual browser check due to local `gh` 401 (Small #9).

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **Template edit breaks tool-use instructions:** Keep existing embedded fallback strings and cover `[[tool_ids]]`/`[[tools_list]]` rendering in unit tests.
  - **Stale hashes leaked across turns:** Reset `prompt_versions` to `{}` in `guardrails_in._reset_transient_state()` and assert in a multi-turn test.
  - **Extra disk reads per turn:** `FilePromptStore` reads small UTF-8 files (`< 2 KB`) per node call, matching the existing design decision in `adapters/prompts/file_store.py`.
- **Deploy order:** Standard deploy (no pre-deploy steps).
- **Rollback:** Clean `git revert` — no schema, contract, or persistent data changes.
