<!-- Strip all template comments when filling out a real plan. Omit sections/subsections that do not apply (e.g. Endpoints or DB sections on non-API refactors), except Pre-deploy (write "None" when nothing is needed). -->

# Implementation plan: [Short name]

- **Status:** Draft | Planned | In Progress | Awaiting input | Done
- **Created:** YYYY-MM-DD · **Task:** [Execution Plan ID] · **Brief:** [optional link to brief.md] · **Issue:** [optional link]

<!-- Write for fast human review and fresh-session agent execution: front-load judgment calls, keep durable design separate from volatile delivery slices, and trace every slice to brief.md ACs. Use ### subheadings, compact tables, bold lead-ins, and one idea per bullet — avoid inline pseudo-JSON and backtick clutter. -->

## 1. Goal & key decisions

<!-- 1–2 sentences on what changes and why. Product non-goals live in brief.md. -->

[Goal summary.]

- **Owning docs:** [Design sections, contract sections, or ADRs — cite them instead of copying full schemas.]
- **Code blueprints:** [1–3 closest existing files to mirror, e.g. `src/felops/ports/vector.py` with `adapters/vector/qdrant.py`, or `orchestrator/nodes/retriever.py`.]
<!-- Optional: list only external assumptions that cannot be verified locally in code (e.g. third-party account settings, upstream service behavior). Omit if none. -->
- **External assumptions:** [External dependency or setting to confirm before deploy, or omit.]

### Key decisions

<!-- Summarize non-obvious technical, trade-off, and UI-alignment calls so reviewers can sign off quickly and fresh agents do not overturn settled choices. -->

| Decision | Choice | Why |
| --- | --- | --- |
| [Topic] | [Chosen approach] | [1-line rationale or alignment source] |

## 2. Contracts & pre-deploy prerequisites

### Endpoints

<!-- Omit this subsection for non-API/refactor work. State shared auth, ownership, and mount boundaries once here instead of repeating per row. -->

- **Auth & scope:** [Token and workspace rule, e.g. Backend token on `/workspaces/{workspace_id}/...`.]

| Method & Path | Contract § | Success | Errors |
| --- | --- | --- | --- |
| `POST /workspaces/{workspace_id}/...` | §3 | `202` with `job_id` | `401`, `404`, `422` |

### New payload & error contracts

<!-- Include ONLY for brand-new fields, events, validation bounds, or error shapes not yet in docs/new_version/ai-service-contract.md. Omit when the contract already defines them. -->

| Endpoint / Event | Input fields & bounds | Response / Error details |
| --- | --- | --- |
| `POST /workspaces/{workspace_id}/...` | [Required/optional fields and limits] | [Key response fields, events, or error codes] |

### Dependencies & pre-deploy

- **New packages:** [Packages added, or "None".]
- **Pre-deploy:** [New settings (`src/felops/app/settings.py`, `config/default.yaml`), new `.env.example` or `docker/.env.example` keys, Compose services, Qdrant collections, Postgres schema, or Backend-side changes — or "None".]

## 3. Technical design & invariants

<!-- Keep durable design organized by concern or workflow — independent of PR boundaries. Omit or replace inapplicable subsections for non-API/refactor work. -->

### Data, workspace scope & storage

- **State & storage:** [Graph state fields, Postgres tables, Qdrant payloads, and size limits.]
- **Workspace scope:** [How `workspace_id` scopes queries, checkpoints, caches, and logs.]
- **Redaction & I/O:** [Fields never logged or returned; timeouts and retries on outbound calls.]

### [Core workflow or subsystem]

- **[Flow / rule]:** [Node routing, state transitions, validation bounds, compensating cleanup, idempotency, or mock wiring.]

## 4. Delivery roadmap

<!-- Prefer small, vertical, independently green slices with zero premature scaffolding for later slices.
Handoff protocol: use Pending | In Progress | Done (#PR) and mark partial AC coverage as AC-1 (partial) vs AC-1. Before ending a session, update the active slice status (and top-level Status if changed) and add a brief **Session notes:** bullet under that slice only for verification evidence or deviations from this plan.
Standard checks and fresh-eyes review follow AGENTS.md. -->

### Slice 1 — [Short title] (`<branch>`)

- [ ] **Pending** · **Depends on:** None · **Satisfies:** `AC-1 (partial)`, `AC-2`
- **Scope:** [Concise deliverables.]
- **Exports / reuses:** [Helpers created for or reused from other slices — omit if none.]
- **Areas:** [Plain module/folder names and key existing entrypoints.]
- **Verification:** [How the linked `AC-*` items are shown to hold: a check, a run on the local stack, or a test the task or design calls for.]

### Slice 2 — [Short title] (`<branch>`)

- [ ] **Pending** · **Depends on:** Slice 1 · **Satisfies:** `AC-1`, `AC-3`
- **Scope:** [Concise deliverables.]
- **Areas:** [Plain module/folder names and key existing entrypoints.]
- **Verification:** [How the linked `AC-*` items are shown to hold.]

## 5. Risks, deploy order & rollback

- **Risks & mitigations:**
  - **[Risk]:** [Mitigation.]
- **Deploy order:** [Sequence for env keys, Compose or data changes, Backend-side changes, and code deploy — or "Standard deploy (no pre-deploy steps)".]
- **Rollback:** [Whether rollback is a clean `git revert` or needs a forward fix or data handling.]
