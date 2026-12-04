---
name: plan
description: "Use for feature-sized, risky, or under-specified work, or when invoked as /plan: clarify, explore, and write the docs/work brief and plan."
---

Plan substantial work rigorously without creating a redundant approval gate.

1. Read `AGENTS.md`, `docs/project-context.md`, the task's Execution Plan row and GitHub issue, and any `docs/work/<task-id>-<slug>/` record. For endpoint, event, or contract work, also read what the `AGENTS.md` routing table names for that area.
2. Reconcile all inputs (the Execution Plan row, the issue, design sections, the contract, and the Backend's side when the boundary is involved) and challenge ambiguous, conflicting, or risky assumptions upfront—do not agree by default or silently guess. Use `grill-me-with-doc` when requirements are genuinely under-specified.
3. Explore code, conventions, and installed library capabilities (versions pinned in `uv.lock`); use the `explorer` subagent for broad mapping.
4. For substantial work, write the brief and plan with `implementation-planner` (skip task docs for routine edits).

A clear request authorizes the work it describes. If the user asked for a plan only, present it and stop; if implementation was requested too, continue with `/implement`. Ask only about a material unresolved decision or an action `AGENTS.md` reserves for explicit authorization.
