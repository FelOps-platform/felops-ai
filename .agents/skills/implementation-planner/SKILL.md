---
name: implementation-planner
description: "Use for feature-sized or risky work that needs a written plan: create docs/work/<slug>/plan.md from the plan template, alongside the brief."
---

# Implementation Planner

Write `docs/work/<task-id>-<slug>/plan.md` from
[`docs/templates/implementation-plan-template.md`](../../../docs/templates/implementation-plan-template.md),
next to a crisp, plain-language `brief.md` ([`feature-template.md`](../../../docs/templates/feature-template.md)) when the
Execution Plan row and issue leave the behavior open.
Strip all template HTML comments and omit inapplicable subsections when filling out real docs.

Apply spec-driven development practices so human reviewers can approve fast and fresh-context agents can implement cleanly without guessing:

1. **Split product intent from technical design:** In `brief.md`, link `Plan:` in the header, keep `Non-goals` (don't repeat them in `plan.md`), short happy-path `User flows`, optional product constraints, and numbered observable `Acceptance criteria` (`AC-1`, `AC-2`, …) covering authz, isolation, bounds, and recovery without generic process boilerplate.
2. **Front-load judgment calls:** Put non-obvious technical, trade-off, and UI/ticket/doc alignment choices in a compact `Key decisions` table at the top of `plan.md` so reviewers sign off quickly and fresh agents do not overturn settled choices. Note only external assumptions that cannot be verified locally in code.
3. **Separate durable design from volatile delivery:** Put slice-agnostic architecture and flow invariants under `Technical design & invariants` grouped by subsystem/workflow, and keep `Delivery roadmap` thin and checkable—using `Slice 1`, `Slice 2`, … (preferring vertical slices) with explicit `Depends on`, `Satisfies: AC-*` (supporting `AC-1 (partial)`), plain module areas, how each AC is verified, and explicit handoff status (`Pending` | `In Progress` | `Done (#PR)`).
4. **Close contract and trap gaps without boilerplate:** When new request, response, event, or error shapes are not yet in `docs/new_version/ai-service-contract.md`, summarize them in a compact contract table instead of inline pseudo-JSON and flag the Backend-side change. Spell out graph state fields, workspace scoping, timeouts and retries, idempotency, concurrency/cleanup rules, deploy order vs. rollback, and the closest existing code to mirror; cite living docs instead of repeating full schemas or `AGENTS.md` check tables.
5. **Prevent drift and enforce coupling:** Keep specs small enough for careful human review (split oversized scope into smaller deliverable slices), tie each AC to how it is verified (an existing check, a run on the local stack, or a test the task or design calls for), and update slice status, deviations, and living docs in the same PR whenever behavior changes during implementation.
6. **Write clean Markdown and verify honestly:** Use bulleted metadata headers, `###` subheadings, compact non-wrapping tables, bold lead-ins, and one idea per bullet—avoid semicolon-packed paragraphs, inline pseudo-JSON in prose, and backtick clutter. Verify installed SDK/library APIs before locking designs, keep each PR independently green with zero premature scaffolding, and skip speculative filename walls or pre-scripted commit titles.
