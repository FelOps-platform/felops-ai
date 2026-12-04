# Work records

Work is tracked by Execution Plan task ID (`docs/new_version/Felops AI Repo — Execution Plan.md`)
and its GitHub issue. Most tasks need nothing here: the plan row gives the scope, owner, dependencies
and "Done when", the issue holds the discussion, and the pull request holds the evidence.

Create a folder only for substantial, multi-PR or risky tasks:

```text
docs/work/<task-id>-<short-slug>/     for example docs/work/3.11-ingestion-status/
  brief.md   what and why the plan row leaves open: non-goals, flows, numbered acceptance criteria, open decisions
  plan.md    how: key decisions, contract gaps, durable design, a thin delivery roadmap
```

- **One folder per task.** No per-type folders, archives or copies of the plan row; link to it.
- **Skip what is already written.** No `brief.md` when the plan row and issue already define the
  behavior; `plan.md` alone is fine.
- **Keep it reviewable.** If a brief or plan is too long to read carefully, split the task into
  smaller slices.
- **Separate intent from design.** `brief.md` has numbered, observable acceptance criteria (`AC-1`,
  `AC-2`, …) and no code internals. `plan.md` front-loads a `Key decisions` table, keeps durable design
  apart from delivery slices, and traces each slice to the criteria it satisfies.
- **Status in the same PR.** Track `Draft → Planned → In Progress → Done` (`Awaiting input` when
  blocked) and per-slice status (`Pending`, `In Progress`, `Done (#PR)`). Mark `Done` once "Done when"
  and the acceptance criteria hold.
- **No silent drift.** When behavior or a contract changes during implementation, update the brief,
  the plan and the owning design section in the same PR, and `docs/project-context.md` when the
  verified technical state changes.
- **Readable Markdown.** `###` subheadings, compact tables, bold lead-ins, one idea per bullet; no
  pseudo-JSON in prose, speculative filename lists or pre-written commit titles.
