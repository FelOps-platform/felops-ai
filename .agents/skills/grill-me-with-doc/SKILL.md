---
name: grill-me-with-doc
description: "Use before implementation when a request is vague, feature-sized, or high-risk: ask clarifying questions, then produce a brief in docs/work/."
---

# Grill Me With Doc

Use before implementation when requirements are unclear, feature-like, or high-risk.

## Ask about

- Business goal and target user/persona.
- Current pain and expected behavior.
- In scope and out of scope.
- Acceptance criteria.
- UI/API/data model needs.
- Permissions, privacy, and security concerns.
- Edge cases, examples, screenshots, and priority.

## Output

Put the answers where the task already lives: the GitHub issue for small additions, or
`docs/work/<task-id>-<slug>/brief.md` from `docs/templates/feature-template.md` when the task is
substantial (see `docs/work/README.md`). Do not restate the Execution Plan row; link it. Skip the doc
entirely for trivial, low-risk changes.

Prefer concise questions first; do not overwhelm the user with every possible question if some
are irrelevant.
