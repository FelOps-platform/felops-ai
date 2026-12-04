---
name: pr-prep
description: "Use when preparing a pull request description from a finished change: summary, changes, verification, risks, and rollback."
---

# Pull Request Preparation

Write the description in the shape the team's merged pull requests use:

- **Title:** a conventional-commit type and scope, a short description, and the Execution Plan task ID, for example `feat(prompts): customer_support persona and wizard block templates (task 1.6)`.
- **Summary:** what changes and why, with `closes #<issue>` when an issue exists.
- **Changes:** the key changes, grouped by area. Add a Mermaid diagram when the graph or a flow changes.
- **Verification:** exact commands and outcomes (ruff, lint-imports, pytest, Compose config, the
  harness check), plus what was observed on the local stack when behavior changed.
- **Not in this PR:** deliberately deferred work, with the task that owns it.
- **Risks and rollback**, and pre-deploy prerequisites such as new `.env.example` or
  `docker/.env.example` keys, Compose changes, or Qdrant collection and Postgres schema changes.

- Do not claim a check or review that was not completed.
- For non-trivial PRs, include a brief risk-ordered review guide (highest-risk files first; see the
  `review-guide` skill).
- Check the full change set, including untracked files, for unrelated edits and secrets. Use
  `bash bin/diff.sh` for a terminal diff that includes untracked files.
- Preparing a pull request is distinct from publishing it. Push, open, update, merge, or deploy only
  when the user explicitly requested that action.
