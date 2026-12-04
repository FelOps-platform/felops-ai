# ADR-0006: File-backed prompts keyed by sub_agent_id

Status: Accepted
Date: 2026-12-04
Deciders: Gamal Osama (author of PR #147); merged by Ahmed Hasan
Area: architecture, data

Recorded retroactively on 2026-12-04 from the sources under References.

## Context

The earlier design planned a Prompt Registry in Postgres. It had versions, overrides per workspace, agent, sub-agent and node, and a rollback mechanism (design §2.3 and §4 before `841ec15`; old plan task 4.1). PR #147 says prompts rarely change once tuned, so that was overengineering. Per-agent customization already comes from `agent_config.instructions` through the wizard block.

## Decision

- Prompts are Markdown files under `prompts/`, versioned in Git (design §2.3, §4 Prompt Registry).
- Resolution order: `prompts/<sub_agent_id>/<name>.md`, then `prompts/platform/<name>.md`. Prompts are never workspace-scoped (design §2.3).
- The `PromptStore` port has one method, `resolve(name, sub_agent_id=None)`. The file adapter returns a content-hash version (`src/felops/ports/prompts.py`, `src/felops/adapters/prompts/file_store.py`).
- Rollback is a Git revert. A CI eval gate on prompt changes is planned (plan task 8.9).

## Alternatives considered

- **Postgres Prompt Registry with workspace and agent overrides** (previous design and plan task 4.1): rejected in PR #147 as overengineering for prompts that rarely change.

## Consequences

### Benefits

- Templates are reviewable in pull requests. Each resolved prompt carries a content-hash version (`PromptVersion`); recording it in run traces is planned (plan task 4.1).
- No prompt database. PR #147 removed `PromptContext`, the workspace scopes and the `prompts.source` setting.

### Trade-offs and risks

- The earlier design promised that "prompt changes ship without deploys" (commit `8c23711`, §4). The store rereads files on every call, but the image copies `prompts/` at build time (`docker/Dockerfile` line 7, PR #129), so a deployed prompt change needs a rebuilt image.
- There is no per-workspace prompt override. Customization must fit `agent_config.instructions`.

## References

- [PR #147](https://github.com/FelOps-platform/felops-ai/pull/147), commit `841ec15` (the doc diff shows the replaced plan tasks)
- [Design doc §2.3, §4 and §5.2](../new_version/ai_system_design_and_architecture.md) (line 91 as of `ffa6fa3`)
- [Execution Plan](../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md) tasks 4.1 and 8.9
- [`src/felops/ports/prompts.py`](../../src/felops/ports/prompts.py) and [`src/felops/adapters/prompts/file_store.py`](../../src/felops/adapters/prompts/file_store.py)
