# ADR-0002: Workspace isolation in the AI layer

Status: Accepted
Date: 2026-11-16 (path parameter); `NameSpace` rule 2026-10-24; fail-closed inbound auth 2026-11-25
Deciders: Not recorded for the path parameter (code `906e372` and docs `052c1ae`, both by Gamal Osama). The `NameSpace` rule came from Gamal Osama's review and Ahmed Hasan's change in PR #117; fail-closed auth from Gamal Osama's commit `727d94d` (PR #120).
Area: security, data, architecture

Recorded retroactively on 2026-12-04 from the sources under References.

## Context

One AI Service serves many workspaces. Retrieval, memory, checkpoints and caches must never mix data across workspaces. The Backend authenticates users and enforces roles. The AI Service trusts the workspace context the Backend supplies (design §10).

## Decision

- `workspace_id` comes from the `/workspaces/{workspace_id}/` path parameter. One dependency, `get_workspace_context()`, sets it once at ingress into a `WorkspaceContext` contextvar (design §2.3, §7; contract §2; `src/felops/api/deps.py`). The design also has it copied into graph state, background tasks, logs and traces, and makes it a required argument for repositories (design §2.3).
- The workspace context is built only after the inbound bearer token passes. `get_workspace_context` depends on `verify_backend_identity`, which fails closed with `500` when the token is not configured and returns `401` on a mismatch (`src/felops/api/deps.py`; Gamal Osama's commit `727d94d` in PR #120).
- Vector scoping comes only from `NameSpace.workspace_id`. `workspace_id` is never a `Filter` key (PR #117; design §2.3; `domain/retrieval_types.py`).
- The checkpoint thread is `{workspace_id}:{conversation_id}`, and cache keys are prefixed by workspace (design §2.3). `WorkspaceContext` rejects a `workspace_id` that contains `:` (`domain/workspace.py`).

## Alternatives considered

- The 20 October design read the workspace from an `X-Workspace-Id` header (commit `8c23711`, §2.3). It changed to the path parameter on 16 November (code in commit `906e372`, docs in `052c1ae`). The sources do not record why.
- PR #117 first required adapters to reject filters that lacked `workspace_id`. Gamal Osama's review (23 Oct) flagged this as a second source of truth for scoping, and Ahmed Hasan moved scoping to `NameSpace` only (24 Oct).

## Consequences

### Benefits

- A vector call cannot be made without a validated workspace scope (PR #117).

### Trade-offs and risks

- The isolation relies on the Backend sending the right `workspace_id`. The AI Service does not check it against users or roles (design §10).
- PR #117 added a two-workspace isolation test for the vector store port. The CI isolation test across retrieval, memory and cache (design §2.3) is plan task 9.3, after the two-workspace leakage test v0 in task 5.9; neither is built yet.

## References

- [Design doc §2.3, §7 and §10](../new_version/ai_system_design_and_architecture.md) (lines 84-97, 429 and 578 as of `ffa6fa3`)
- [AI Service contract §2](../new_version/ai-service-contract.md)
- [`src/felops/api/deps.py`](../../src/felops/api/deps.py) (lines 45-76) and [`src/felops/domain/workspace.py`](../../src/felops/domain/workspace.py)
- [PR #117](https://github.com/FelOps-platform/felops-ai/pull/117) and [PR #120](https://github.com/FelOps-platform/felops-ai/pull/120)
- [Execution Plan](../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md) tasks 1.1, 5.9 and 9.3
