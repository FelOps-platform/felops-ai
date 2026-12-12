# ADR-0005: Backend-owned catalog, local snapshot, effective tools as a pure function

Status: Accepted
Date: 2026-11-16 (on or before, catalog ownership; the `effective_tools` rule dates from 2026-10-20)
Deciders: Not recorded in the sources. AI side: the contract was committed by Gamal Osama (`052c1ae`); implemented by Ahmed Hasan (PR #121) and Ahmed Nabil (PRs #126, #128). Backend: FelOps backend team (Backend ADR-0006).
Area: architecture, data, external contract

Recorded retroactively on 2026-12-04 from the sources under References.

## Context

The planner, policy and executor all need the same tool definitions. A user picks the agent's tools (`S`). Each sub-agent has a platform-defined set (`P`). Neither the user nor the Backend should edit what a sub-agent can actually use (design §4.1).

## Decision

- The Backend owns the global system catalog. It pushes one full snapshot, `PUT /catalog` with `{tools: [...]}`, before the UI shows a change. The AI Service pulls `GET /catalog` at startup and keeps a read-only copy (contract §7; design §4.3).
- Each entry has eight fields: `tool_id`, `connector_id`, `description`, `parameters`, `result_summary`, `effect_summary`, `version` and `deprecated`. `tool_id` is stable and never reused, and the Backend deprecates instead of deleting (contract §7).
- The catalog has no approval flag. `requires_approval` is the user's per-agent setting in `agent_config` (contract §7; design §4.1 invariant 5).
- The effective set is `E = P ∩ S`, computed by the pure domain function `effective_tools(P, S)`. It is never an input field (design §4.1 invariants 1 and 7).

## Alternatives considered

- **Workspace action specs** (the first fixtures in PR #121: six spec files, each with an MCP tool name and a verifier): replaced by the single catalog snapshot. The 21 November comment on PR #121 says the new architecture "replaces workspace action specs with a backend-pushed system catalog". Those specs already left out `requires_approval`, because storing it there "would create a second source of truth" (PR #121 description).

## Consequences

### Benefits

- One catalog definition feeds planner, policy and executor. Sub-agent sets cannot drift from the user's selection (design §4 Tool Registry).
- `CatalogSnapshot` rejects partial entries. A missing `effect_summary` would otherwise mark a side-effecting tool as read-only and run it live in preview (PR #128).

### Trade-offs and risks

- The Tool Registry ([PR #131](https://github.com/FelOps-platform/felops-ai/pull/131)) and catalog sync (`PUT /catalog` plus startup `GET /catalog?full=true`, task 2.10, [PR #158](https://github.com/FelOps-platform/felops-ai/pull/158)) are merged. The serving copy is still in memory in `ToolRegistry._catalog` and falls back to the seed file on restart; Postgres persistence is a decision with task 3.1.
- Unknown or deprecated tools are dropped from `E` with a `config.warning`, so the AI copy depends on the Backend pushing before it changes `agent_config` (design §4.1 invariants 4 and 9).

## References

- [AI Service contract §7](../new_version/ai-service-contract.md), first committed in `052c1ae`
- [Design doc §4.1 and §4.3](../new_version/ai_system_design_and_architecture.md)
- [`src/felops/domain/tools.py`](../../src/felops/domain/tools.py) (lines 85 and 148) and [`fixtures/catalog/catalog.json`](../../fixtures/catalog/catalog.json)
- [PR #121](https://github.com/FelOps-platform/felops-ai/pull/121), [PR #126](https://github.com/FelOps-platform/felops-ai/pull/126), [PR #128](https://github.com/FelOps-platform/felops-ai/pull/128)
- [Backend ADR-0006](https://github.com/FelOps-platform/felops-backend/blob/main/docs/adr/ADR-0006-code-backed-catalogs.md): the Backend's catalog is code-backed and pushed by CI/CD
