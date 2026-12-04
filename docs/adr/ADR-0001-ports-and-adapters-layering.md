# ADR-0001: Ports-and-adapters layering, enforced by import-linter

Status: Accepted
Date: 2026-10-20
Deciders: Not recorded in the sources. The rule is in the first design doc (commit `8c23711`, Ahmed Nabil); Gamal Osama added the first import-linter contract (PR #115, task 0.1).
Area: architecture, dependencies

Recorded retroactively on 2026-12-04 from the sources under References.

## Context

The AI Service swaps vendors for LLMs, vector stores, embeddings, prompts, memory and connectors. The design doc wants those swaps to leave orchestration code untouched. The rule was in the first design doc of 20 October (commit `8c23711`, §5).

## Decision

- Every swappable component sits behind a Protocol in `ports/`. A swap means implementing the Protocol, registering the adapter and changing config. Orchestration code is never edited (design §5 "Rule", §5.3 "Ports & Adapters").
- The layering is checked in CI by import-linter. As of `ffa6fa3`, `pyproject.toml` holds five contracts:
  - layers, from top to bottom: `api` > `app` > `orchestrator | services | adapters` > `observability` > `ports` > `domain`;
  - `orchestrator` imports only `ports` and `domain`, with no web, HTTP or LiteLLM packages;
  - `services` do not import `adapters` or `httpx`;
  - `domain` does not import vendor I/O or web frameworks;
  - `ports` depend only on `domain`, with no vendor, LangChain or LangGraph imports.
- Each Protocol is meant to have one shared contract test suite that runs against every adapter (design §5). Several ports have one in `tests/unit/ports/`; the full suite for every Protocol and adapter is plan task 10.8.

## Alternatives considered

Not recorded in the sources.

## Consequences

### Benefits

- Provider and store swaps stay inside `adapters/` and config (design §5.2).
- A layer violation fails CI instead of surfacing in review.

### Trade-offs and risks

- The import-linter contracts grew over time: one contract in PR #115 (20 Oct), four in PR #129 (`8204fb9`, 26 Nov) and the `services` contract in `7d0f3a1` (PR #138, 29 Nov). A new top-level package must be placed in the `layers` list because the contract is `exhaustive`.

## References

- [Design doc §5 and §5.3](../new_version/ai_system_design_and_architecture.md) (lines 209-218 and 287 as of `ffa6fa3`)
- [`pyproject.toml`](../../pyproject.toml) import-linter contracts (lines 47-109 as of `ffa6fa3`)
- Original design doc, commit `8c23711` (`docs/ai_system_design_and_architecture.md` §5, line 199)
- [PR #115](https://github.com/FelOps-platform/felops-ai/pull/115): CI and the first import-linter contract
- [PR #129](https://github.com/FelOps-platform/felops-ai/pull/129): "4 import-linter contracts enforcing Design §5 layer boundaries"
- Execution plan task 0.1: [Execution Plan](../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md) §3 P0
