# ADR-0004: The Backend verifies tool execution; no AI-side verifier

Status: Accepted
Date: 2026-11-16 (on or before; first commit of the AI Service contract)
Deciders: Not recorded in the sources. AI side: the contract was committed by Gamal Osama (`052c1ae`). Backend: FelOps backend team (Backend ADR-0005).
Area: architecture, external contract

Recorded retroactively on 2026-12-04 from the sources under References.

## Context

A successful tool response does not prove that the business action happened. The 20 October design answered this with an AI-side Verifier: one live read-only check per executed call, from a verifier spec, carrying no idempotency key (commit `8c23711`, §4 Verifier; plan task 3.7).

## Decision

- The Backend verifies the execution against the provider and returns the verified outcome: `succeeded` with a result, or `failed` with an error. The AI Service consumes that outcome directly (contract §4.2).
- The AI Service has no verifier. Catalog entries carry no verifier spec and no result schema (`fixtures/README.md`; PR #121).
- A Backend failure, including a verification failure, routes to the responder with `handoff=tool_failed`. The agent never claims success (design §6.5 case 2).

## Alternatives considered

- **AI-side Verifier** (20 October design, plan task 3.7): dropped from the 16 November contract and design. The sources do not record why at that time. Later, on 27 November, Ahmed Nabil's comment on #38 gave reasons not to implement it: it would duplicate Backend checks, re-add a verifier spec the catalog had dropped, and issue a second call after a write.

## Consequences

### Benefits

- One write is exactly one Backend call, with no follow-up read (#38 comment).

### Trade-offs and risks

- The AI Service depends on the Backend's verification being correct. It has no independent check.
- Bringing an AI-side verifier back would need design and catalog changes first. #38 calls that a separate decision.
- Housekeeping: [#38](https://github.com/FelOps-platform/felops-ai/issues/38) is still open, recommended for closing as superseded. [PR #136](https://github.com/FelOps-platform/felops-ai/pull/136), which pins this behaviour in tests, is not merged.

## References

- [AI Service contract §4.2](../new_version/ai-service-contract.md) (line 205 as of `ffa6fa3`), first committed in `052c1ae`
- [Design doc §6.5](../new_version/ai_system_design_and_architecture.md)
- [`fixtures/README.md`](../../fixtures/README.md) (line 65)
- [#38 comment](https://github.com/FelOps-platform/felops-ai/issues/38#issuecomment-7222984884) and [PR #121 comment](https://github.com/FelOps-platform/felops-ai/pull/121#issuecomment-7067637590)
- [Backend ADR-0005](https://github.com/FelOps-platform/felops-backend/blob/main/docs/adr/ADR-0005-async-ai-service-v3.md)
