# ADR-0003: The Backend executes every tool call

Status: Accepted
Date: On or before 2026-11-16 (AI Service contract); retirement of the direct Mock MCP path decided 2026-12-04 (#148, open)
Deciders: AI team and Backend team (AI Service contract; Backend ADR-0004); #148 by Gamal Osama
Area: architecture, security, external contract

Recorded retroactively on 2026-12-04 from the sources under References.

## Context

Agents act on external providers such as Shopify and QuickBooks. The 20 October design had an AI-side MCP Client that fetched short-lived credentials from the Backend (commit `8c23711`, §2.3 and §4). On 26 October the AI–Backend connection was still under discussion with the Backend team (Gamal Osama on PR #120). The AI Service contract committed on 16 November settles it.

## Decision

- For tool execution, the AI Service calls only the Backend's `POST /internal/workspaces/{workspace_id}/tools/call` with `AI_IDENTITY_TOKEN`. Every call carries an idempotency key (contract §2, §4.1, §4.3).
- The Backend validates the call, fetches credentials, rechecks the connection, runs the provider call and retries transient errors (contract §4.2).
- Provider credentials and custom-action secrets never leave the Backend. The AI Service never calls a provider or custom-action URL (contract §2, §4.4).
- The AI Service does not speak MCP. #148 calls MCP an internal detail of the Backend. Backend ADR-0004 says the Backend's target architecture has no MCP server. Either way, the AI side sees only the REST endpoint.
- Development uses the same path: AI Service, then the Mock Backend, then a deterministic mock result. The direct AI-to-Mock-MCP path is to be retired; #148 is open.

## Alternatives considered

Backend ADR-0004 records the options. A: the AI Service calls the MCP server directly. B: the Backend proxies to an MCP server. C: the Backend owns definitions and execution (selected). A and B were rejected for the extra hop and the split credential and authorization state.

## Consequences

### Benefits

- One authorization and credential boundary, in the Backend (Backend ADR-0004).
- Once #148 lands, development and production use the same connector code, and configuration selects the target (#148 acceptance criterion 7).

### Trade-offs and risks

- **The code does not match yet.** As of `ffa6fa3` the only connector adapter in `src/` is the MCP adapter (`src/felops/adapters/connector/mcp.py`), no Backend connector exists, `mocks/mock_mcp/` still exists, Compose passes `MOCK_MCP_URL` to the API, and `src/` defines no outbound `AI_IDENTITY_TOKEN`. #148 is open.
- The design doc still names an "MCP Client" (lines 49, 132 and 582).
- The Backend carries provider latency and failures (Backend ADR-0004).

## Follow-ups

- [#148](https://github.com/FelOps-platform/felops-ai/issues/148): add the Backend REST connector and the Mock Backend route, retire the Mock MCP path, update the design doc and plan.

## References

- [AI Service contract §1, §2, §4](../new_version/ai-service-contract.md), first committed in `052c1ae`
- [Issue #148](https://github.com/FelOps-platform/felops-ai/issues/148) and [PR #120 comment](https://github.com/FelOps-platform/felops-ai/pull/120#issuecomment-6420629282)
- [Backend ADR-0004](https://github.com/FelOps-platform/felops-backend/blob/main/docs/adr/ADR-0004-backend-owned-tool-execution.md) and [Backend ADR-0005](https://github.com/FelOps-platform/felops-backend/blob/main/docs/adr/ADR-0005-async-ai-service-v3.md)
- [`docker/docker-compose.yml`](../../docker/docker-compose.yml) (line 104 as of `ffa6fa3`)
