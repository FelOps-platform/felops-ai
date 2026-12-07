# ADR-0003: The Backend executes every tool call

Status: Accepted
Date: 2026-11-16 (on or before; first commit of the AI Service contract)
Deciders: Not recorded in the sources. AI side: the contract was committed by Gamal Osama (`052c1ae`). Backend: FelOps backend team (Backend ADR-0004).
Area: architecture, security, external contract

Recorded retroactively on 2026-12-04 from the sources under References.

## Context

Agents act on external providers such as Shopify and QuickBooks. The 20 October design had an AI-side MCP Client that fetched short-lived credentials from the Backend (commit `8c23711`, §2.3 and §4). On 26 October the AI–Backend connection was still under discussion with the Backend team (Gamal Osama on PR #120). The AI Service contract committed on 16 November settles it.

## Decision

- For tool execution, the AI Service calls only the Backend's `POST /internal/workspaces/{workspace_id}/tools/call` with `AI_IDENTITY_TOKEN`. Every call carries an idempotency key (contract §2, §4.1, §4.3).
- The Backend validates the call, fetches credentials, rechecks the connection, runs the provider call and retries transient errors (contract §4.2).
- Provider credentials and custom-action secrets never leave the Backend. The AI Service never calls a provider or custom-action URL (contract §2, §4.4).
- The AI side sees only the REST endpoint. Whether the Backend uses MCP internally is a Backend detail: #148 calls MCP internal to the Backend, and Backend ADR-0004 says its target architecture has no MCP server.

## Alternatives considered

Backend ADR-0004 records the options. A: the AI Service calls the MCP server directly. B: the Backend proxies to an MCP server. C: the Backend owns definitions and execution (selected). A and B were rejected for the extra hop and the split credential and authorization state.

## Consequences

### Benefits

- One authorization and credential boundary, in the Backend (Backend ADR-0004).
- Once #148 lands, development and production use the same connector code, and configuration selects the target (#148 acceptance criterion 7).

### Trade-offs and risks

- **Partially implemented in #148 (in progress):** `BackendConnector` (`src/felops/adapters/connector/backend.py`) calls `POST /internal/workspaces/{workspace_id}/tools/call` with `AUTH__AI_IDENTITY_TOKEN`, `mocks/mock_backend/app.py` serves that same endpoint in dev, `container.connector` wires it, and the direct `McpConnector` / `mocks/mock_mcp/` path has been removed. However, **nothing in `orchestrator/` or `api/` calls `container.connector` yet**; end-to-end tool execution and approval resume remain open until `ToolRegistry`, `PolicyEngine`, and `Executor` land (#131–#136, task 2.4).
- The Backend carries provider latency and failures (Backend ADR-0004).
- If `202 running` persists beyond `backend.max_running_polls` same-key polls, `BackendConnector` returns `execution_in_progress` (`retryable=True`) rather than treating a running duplicate as terminal success.

## Follow-ups

- [#148](https://github.com/FelOps-platform/felops-ai/issues/148) (in progress): `BackendConnector`, the Mock Backend's tool-call route, `BACKEND__URL` / `AUTH__AI_IDENTITY_TOKEN` settings, `container.connector`, and the design/plan doc updates have landed, and `McpConnector` / `mocks/mock_mcp/` have been retired; wiring a runtime caller into `orchestrator/` (`ToolRegistry`, `PolicyEngine`, `Executor`, `approval_gate` in #131–#136 / task 2.4) remains open.
- Align with the Backend team if a dedicated execution-status polling route or `202 running` expectation changes beyond same-key `tools/call` polling.

## References

- [AI Service contract §1, §2, §4](../new_version/ai-service-contract.md), first committed in `052c1ae`
- [Issue #148](https://github.com/FelOps-platform/felops-ai/issues/148) and [PR #120 comment](https://github.com/FelOps-platform/felops-ai/pull/120#issuecomment-6420629282)
- [Backend ADR-0004](https://github.com/FelOps-platform/felops-backend/blob/main/docs/adr/ADR-0004-backend-owned-tool-execution.md) and [Backend ADR-0005](https://github.com/FelOps-platform/felops-backend/blob/main/docs/adr/ADR-0005-async-ai-service-v3.md)
- [`docker/docker-compose.yml`](../../docker/docker-compose.yml) and [`src/felops/adapters/connector/backend.py`](../../src/felops/adapters/connector/backend.py)
