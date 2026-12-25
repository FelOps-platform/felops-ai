# Architecture decision records

Use an ADR for a decision that is difficult to reverse or materially affects architecture, data, security, dependencies, deployment, or an external contract.

Store one decision per sequentially numbered file:

docs/adr/ADR-0001-short-title.md

Start from docs/templates/ADR-template.md or use the adr-writer skill.

- Skip ADRs for routine, easily reversible choices.
- Do not renumber or delete an accepted ADR.
- Record a reversal in a new ADR and mark the prior decision Superseded.
- A backfilled ADR says so under its header, cites its sources, and leaves out sections its sources do not support, such as Operations.

## Index

| ADR | Title | Status | Date |
|---|---|---|---|
| [ADR-0001](ADR-0001-ports-and-adapters-layering.md) | Ports-and-adapters layering, enforced by import-linter | Accepted | 2026-10-20 |
| [ADR-0002](ADR-0002-workspace-isolation.md) | Workspace isolation in the AI layer | Accepted | 2026-11-16 |
| [ADR-0003](ADR-0003-backend-executes-tool-calls.md) | The Backend executes every tool call | Accepted | 2026-11-16 (on or before) |
| [ADR-0004](ADR-0004-backend-owns-verification.md) | The Backend verifies tool execution; no AI-side verifier | Accepted | 2026-11-16 (on or before) |
| [ADR-0005](ADR-0005-backend-catalog-and-effective-tools.md) | Backend-owned catalog, local snapshot, effective tools as a pure function | Accepted | 2026-11-16 (on or before) |
| [ADR-0006](ADR-0006-file-backed-prompts.md) | File-backed prompts keyed by sub_agent_id | Accepted | 2026-12-04 |
| [ADR-0007](ADR-0007-lightweight-pdf-vision-and-image-store.md) | Lightweight CPU PDF/DOCX parsers, external Vision OCR, and interim ImageStore | Accepted | 2026-12-08 |
| [ADR-0008](ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md) | Shared Postgres pool, lightweight SQL migrations, checkpointer, and M8 catalog deferral | Accepted | 2026-12-12 |
| [ADR-0009](ADR-0009-two-node-approval-gate-interrupt.md) | Two-node approval_request and approval_gate split around LangGraph interrupt() | Accepted | 2026-12-13 |
| [ADR-0010](ADR-0010-bounded-planner-v0-port-and-hybrid-dispatch.md) | Bounded Planner v0 port separation, hybrid dispatch, and pause-safe duration caps | Accepted | 2026-12-16 |
| [ADR-0011](ADR-0011-single-ai-message-store-and-conversation-control-plane.md) | Single AI-side message store, lean conversation control plane, and MVP one-way takeover policy | Accepted | 2026-12-20 |
| [ADR-0013](ADR-0013-small-llm-intent-router-v1.md) | Small-LLM Intent Router v1, port separation, and deterministic fallback | Accepted | 2026-12-24 |
