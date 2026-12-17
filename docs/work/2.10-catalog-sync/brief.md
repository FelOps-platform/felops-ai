# Feature brief: Catalog sync (Task 2.10)

- **Status:** Done ([#158](https://github.com/FelOps-platform/felops-ai/pull/158))
- **Created:** 2026-12-11 · **Plan:** [plan.md](plan.md) · **Issue:** [#142](https://github.com/FelOps-platform/felops-ai/issues/142)

## Context & goal

`ToolRegistry` (task 2.1) loads a seed catalog from `tools.catalog_path` at boot, and Graph v2 (task 2.4), `Executor`, and `PolicyEngine` read tools only through that local copy. The Backend owns the real system catalog ([ADR-0005](../../adr/ADR-0005-backend-catalog-and-effective-tools.md)), yet today there is no way for it to replace the seed: no push endpoint applies, and nothing pulls the catalog at startup, so the copy can drift from what the Backend shows users.

This task closes that gap in both directions (contract §7): the Backend pushes one full snapshot to `PUT /catalog` before the UI shows a change, and the AI Service pulls `GET /catalog?full=true` during startup. A failed pull leaves the seed catalog serving, so catalog sync can improve freshness without becoming a boot dependency.

- **Product constraints:**
  - **Backend-owned, read-only local copy:** One global snapshot, no workspace parameter, and the catalog carries no approval flag (approval stays per agent in `agent_config`).
  - **Validate before swapping:** A bad push or pull must never replace a working copy, partially or for one tool at a time; `tool_id` values are stable, never reused, and tools are deprecated rather than deleted.
  - **Fail-soft startup:** When the Backend is unreachable or returns something unusable at boot, the service still starts on the seed catalog and logs the failure instead of refusing traffic.

## Non-goals

- **Full `config:validate` diagnostics (`unknown_tool`, `tool_removed`, `tool_unreachable`):** Owned by task `4.10`; the minimal task 2.5 stub keeps answering, now over synced snapshots.
- **Backend-side endpoint alignment (`GET /internal/catalog` today):** Flagged in [plan.md](plan.md) for the post-Phase-2 consolidated contract-sync PR; this task does not edit `docs/new_version/` or the Backend.
- **Durable catalog persistence:** The copy lives in process, seeded from file, refreshed by pull at startup and by pushes during the run; no Postgres catalog table is introduced here.
- **Partial updates and per-workspace catalogs:** Pushes and pulls move the full global snapshot only.
- **Approval gate, planner, and preview behavior:** Owned by later Phase 3/4 tasks; sync only changes where tool definitions come from.

## User flows

1. **Startup pull initializes the catalog:** The service boots with a Backend configured, fetches the full catalog before it starts serving, validates it, and answers tool questions from the fetched snapshot instead of the seed.
2. **Backend pushes an updated catalog:** The Backend adds, deprecates, or re-schemas a tool and pushes the full snapshot; the service applies it without a restart, and later effective-tool and argument checks see the new definitions.
3. **Backend unreachable at startup:** The pull fails after bounded retries (or immediately on a non-retryable rejection) and the service boots on the seed catalog, logging the failure rather than looping or refusing to start.
4. **Invalid push rejected, prior catalog intact:** A malformed or schema-invalid snapshot is refused with a redacted error, and every tool definition from before the attempt keeps serving unchanged.
5. **Predefined tool missing or deprecated in the snapshot:** The tool drops out of effective sets as before, startup logging names the affected predefined ids, and neither boot nor the push is rejected because of it.

## Acceptance criteria

- [x] **AC-1 (Push applies without restart):** An authenticated `PUT /catalog` carrying a valid full snapshot returns `200 {"applied": true}`, and subsequent effective-tool and argument-validation reads use the pushed definitions; repeating the same push still returns applied.
- [x] **AC-2 (Startup pull initializes the catalog):** With a Backend configured, startup fetches `GET /catalog?full=true` with the AI identity token, validates the snapshot, and completes initialization from it before the app serves traffic.
- [x] **AC-3 (Fail-soft startup):** A pull that fails on transient errors after bounded retries, or fails fast on a non-transient `4xx` (`408`/`429` retry) or invalid snapshot, logs the failure, leaves the seed catalog in place, and does not block startup; shutdown closes the catalog client.
- [x] **AC-4 (Atomic, redacted rejection):** The adapter validates snapshot shape and the registry validates JSON Schema before swapping; any invalid snapshot is rejected whole (redacted `422` on push, fail-soft to seed on pull) with no payload echoed back, and the previously serving snapshot stays untouched.
- [x] **AC-5 (Auth and unconfigured registry):** `PUT /catalog` requires the Backend identity token (`401` on mismatch), and answers `503` with `tool_registry_not_configured` when no registry is configured, matching the existing `config:validate` behavior.
- [x] **AC-6 (Predefined coverage and warnings):** A test asserts every predefined tool id in `config/subagents/*.json` exists in the catalog, and startup sync logs predefined ids that are missing or deprecated without rejecting the catalog or the boot.
- [x] **AC-7 (Pinned snapshot reads):** Each registry read (`effective_for`, `recompute`, `validate_args`) works from one snapshot for its whole call, so a push landing mid-read cannot mix old and new tool entries within that read.
- [x] **AC-8 (Layer contracts and checks):** The pull sits behind a port with HTTP only in the adapter layer, and ruff, import-linter, the offline pytest suite, and `bash bin/check-agent-workflow.sh` pass.

## References

- [Execution Plan — Task 2.10](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [AI System Design & Architecture §4.1, §4.3 & §5](../../new_version/ai_system_design_and_architecture.md)
- [AI Service Integration Contract §7](../../new_version/ai-service-contract.md)
- [ADR-0001 Ports-and-adapters layering](../../adr/ADR-0001-ports-and-adapters-layering.md)
- [ADR-0005 Backend catalog & effective tools](../../adr/ADR-0005-backend-catalog-and-effective-tools.md)
- [Task 2.4 plan](../2.4-graph-v2/plan.md), which wired the seed catalog this task replaces at runtime

## Open decisions

None on the AI side. Backend `GET /internal/catalog` alignment is flagged in [plan.md](plan.md) Risks for the consolidated contract-sync PR.
