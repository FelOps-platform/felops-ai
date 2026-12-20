# Feature brief: Ingestion status machine, retry, delete, agent purge & dedupe (Task 3.11)

- **Status:** Done (offline, live Postgres/Qdrant/TEI/LLM, fresh-eye review, and Task 3.10 webhook sink receipt complete via #167/#168 and Phase 3 finalization)
- **Created:** 2026-12-16 · **Plan:** [plan.md](plan.md) · **Issue:** [#42](https://github.com/FelOps-platform/felops-ai/issues/42)

## Context & goal

Before Task 3.11, knowledge sources were tracked only in `InMemorySourceStore`. The Backend could submit a source and read its status, but the status disappeared on restart, failed sources could not be retried, sources and agents could not be purged, extracted images were not cleaned up through the lifecycle endpoints, and no `ingestion.status` webhook was emitted.

Task 3.11 makes source status durable in Postgres, adds retry/delete/agent-purge, records each ingestion attempt in the `jobs` table, makes repeated ingestion of the same source content idempotent, and emits `ingestion.status` through the Task 3.10 webhook-sender interface. This unlocks a reliable knowledge-base status/retry/delete experience and gives Task 5.8 durable `processing` rows to recover.

- **Product constraints:**
  - **Workspace isolation:** Every source read, write, retry, delete and purge is scoped by `workspace_id`; a source from another workspace is never read or mutated.
  - **`ref` is never stored:** A retry requires a fresh `ref` from the Backend. Contract §6.2 must change from `{ref?}` to a required `{ref}`; the Backend copy must change in the same coordinated contract update.
  - **Webhook delivery belongs to Task 3.10:** Task 3.11 emits `ingestion.status` through the webhook-sender interface and does not implement HTTP transport, retry or backoff. Tests use a recording fake; end-to-end sink receipt is verified when Task 3.10 is available.
  - **No conversation `seq` for ingestion:** `ingestion.status` is not conversation-scoped and has no meaningful monotonic sequence. It uses `seq: 0` for wire compatibility until Contract §9 makes `seq` optional or nullable for non-conversation events.
  - **Dedupe scope is one source:** The idempotency key is the same source and content: `(workspace_id, source_id, content_hash)`. Re-submitting an existing source for the same agent is idempotent; re-ingesting unchanged content must not re-embed or duplicate vectors. A different agent reusing the same `source_id` is rejected. Different sources with identical content are not deduped.
  - **Dual record for now:** `knowledge_sources` holds the user-facing status; `jobs` holds one `ingest` row per accepted attempt for operational history and future recovery.

## Non-goals

- **Startup recovery:** Re-running sources left in `processing` after a restart is Task 5.8.
- **Heading-aware chunking and Arabic normalization:** Owned by Tasks 3.12 and 4.9.
- **Production `ImageStore`:** Swapping `LocalFileImageStore` for S3/MinIO/Postgres is Task 7.11.
- **Cross-source content dedupe:** Identical content attached to different sources remains indexed independently.
- **Webhook HTTP transport, retry and backoff:** Owned by Task 3.10.
- **Backend projections and UI:** Source lists, review warnings and retry buttons are Backend/frontend work.
- **Persisting `ref`, S3 credentials or extracted raw content in Postgres.**

## User flows

1. **Add a source:** The Backend posts a source; the AI Service returns `202 {source_id, status: "processing"}`, stores a `knowledge_sources` row and an `ingest` job row, runs ingestion in the background, and reports `processing`, then `ready` or `failed` through `GET` and the `ingestion.status` interface.
2. **Retry a failed source:** The Backend calls `POST .../knowledge-sources/{id}/retry` with a fresh `ref`. The source returns to `processing`, prior vectors and extracted images are replaced, a new `ingest` job is recorded, and the terminal status is reported again.
3. **Delete a source:** The Backend calls `DELETE .../knowledge-sources/{id}`. The source's vectors, extracted images and record are removed; an in-flight ingestion is cancelled or fenced so it cannot recreate the source.
4. **Delete an agent's sources:** The Backend calls `DELETE .../agents/{agent_id}/knowledge-sources` when deleting an agent. Every source of that agent is purged the same way, and the call is idempotent.
5. **Re-ingest unchanged content:** If the same source is submitted again for the same agent with the same normalized content hash, the service keeps the existing vectors and chunk count instead of embedding and upserting duplicates. If the hash changed, the source's vectors are replaced. Re-submitting the same `source_id` under a different agent is rejected.

## Acceptance criteria

- [x] **AC-1 (Durable status machine):** `knowledge_sources` is persisted in Postgres with workspace-scoped keys, `processing | ready | failed` transitions, `chunks`, `error`, `content_hash` and a latest `job_id`; records survive a service restart; the in-memory adapter has the same behavior; `GET /workspaces/{workspace_id}/knowledge-sources/{source_id}` returns exactly `{status, chunks, error}` and cross-workspace or unknown IDs return `404 source_not_found`.
- [x] **AC-2 (Status webhooks through the Task 3.10 interface):** Each status transition emits `ingestion.status` through the webhook-sender interface with integer `source_id`, integer `agent_id`, `status`, `chunks` and `error`; a recording fake captures it in tests; the event carries no meaningful monotonic `seq` and no conversation identity; a sender failure is logged without rolling back the durable source status.
- [x] **AC-3 (Retry):** `POST /workspaces/{workspace_id}/knowledge-sources/{source_id}/retry` requires a non-blank `ref`, accepts only a `failed` source, returns `202`, resets the source to `processing`, purges prior extracted images, replaces prior vectors, records a new `ingest` job, and returns `404 source_not_found`, `409 source_not_failed` or `422` for invalid input.
- [x] **AC-4 (Delete source):** `DELETE /workspaces/{workspace_id}/knowledge-sources/{source_id}` returns `204` idempotently, removes the source's Qdrant vectors, extracted images and `knowledge_sources` row, and prevents an in-flight ingestion from recreating or re-indexing the deleted source.
- [x] **AC-5 (Agent purge):** `DELETE /workspaces/{workspace_id}/agents/{agent_id}/knowledge-sources` returns `204` idempotently and purges every source of that agent (vectors, images and rows) without touching another workspace or another agent.
- [x] **AC-6 (Same-source content-hash idempotency):** A successful ingestion stores its `content_hash`; re-submitting the same source for the same agent with the same hash and index fingerprint does not re-embed, upsert or duplicate vectors and reports the stored `chunks` count. The fingerprint includes the ingestion version, resolved chunker identity (including `chunk_size` and `chunk_overlap` when available), and embedding `model_id`; a changed hash or fingerprint replaces prior vectors. A failed source always re-runs even if its hash matches; the same `source_id` under a different agent returns `409 source_agent_mismatch`, and changed `type` or `name` returns `409 source_metadata_mismatch`; no cross-source dedupe or unique `content_hash` index is added.
- [x] **AC-7 (Dual-table ingest records):** Each accepted submit that starts an attempt and each retry creates one `jobs` row with `job_type = "ingest"` and maps `queued → running → done | failed` alongside `processing → ready | failed`; an idempotent submit of a source already `processing` creates no second job; the source stores the latest job ID; ingest jobs use a non-conversation identifier and never participate in conversation locks or `job.completed` webhooks.
- [x] **AC-8 (`ImageStore` lifecycle wiring):** `ImageStore.delete_source` is invoked on retry, single-source delete and agent purge, satisfying the ADR-0007 follow-up; cleanup is best-effort, workspace-scoped and safe when no images exist.
- [x] **AC-9 (Verification):** Offline unit/contract tests, Postgres integration tests, a fake webhook-sender test, `ruff`, `lint-imports` and the full offline suite pass; the shared-contract/design proposals and `docs/project-context.md` are recorded; live sink receipt is marked as Task 3.10 verification rather than claimed here.

## Verification status (17 December 2026)

- **Offline checks passed:** `uv run ruff check .`, `uv run lint-imports` (7 contracts kept across 181 files), the full offline suite (`uv run pytest -m "not live" -q`: `2556 passed, 34 skipped, 49 deselected`), `bash bin/check-agent-workflow.sh`, and the Compose config check.
- **Live Postgres, Qdrant, TEI & LLM verification passed:** `tests/integration/test_knowledge_sources_live.py` passed (`3 passed` in `4.03s`) against isolated live Postgres 16 (migration `0004_knowledge_sources.sql`), live Qdrant, live TEI BGE-M3, and real FastAPI lifespan shutdown/startup. Additional live E2E runs verified multi-format `fixtures/` ingestion + DeepSeek Flash RAG Q&A, upgrade from `origin/dev` (`0001..0003` -> `0004`), chunker-config dedupe invalidation, failure vector cleanup, `502` delete recovery, and sanitized `422`/`400` validation. Fresh-eye review (Codex) caught edge case B-01 (cleanup failure during ready->failed / partial upsert rollback), which was fixed with 4 regression tests, re-verified live (3 passed), and signed off PASS on delta re-check.
- **Contract proposals:** recorded in [plan.md](plan.md) §2; `docs/new_version/ai-service-contract.md` was not edited. The Backend copy must change in the same coordinated update for required retry `ref`, HTTP error codes, and non-conversation `seq` handling.

## References

- [Execution Plan — Task 3.11](../../new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [AI System Design & Architecture §2.2, §2.3 & §8.5](../../new_version/ai_system_design_and_architecture.md)
- [AI Service Integration Contract §6.1–6.3 & §9](../../new_version/ai-service-contract.md)
- [ADR-0002 Workspace isolation](../../adr/ADR-0002-workspace-isolation.md)
- [ADR-0007 Lightweight parsers and interim ImageStore](../../adr/ADR-0007-lightweight-pdf-vision-and-image-store.md)
- [ADR-0008 Shared Postgres pool and migrations](../../adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md)
- [Task 3.1 plan](../3.1-postgres-checkpointer/plan.md) and [Task 3.5 plan](../3.5-jobs-table-status-endpoint/plan.md)
- [Task 3.10 row](https://github.com/FelOps-platform/felops-ai/issues/41) and [Issue #42](https://github.com/FelOps-platform/felops-ai/issues/42)

## Open decisions

None blocking. Two shared-contract clarifications need Backend coordination and are recorded in [plan.md](plan.md) §2: retry `ref` becomes required, and `seq` becomes optional/nullable for non-conversation events such as `ingestion.status`.
