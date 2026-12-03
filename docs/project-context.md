# Project context

What the AI Service is and what the code on `dev` does today. `docs/new_version/` describes the
target design; this page records only verified state. When a merged change alters it, update the
"Verified technical state" section and cite the files. Mark anything unchecked as Unknown.

## Product

FelOps lets a business create an agent that answers its customers on their channels, grounded in
the business's knowledge sources, and acts through connected tools with human approval (design §1,
§8). In V1 every agent has exactly one sub-agent, `customer_support`. Agent, sub-agent, system catalog
and tool (the UI's "action") are defined in the design doc's terminology table (§1).

## Verified technical state (`dev` at `e62dd9f`, 4 December 2026)

- **HTTP API** (`src/felops/api/`): `GET /health`;
  `POST /workspaces/{workspace_id}/conversations/{conversation_id}/messages` returns 202 with a
  `job_id`, and a repeated `Idempotency-Key` returns the same one (`api/routes/messages.py`);
  `POST /workspaces/{workspace_id}/knowledge-sources` (202) and `GET .../knowledge-sources/{source_id}`
  (`api/knowledge_sources.py`). No SSE, jobs, approvals or catalog endpoints yet.
- **Graph v1** (`orchestrator/graph.py`): `guardrails_in → router → retriever → reasoner → responder`.
  A blocked input goes straight to the responder. The router ends the run for `human_control` and
  sends `greeting` and `task` to the responder; the planner is not built.
- **Checkpoints:** `InMemorySaver` unless a checkpointer is injected; the Postgres checkpointer
  (task 3.1) is not built.
- **Wiring** (`app/container.py`): file-backed prompts, LiteLLM when an LLM is configured, TEI
  embeddings and Qdrant when their URLs are set, a dense retriever over them, and an ingestion
  pipeline (HTTP fetcher, fixed-size chunker). Knowledge-source records live in an in-memory store.
- **Ports** (`ports/`): connector, embedding, ingestion, llm, memory, prompts, retrieval, vector.
- **Local stack** (`docker-compose.yml`): `api`, `postgres`, `qdrant`, `mock-mcp`, `mock-backend`,
  and `tei-cpu` or `tei-gpu` by profile.
- **Checks** (`.github/workflows/ci.yml`): ruff, import-linter, pytest and the Compose config check.

## Unknown

- Which Execution Plan tasks are complete. GitHub issues and pull requests are the record; the
  README's status section covers Phase 0 only.
