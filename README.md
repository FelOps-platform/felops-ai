# FelOps AI Service

Runtime service for **FelOps** customer-support agents — built with Python 3.12, FastAPI, LangGraph, LiteLLM, Qdrant, and BGE-M3 embeddings (TEI).

The Backend owns authentication, workspaces, agent configs, credentials, and tool execution; this service handles **knowledge ingestion, bilingual retrieval, agent orchestration, policy enforcement, and real-time SSE streaming**.

---

## Features

- **Bilingual RAG (English & Arabic):** Dense semantic retrieval over **Qdrant** using **BAAI/bge-m3** embeddings via TEI, with citation metadata and strict workspace + agent namespace isolation.
- **Multi-Format Knowledge Ingestion:** Asynchronous ingestion pipeline supporting **plain text / `.txt`**, **PDF** (CPU layout + optional Vision OCR), **DOCX**, and **Web URLs** (`trafilatura`), with SSRF guards and duplicate-source protection.
- **Agent Orchestration & Guardrails:** LangGraph workflow (`guardrails_in → router → retriever / reasoner → tool_selector → policy_check → executor → responder`) supporting grounded Q&A, bounded multi-step tool loops, and human handoff triggers.
- **Backend-Proxied Tool Execution & Policy:** Computes effective tools per sub-agent (`E_s = P_s ∩ S`), validates arguments against JSON Schema, executes tools through the Backend (`POST /internal/workspaces/{workspace_id}/tools/call`) with idempotency keys and bounded `202` polling, and enforces `requires_approval` fail-closed.
- **Real-Time SSE Streaming:** Per-conversation event stream (`GET .../events`) with 10-field envelopes (`retrieval.completed`, `tool.started`, `tool.completed`, `message.delta`, `message.final`, `handoff.requested`, `job.completed`), `Last-Event-ID` replay, and `Idempotency-Key` deduplication.
- **Dynamic Config & Catalog Sync:** Accepts per-request `agent_config`, validates configurations (`config:validate`), pulls the tool catalog on startup, and applies live updates via `PUT /catalog`.
- **Retrieval Evaluation Harness:** Bilingual evaluation suite (`evals/retrieval`) measuring document and section `Recall@{1,3,5}` and `MRR` against committed baselines.
- **Local Mock Stack:** Built-in `mock-backend` serving sample KB files, catalog tools, and simulated tool execution for offline and live local testing.

---

## Quick Start

### Prerequisites
- Docker & Docker Compose
- Python 3.12 + [`uv`](https://docs.astral.sh/uv/) (for local tests and evals)
- An LLM API key (e.g. Groq, OpenAI, DeepSeek, Gemini via LiteLLM)

### 1. Configure environment

```bash
cp .env.example .env
# Edit .env and set at least:
#   LLM__PROVIDER=<provider>   (e.g. groq, deepseek, openai)
#   LLM__MODEL=<model>
#   LLM__API_KEY=<your-api-key>
```

> Optional: copy `docker/.env.example` to `docker/.env` if you need to change ports, tokens, or the `gpu` TEI profile.

### 2. Start the stack

```bash
make up        # builds and starts api, postgres, qdrant, mock-backend, and tei-cpu
# or: make up-gpu   (requires nvidia-container-toolkit)
```

Wait for healthy status (first run downloads `BAAI/bge-m3` into the `teidata` volume). Check health:

```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

Useful stack commands: `make logs` (tail logs), `make down` (stop containers), `make reset` (stop and **delete** volumes).

---

## How to Use

All workspace routes and `PUT /catalog` require `Authorization: Bearer <AUTH__BACKEND_IDENTITY_TOKEN>` (default in Compose: `dev_backend_token`).

### 1. Ingest a knowledge source

```bash
curl -X POST http://localhost:8000/workspaces/ws_demo/knowledge-sources \
  -H "Authorization: Bearer dev_backend_token" \
  -H "Content-Type: application/json" \
  -d '{
    "source_id": 1,
    "agent_id": "agent_1",
    "type": "txt",
    "ref": "http://mock-backend:8080/files/en/shipping-delivery.txt",
    "name": "shipping-delivery.txt"
  }'
```

Poll ingestion status until `status` is `"ready"`:

```bash
curl http://localhost:8000/workspaces/ws_demo/knowledge-sources/1 \
  -H "Authorization: Bearer dev_backend_token"
```

### 2. Stream events and send a customer message

In terminal 1, open the SSE stream:

```bash
curl -N http://localhost:8000/workspaces/ws_demo/conversations/conv_1/events \
  -H "Authorization: Bearer dev_backend_token"
```

In terminal 2, send a message with an `Idempotency-Key` and per-request `agent_config`:

```bash
curl -X POST http://localhost:8000/workspaces/ws_demo/conversations/conv_1/messages \
  -H "Authorization: Bearer dev_backend_token" \
  -H "Idempotency-Key: msg-001" \
  -H "Content-Type: application/json" \
  -d '{
    "agent_id": "agent_1",
    "channel": "widget",
    "sender": {"id": "user_1", "name": "Sara"},
    "content": "How much is shipping under AED 250, and where is my order #1042?",
    "locale": "en",
    "agent_config": {
      "name": "Support Agent",
      "description": "Customer support",
      "instructions": {
        "role": "Help customers with shipping and orders.",
        "language_constraints": "Reply in English or Arabic.",
        "response_format": "Concise and accurate."
      },
      "tools": [{"tool_id": "lookup_order", "requires_approval": false}],
      "sub_agents": ["customer_support"]
    }
  }'
```

### 3. Validate agent config & sync catalog

```bash
# Validate agent config and inspect derived effective_tools
curl -X POST http://localhost:8000/workspaces/ws_demo/agents/agent_1/config:validate \
  -H "Authorization: Bearer dev_backend_token" \
  -H "Content-Type: application/json" \
  -d '{
    "agent_config": {
      "name": "Support Agent",
      "instructions": {
        "role": "Help customers with shipping and orders.",
        "language_constraints": "Reply in English or Arabic.",
        "response_format": "Concise and accurate."
      },
      "tools": [{"tool_id": "lookup_order", "requires_approval": false}],
      "sub_agents": ["customer_support"]
    }
  }'

# Push a catalog snapshot
curl -X PUT http://localhost:8000/catalog \
  -H "Authorization: Bearer dev_backend_token" \
  -H "Content-Type: application/json" \
  -d @fixtures/catalog/catalog.json
```

---

## API Endpoints

| Method & Path | Purpose |
| --- | --- |
| `GET /health` | Liveness probe (public) |
| `POST /workspaces/{workspace_id}/knowledge-sources` | Queue async ingestion for `txt`, `text`, `pdf`, `docx`, or `url` (`202`) |
| `GET /workspaces/{workspace_id}/knowledge-sources/{source_id}` | Check ingestion `status`, `chunks`, and `error` |
| `POST /workspaces/{workspace_id}/agents/{agent_id}/config:validate` | Validate `agent_config` and return `effective_tools` per sub-agent |
| `POST /workspaces/{workspace_id}/conversations/{conversation_id}/messages` | Submit a message asynchronously (`202` + `job_id`, requires `Idempotency-Key`) |
| `GET /workspaces/{workspace_id}/conversations/{conversation_id}/events` | Stream per-conversation SSE events (supports `Last-Event-ID`) |
| `PUT /catalog` | Replace the active tool catalog snapshot |

---

## Local Development & Verification

```bash
# Install dependencies (Python 3.12)
uv sync --frozen --extra dev

# Static quality gates (style, layer boundaries, agent harness, compose)
uv run ruff check .
uv run lint-imports
bash bin/check-agent-workflow.sh
docker compose -f docker/docker-compose.yml --env-file /dev/null config --quiet

# Offline tests (no containers or LLM key required)
uv run pytest -m "not live"

# Live tests & retrieval evals (requires `make up` + LLM__API_KEY in .env)
EMBEDDING__URL=http://localhost:8081 VECTOR__URL=http://localhost:6333 \
  uv run pytest -m live

EMBEDDING__URL=http://localhost:8081 VECTOR__URL=http://localhost:6333 \
  uv run python -m evals.retrieval compare --baseline evals/baselines/retrieval_dense_v0.json
```

---

## Project Layout

```text
src/felops/
  domain/         Pure types and invariants (no I/O)
  ports/          Protocol interfaces for swappable adapters
  services/       Ingestion, retrieval, tool registry, executor, policy, events
  orchestrator/   LangGraph workflow, routing, and graph nodes
  adapters/       LiteLLM, TEI, Qdrant, file prompts, parsers, Backend connector
  app/            Settings and dependency container
  api/            FastAPI routes, auth dependencies, and schemas
config/           Default YAML settings and sub-agent manifests
prompts/          File-backed prompt templates
fixtures/         Bilingual EN/AR KB docs, Q&A seed, and sample catalog
mocks/            Local mock backend (catalog, files, tools/call, webhooks)
evals/            Bilingual retrieval evaluation harness and baselines
tests/            Unit, contract, and live integration suites
docs/             Architecture, API contract, ADRs, execution plan, and project context
```

---

## Documentation

- [Project Context & Verified State](docs/project-context.md)
- [Architecture & System Design](docs/new_version/ai_system_design_and_architecture.md)
- [AI Service ↔ Backend Contract](docs/new_version/ai-service-contract.md)
- [Execution Plan](docs/new_version/Felops%20AI%20Repo%20%E2%80%94%20Execution%20Plan.md)
- [Architecture Decision Records (ADRs)](docs/adr/README.md)
