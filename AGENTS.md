# FelOps AI Service

Python service in `src/felops/` that runs FelOps agents: FastAPI API, LangGraph orchestration, retrieval, knowledge ingestion and model access. The Backend (`FelOps-platform/felops-backend`) owns auth, workspaces, agent configs, credentials, tool execution, approvals and conversations, and sends the agent config with every request. What exists today is in [`docs/project-context.md`](docs/project-context.md); the rest of `docs/new_version/` is planned. Treat unverified facts as Unknown.

Stack: Python 3.12, FastAPI, Pydantic 2, LangGraph, LiteLLM, Qdrant, BGE-M3 embeddings served by TEI, Postgres, Docker Compose; ruff, import-linter, pytest. Versions are pinned in `pyproject.toml` and `uv.lock`.

## Commands

Run from the repo root (`pyproject.toml`, `Makefile` and `.github/workflows/` are the source of truth):

| Task | Command |
| --- | --- |
| Install | `uv sync --frozen --extra dev` (or `pip install -e ".[dev]"` in a venv) |
| Lint | `uv run ruff check .` |
| Layer contracts | `uv run lint-imports` |
| Tests (offline) | `uv run pytest -m "not live"`; `live` tests call a real LLM and need `LLM__API_KEY` |
| Compose config | `docker compose -f docker/docker-compose.yml --env-file /dev/null config --quiet` |
| Local stack | `make up` · `make logs` · `make down`; `make reset` also deletes the volumes |
| Agent harness check | `bash bin/check-agent-workflow.sh` |
| Diff incl. untracked files | `bash bin/diff.sh` |

CI runs ruff, lint-imports, pytest, the Compose check and the agent-harness check on pushes and pull requests to `dev` and `main`. Shared defaults live in `config/default.yaml`; environment overrides use nested names such as `LLM__API_KEY` and `EMBEDDING__URL`. The optional root `.env` (from `.env.example`) holds app secrets and host URLs, and `docker/.env` (from `docker/.env.example`) only customizes Compose. Never print or commit either.

## Invariants

- **Service boundary** ([contract](docs/new_version/ai-service-contract.md) intro and §1): the AI Service owns orchestration, retrieval, ingestion and its own Postgres (checkpoints, jobs, events, idempotency ledger, catalog copy). It keeps no agent config of its own and never sees connector credentials. The Backend executes every tool call through `POST /internal/workspaces/{workspace_id}/tools/call` (§4.1); the AI Service never calls a tool provider or custom-action URL (§4.4) and adds no direct MCP tool path ([#148](https://github.com/FelOps-platform/felops-ai/issues/148)).
- **Layers** (design §5, enforced by `lint-imports`): `api` → `app` → `orchestrator | services | adapters` → `observability` → `ports` → `domain`. `orchestrator/` imports only `ports/` and `domain/`; `services/` never imports `adapters/` or `httpx`; `ports/` imports no vendor I/O, web or orchestration frameworks, and `domain/` no vendor I/O or web frameworks. Swappable parts sit behind a Protocol in `ports/` and are chosen by config. Never weaken a contract in `pyproject.toml` to get green.
- **Workspace isolation** (design §2.3): every request is under `/workspaces/{workspace_id}/` (the catalog push is global), and `workspace_id` scopes retrieval, checkpoints, caches and logs.
- **Shared contract:** `docs/new_version/ai-service-contract.md` is the boundary with the Backend, which keeps its own copy. Edit it only when asked, and flag that the Backend copy must change with it. `mocks/` follow the same contract (Execution Plan §1).
- **Explicit authorization required:** pushes, merges, `make reset` or any other volume deletion, deleting Qdrant or Postgres data, deployments, publishing, external messages.
- Do not regenerate `uv.lock` or reformat unrelated code unprompted. Never commit secrets or claim checks or reviews that did not run.

## Working agreement

- Clear requests authorize their stated scope; clarify only behavior, scope or risk ambiguity. Plan-only requests stop at the plan. Ask before expanding scope.
- Flow: clarify → explore → plan (substantial work) → implement → verify → fresh review → ship.
- Work is tracked by Execution Plan task ID (e.g. `3.11`) and its GitHub issue. Only substantial or risky tasks get a `docs/work/<task-id>-<slug>/` folder ([`docs/work/README.md`](docs/work/README.md)); durable decisions go in `docs/adr/`.
- Done means the task's "Done when" holds and the checks above pass. A fresh reviewer (never the implementer) reviews substantive changes.
- Small, reviewable PRs into `dev`, one task each where possible, with cohesive, checked commits (stage only your paths, check the diff for secrets, never amend published history, never commit failing or plan-only work).
- Start from an up-to-date `origin/dev`. Push, merge or deploy only when asked; never reset, force-push, auto-stash or discard others' edits.

## Routing (read on demand; read the section, not the whole file)

| Task | Read |
| --- | --- |
| What exists today, where code lives | `docs/project-context.md` |
| Architecture, modules, ports, graph, extension seams | `docs/new_version/ai_system_design_and_architecture.md` (§2, §4, §5, §6) |
| Task scope, owner, dependencies, "Done when" | `docs/new_version/Felops AI Repo — Execution Plan.md` (§3 phases, §6 work split) |
| Endpoints, payloads, events, auth with the Backend | `docs/new_version/ai-service-contract.md` (shared; edit only if asked) |
| Mocks and test data | `mocks/`, `fixtures/` |
| Prompts and runtime settings | `prompts/`, `config/`, `src/felops/app/settings.py` |
| Decisions, work records, templates | `docs/adr/`, `docs/work/README.md`, `docs/templates/` |

## Agent harness

- Skills and commands (`/onboard /design /plan /implement /ship /review-guide`): `.agents/skills/` (all hosts).
- Roles (`explorer`, `implementer`, `reviewer`): `.agents/roles/`; host adapters stay thin pointers.
- Layout, host notes, model tiers, hooks and checks: [`.agents/README.md`](.agents/README.md).
