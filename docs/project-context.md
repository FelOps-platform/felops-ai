# Project context

What the AI Service is and what the code on `dev` does today. `docs/new_version/` describes the
target design; this page records only verified state. When a merged change alters it, update the
"Verified technical state" section and cite the files. Mark anything unchecked as Unknown.

## Product

FelOps lets a business create an agent that answers its customers on their channels, grounded in
the business's knowledge sources, and acts through connected tools, with human approval where the user
requires it (design §1, §8). In V1 every agent has exactly one sub-agent, `customer_support`. Agent, sub-agent, system catalog
and tool (the UI's "action") are defined in the design doc's terminology table (§1).

## Verified technical state (updated for Phase 4 Task 4.6 — Guardrails v1, 23 December 2026)

- **HTTP API** ([`api/`](../src/felops/api/)): `GET /health` is open. Every workspace route and global
  `PUT /catalog` need `Authorization: Bearer` matching `AUTH__BACKEND_IDENTITY_TOKEN`: 401 on a
  mismatch, 500 when the token is unset ([`deps.py`](../src/felops/api/deps.py)).
- **Conversation mode** ([`routes/conversations.py`](../src/felops/api/routes/conversations.py), [`schemas/conversations.py`](../src/felops/api/schemas/conversations.py)):
  `POST /workspaces/{workspace_id}/conversations/{conversation_id}/mode` accepts `{mode: "active" | "human_control" | "closed", actor?}` (`extra="forbid"`, rejecting internal `assistance_requested` with `422`; optional `actor` coerces non-blank `str | int` up to 255 chars and rejects `bool`/blank/float/collections/control chars), validates auth (`401`/`500`) and path/workspace bounds (`400`), delegates atomically to `ConversationManagerPort.set_mode()`, returns `200` with `{conversation_id, mode, mode_updated_by, mode_updated_at}` (idempotent self-transitions and pre-emptive missing-thread creation supported), and maps `InvalidModeTransitionError` to `409` with `{"code": "invalid_mode_transition", "current_mode": ..., "requested_mode": ...}`. Logs only sanitized metadata (`workspace_id`, `conversation_id`, `mode`, `has_actor`) with zero Postgres vendor imports in `api/`.
- **Messages** ([`routes/messages.py`](../src/felops/api/routes/messages.py)):
  `POST /workspaces/{workspace_id}/conversations/{conversation_id}/messages` returns `202` with a
  `job_id`; `Idempotency-Key` is required (`400` without it, blank keys rejected); a repeated key
  returns the stored `job_id` from `JobRepository`; a second `queued`, `running`, or
  `waiting_approval` job on the same conversation returns `409` with `{"job_id": "<id>"}` (with a
  checkpoint fallback `409` if the thread is paused without a job row). Requests carry per-request
  `agent_config` (`StrictAgentConfig`), and `MessageService` stores an isolated `agent_config` copy
  on `Job` and `AgentState` while recomputing `effective_tools` via `ToolRegistryPort.recompute`.
  `MessageService` delegates persistence to `JobRepository` (`PostgresJobRepository` when Postgres
  is configured, `InMemoryJobRepository` otherwise) and executes turns via `run_graph_job()`. On
  LangGraph `__interrupt__`, `run_graph_job()` commits `WAITING_APPROVAL` + `approval_id` BEFORE
  flushing `approval.required` and the holding `message.final` to `EventBus`, suppresses
  `job.completed`, and preserves `WAITING_APPROVAL` jobs across `CancelledError` and `shutdown()`.
- **Approvals** ([`routes/approvals.py`](../src/felops/api/routes/approvals.py), [`schemas/approvals.py`](../src/felops/api/schemas/approvals.py), [`services/message_service.py`](../src/felops/services/message_service.py)):
  `POST /workspaces/{workspace_id}/approvals/{approval_id}/decision` requires the Backend bearer token and a body with `decision` (`approved` | `rejected`), non-blank `approver_id`, optional `note` (max 2000 chars), and required `agent_config` (`StrictAgentConfig`), returning `202 {"job_id": "<resume job>"}`. Unknown, cross-workspace, consumed-checkpoint, or completed approvals return `404 approval_not_found`; a paused job already terminal remains retryable while its checkpoint still holds the approval pending. A decision while the resume job is active returns `409 {"job_id": "<resume job>"}`. `MessageService.resume_approval()` verifies the checkpoint still has the approval pending, creates a `resume` job with a request snapshot (`approval_id`, `paused_job_id`, `decision`, `approver_id`, `note`, `agent_config`, `locale`, `sender`, `channel`, `sub_agent_id`), re-checks the checkpoint after insert, spawns `run_graph_job(Command(resume=...))`, and silently finalizes the paused job to `done` only after that succeeds so the conversation unlocks; a finalize failure aborts the unstarted resume job (`internal_error` on DB/runtime fault, `cancelled` on cancellation/stale checkpoint) and keeps the pause retryable, and `shutdown()` waits up to `resume_grace_seconds` for already-running resume jobs before cancelling; expiry, revocation, and tool-failure handoff remain owned by the approval gate and executor (`tool_failed` / `connector_not_connected`). In the resume window, a new message returns `409 {"job_id": "<resume job>"}` via the active-resume lookup.
- **Webhooks** ([`ports/events.py`](../src/felops/ports/events.py), [`connector/webhook.py`](../src/felops/adapters/connector/webhook.py), [`domain/events.py`](../src/felops/domain/events.py)): `BackendWebhookSender` implements `EventSender` and posts Contract §9 envelopes to `POST {BACKEND__URL}/webhooks/ai` with `Authorization: Bearer <AUTH__AI_IDENTITY_TOKEN>` (any `2xx` success), coercing canonical numeric wire IDs while keeping overlong numeric strings (>4,300 digits) as strings and mapping blank `conversation_id`/`job_id` to `null`; `BackendConnectorConfig` rejects URL query strings or fragments. It bounds `webhook_timeout` to `(0, 30.0]` (default `3.0s`), honors numeric `429` `Retry-After` headers capped at `5.0s` alongside exponential backoff for transient failures (`408`, `429`, `5xx`, transport, per-attempt timeout), logs only sanitized metadata (with `felops` `INFO` logging enabled in `lifespan`), and closes its lazily created HTTP client on shutdown. It is built when `BACKEND__URL` and `AUTH__AI_IDENTITY_TOKEN` are configured (or injected via `init_container(..., event_sender=...)`) and wired into both `MessageService` and `KnowledgeSourceService`. `MessageService` allocates monotonic envelope sequence numbers via `EventBus.next_seq()` (falling back to `seq=0` only when `EventBus` is unavailable), preserves pending approval and terminal envelopes across cancellation within `1.5s`, sends `approval.required` after `waiting_approval` + `approval_id` persist and SSE publish, and sends `job.completed` for terminal outcomes (`data={"status": "done"}` including silent runs, `data={"status": "failed", "error": "<code>"}` on `failed`/`cancelled`) while skipping duplicates on silently finalized paused jobs or unstarted pre-`202` resume aborts. `KnowledgeSourceService` emits `ingestion.status` (`processing` asynchronously from `_run()` so `POST /knowledge-sources` `202` never blocks on retries, plus terminal `ready`/`failed`) through `EventSender` with integer `source_id`/`agent_id`, empty `conversation_id` (`null` on wire), and the ingest `job_id`. `usage.recorded` is accepted by the allow-list and serializer for Task `5.4`.
- **Jobs** ([`routes/jobs.py`](../src/felops/api/routes/jobs.py), [`domain/job.py`](../src/felops/domain/job.py)):
  `GET /workspaces/{workspace_id}/jobs/{job_id}` returns exact Contract §8
  `{"status": "queued | running | waiting_approval | done | failed"}` (`404 job_not_found` for
  unknown, non-UUID, or cross-workspace IDs). [`domain/job.py`](../src/felops/domain/job.py)
  enforces `ALLOWED_FROM` transitions via `validate_transition()` (requiring non-blank `approval_id`
  exclusively for `waiting_approval`, allowing `error` exclusively for `failed`), hydrates
  `locale`/`sender`/`agent_config` from `request` JSONB (`hydrate_job_metadata`), and defines
  `ActiveJobExists` / `DuplicateApprovalId`. [`ports/jobs.py`](../src/felops/ports/jobs.py) defines
  workspace-scoped `JobRepository` (`create`, `get`, `find_by_approval_id`, `find_active_resume_by_approval_id`, `transition`).
  [`PostgresJobRepository`](../src/felops/adapters/postgres/jobs.py) (`0002_jobs.sql`) persists jobs
  with `finished_at` on terminal transitions and enforces workspace-scoped partial unique indexes
  (`jobs_idempotency_uq`, `jobs_approval_uq`, `jobs_one_active_per_conversation_uq`,
  `jobs_one_waiting_approval_per_conversation_uq`, `jobs_one_interactive_open_per_conversation_uq`);
  [`InMemoryJobRepository`](../src/felops/services/jobs.py) provides full fallback parity.
- **Config validation** ([`routes/agents.py`](../src/felops/api/routes/agents.py)):
  `POST /workspaces/{workspace_id}/agents/{agent_id}/config:validate` validates `StrictAgentConfig`
  and returns `{valid: true, errors: [], warnings: [], effective_tools}` (minimal task 2.5 stub;
  full diagnostics belong to task 4.10), returning 503 when `tool_registry` is unconfigured.
- **SSE events** ([`routes/events.py`](../src/felops/api/routes/events.py)):
  `GET /workspaces/{workspace_id}/conversations/{conversation_id}/events` streams per-conversation
  events via the in-process [`EventBus`](../src/felops/services/event_bus.py) with `Last-Event-ID`
  replay and periodic keepalives ([#144](https://github.com/FelOps-platform/felops-ai/pull/144)). `retrieval.completed` (via `execution_trace`) and live `tool.*` (via [`emit_to_stream`](../src/felops/orchestrator/stream_events.py) on LangGraph's `custom` stream) reach the bus with the full 10-field envelope (`event_id`, per-conversation `seq`, `ts`, `type`, `workspace_id`, `agent_id`, `sub_agent_id`, `conversation_id`, `job_id`, `data`) and the contract `data` keys across all channels including `whatsapp` (task 2.6).
- **Knowledge sources** ([`knowledge_sources.py`](../src/felops/api/knowledge_sources.py), [`services/knowledge_sources.py`](../src/felops/services/knowledge_sources.py), [`adapters/postgres/knowledge_sources.py`](../src/felops/adapters/postgres/knowledge_sources.py)):
  `POST /workspaces/{workspace_id}/knowledge-sources` requires a positive JSON integer
  `source_id` and a positive numeric `agent_id` (a positive integer or digit-only string; booleans,
  zero, negatives, and non-numeric values are rejected). `AddSourceRequest` forbids extra fields;
  add and retry validate non-blank `ref` values at the API boundary. Repeating a `source_id` in the
  same workspace while `processing` returns its current state; a `ready` or `failed` source starts
  a fresh attempt. Different agent, type, or name values return `409 source_agent_mismatch` or
  `source_metadata_mismatch`. `GET .../knowledge-sources/{source_id}` returns exactly
  `{status, chunks, error}` (`404 source_not_found` across workspaces/unknown IDs). Retry validates
  a positive numeric path ID before calling the service, requires a failed source, and cleans its
  prior vectors/images before returning `202`; `409 source_not_failed` covers other statuses.
  Per-source locks are reference-counted and evicted when no operation is waiting; service shutdown
  cancels tracked tasks and clears the task and lock registries.
  Source deletion and agent purge return `204` idempotently, cancel/fence in-flight work, require
  vector cleanup (`502 vector_store_unavailable` keeps the row), and remove images best-effort.
  When a delete of a `processing` source gets that vector-store failure, the row becomes
  `failed`, `chunks=0`, `error="vector_store_unavailable"` so it is not left in progress.
  The Postgres repository uses migration `0004_knowledge_sources.sql`, a workspace-scoped
  `(workspace_id, source_id)` key, and no unique `content_hash` index; an in-memory adapter has
  parity. Accepted attempts create `jobs` rows with `job_type="ingest"` and empty
  `conversation_id`, store source metadata only (never `ref`), and attach the latest `job_id` to the
  source row. Same-source dedupe checks content hash and an index fingerprint containing the
  ingestion version, resolved chunker identity (including `chunk_size` and `chunk_overlap` when
  available), and embedding `model_id`; on a match it preserves the stored chunk count and skips
  embedding, vector deletion, and upsert. Task 3.12 sets `INGESTION_INDEX_VERSION = "heading-v1"`
  and default chunker identity `heading-v1:size=1000:overlap=100:ctx=1`, so switching between
  `heading` and `fixed` or changing chunking settings changes the fingerprint and re-indexes. A bounded raw-bytes parsed cache also compares fetched
  binary bytes by SHA-256; a matching fingerprint and byte hash skips parser/Vision work and image
  rewrites. A failed re-submit removes old images best-effort and requires vector cleanup before
  starting; if a `ready` re-submit or `UPSERT_FAILED` attempt ends in failure, a 2-attempt vector
  cleanup retry plus best-effort image cleanup runs before writing `failed` (`chunks=0` when
  cleaned; non-zero `chunks` with `error="vector_store_unavailable"` if cleanup fails across
  retries). If a later batched upsert fails, the pipeline retries rollback deletion from earlier
  batches before returning `UPSERT_FAILED`. `ingestion.status` is emitted via the async `EventSender`
  seam with `seq: 0`, empty `conversation_id`, the ingest `job_id`, and integer IDs in `data`; sender
  errors do not roll back status. Retry `ref`,
  non-conversation event fields, and error details need coordinated contract updates in both
  repositories. The offline `uv run pytest -m "not live"` command deselects live tests; running
  `tests/integration/test_knowledge_sources_live.py` directly skips only if Postgres, Qdrant, or TEI
  is unreachable, and passed 3/3 against live Postgres 16 (migration `0004_knowledge_sources.sql`),
  live Qdrant (`QdrantVectorStore._ensure_collection` recovers idempotently from concurrent `409`
  collection-creation conflicts after confirming the collection exists), live TEI BGE-M3, and real
  FastAPI lifespan restart.
- **Graph v2** ([`graph.py`](../src/felops/orchestrator/graph.py), [`nodes/`](../src/felops/orchestrator/nodes/)):
  `guardrails_in → router → planner / retriever / reasoner → tool_selector → policy_check → (approval_request → approval_gate | executor | responder) → guardrails_out → END`.
  A blocked input goes straight to the responder; `human_control` ends silently; `question` goes
  `retriever → reasoner`; task requests route through `planner` (`make_planner_node`) when a
  `PlannerPort` is wired, falling back to legacy `reasoner` routing when `planner=None` (or to
  `responder` if tools are unavailable). The router recognizes "refund order" requests and customer-specific EN/AR live status lookups
  (e.g. `"Where is my order #1042?"`, `"أين طلبي رقم #1042؟"`, invoice/case/ticket status) as tasks
  so they reach `planner` and emit `plan.created` (Design §8.2), while policy/how-to questions
  remain `question`. Planner v0 emits `plan.created` once with at most two steps, keeps matched
  tools with missing required args as `"arguments": null` (so `reasoner` asks a clarifying question
  instead of returning an empty plan), and retries once on a transient `retryable=True` `LLMError`
  inside `plan_timeout_seconds`. Dispatch uses `tool_selector` for independent steps with valid
  arguments, `reasoner` locked to the active step for dependent or incomplete arguments, and
  `retriever` for knowledge steps. The `max_plan_duration_seconds` budget excludes approval pauses
  (`45s` default); failures hand off as `tool_failed` without replanning
  ([`domain/plan.py`](../src/felops/domain/plan.py),
  [`nodes/planner.py`](../src/felops/orchestrator/nodes/planner.py),
  [`nodes/_plan_utils.py`](../src/felops/orchestrator/nodes/_plan_utils.py)).
  `reasoner` proposes at most `tools.max_steps` calls per turn over `ToolRegistryPort.effective_for`
  (with a transient post-approval continuation user message when resuming after a holding reply),
  `tool_selector` validates JSON Schema arguments and assigns `params_hash` + per-attempt `idem_key`,
  `policy_check` evaluates `PolicyEvaluator` (`ALLOW` → `executor`; `DENY` → `responder`;
  `REQUIRE_APPROVAL` → `approval_request → approval_gate` per [ADR-0009](adr/ADR-0009-two-node-approval-gate-interrupt.md)).
  `approval_request` freezes `Approval.params`, renders deterministic `effect_summary`
  (`render_effect_summary`), sets `expires_at` (`tools.approval_ttl_seconds`, default 86400s), emits
  `approval.required` and a localized EN/AR holding reply before `approval_gate` suspends via
  `interrupt()` and enforces fail-closed resume checks (`approver_id`, TTL, `params_hash`,
  resume-time `agent_config` + `E_s` + catalog + schema) emitting `approval.resolved`.
  `executor` passes `initiated_by = approved_by or "auto"`, clears `approved_by` on exit, streams
  `tool.*` live via [`emit_to_stream`](../src/felops/orchestrator/stream_events.py), and loops
  successful calls back to `reasoner` or hands off on `TOOL_FAILED` / `CONNECTOR_NOT_CONNECTED`.
- **Guardrails v1 (Task 4.6)** ([`domain/guardrails.py`](../src/felops/domain/guardrails.py), [`ports/guardrails.py`](../src/felops/ports/guardrails.py), [`services/guardrails/`](../src/felops/services/guardrails/), [`nodes/guardrails.py`](../src/felops/orchestrator/nodes/guardrails.py), [ADR-0012](adr/ADR-0012-guardrails-v1-and-buffered-output-screening.md)):
  Deterministic EN/AR `GuardrailsPort` + Chain-of-Responsibility `GuardrailsEngine` wired by default (`Container.guardrails`, `config/default.yaml` `guardrails:`, `GUARDRAILS__*` env overrides, `max_input_chars=32000`, `max_output_chars=65536` with overlapping-window scanning and `262144` fail-closed ceilings — zero midpoint smuggling). `guardrails_in` blocks EN/AR/obfuscated prompt-injection, delimiter-spoof (`<agent_config_data>`, `[[...]]`, Llama-3/ChatML/XML tags), and policy-bypass attacks with localized refusals (no `handoff.requested`), strips all Unicode `Cf`/format chars plus Arabic diacritics/tatweel and Persian/Urdu `ک`/`ی`/`ہ`, and skips silent modes (`human_control`, `closed`). `responder` defers final `AIMessage`/`message.final` emission to `guardrails_out`, and `reasoner` buffers mid-stream `writer()` deltas when `output_enabled=True` (`buffer_output_deltas`) so violating drafts never leak over SSE `message.delta` or `message.final`; on violation, `guardrails_out` emits a localized fallback, clears citations and checkpointed `draft_answer`, and logs only sanitized metadata (`workspace_id`, `conversation_id`, `rule_ids`, `categories` with ASCII/C1/`\u2028`/`\u2029` control-char escaping). Shared `is_arabic_locale` and `resolve_expected_language` live in `domain/guardrails.py` and drive `responder`, `approval_request`, and `guardrails_out`. `OutputLanguageCheck` skips tatweel/`Lm`, catches short unsupported scripts, and honors `unsupported_script_max_ratio`; `ForbiddenContentCheck` blocks internal markers, actual nested FelOps env-var names, credentials/tokens (`Bearer`, `sk-`, `sk_live_`/`sk_test_`, `gsk_`, `AIza`, `xox[baprs]-`, `gh[pousr]_`/`github_pat_`, `AKIA`/`ASIA`, JWT, PEM, Postgres URIs), word-boundary EN/AR profanity, configured terms/patterns, and conservatively parsed mention prohibitions while preserving `is_platform_template=True` handoff/approval templates. Live-verified against Postgres 16, Qdrant, existing TEI BGE-M3 (`felops_teidata`), Mock Backend, and DeepSeek (`tests/integration/test_guardrails_v1_live.py` 3/3 passed in 25.85s incl. live `forbidden.configured_term` and `lang.mismatch` SSE interceptions; TCP `uvicorn` walkthrough 9/9 passed in 12s; offline suite `3159 passed, 34 skipped, 59 deselected`; `lint-imports` 7/7 kept).
- **Checkpoints** ([`adapters/postgres/`](../src/felops/adapters/postgres/), [`migrate.py`](../src/felops/app/migrate.py)):
  `DatabaseSettings.checkpointer_backend` supports `auto`, `postgres`, and `memory`. `auto`
  wires LangGraph's `AsyncPostgresSaver` (with `JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)`)
  over the shared `PostgresPool` (`psycopg_pool.AsyncConnectionPool`, preserving existing DSN `options=`
  and serializing concurrent `open()`/`close()` calls, with `prepare_threshold=None` disabling
  automatic prepared statements for PgBouncer compatibility) when `DATABASE__URL` is
  configured, and falls back to `InMemorySaver` otherwise; `memory` skips `PostgresPool` creation
  unless a pool is explicitly injected. Forward-only SQL migrations (`felops_schema_migrations`,
  autocommit guard, session advisory lock with leak-proof close on unlock failure, `SET LOCAL
  statement_timeout = 0`, SHA-256 checksum checks, and `prepare=False` in [`migrations.py`](../src/felops/adapters/postgres/migrations.py)
  so multi-statement SQL files execute cleanly on real Postgres) run via `uv run python -m felops.app.migrate`
  and on startup when enabled; the numbered migrations now include
  [`0001_baseline.sql`](../src/felops/adapters/postgres/sql/0001_baseline.sql),
  [`0002_jobs.sql`](../src/felops/adapters/postgres/sql/0002_jobs.sql) (`jobs` table plus
  workspace-scoped partial unique indexes),
  [`0003_idempotency_ledger.sql`](../src/felops/adapters/postgres/sql/0003_idempotency_ledger.sql)
  (`idempotency_ledger` table with `PRIMARY KEY (workspace_id, idem_key)` and a `created_at` index),
  [`0004_knowledge_sources.sql`](../src/felops/adapters/postgres/sql/0004_knowledge_sources.sql)
  (durable `knowledge_sources` table with status invariants and an agent-purge index), and
  [`0005_conversations.sql`](../src/felops/adapters/postgres/sql/0005_conversations.sql)
  (`conversations` without `message_count`, plus `conversation_jobs` with `conversation_jobs_thread_idx`
  for Task `4.2`; `conversation_messages` is intentionally omitted because `felops-backend` owns the
  user-facing `messages` transcript and LangGraph `checkpoints` is the sole AI-side cognitive message
  store). Postgres
  vendors (`psycopg`, `psycopg_pool`,
  `langgraph_checkpoint_postgres`) are forbidden across `services`, `orchestrator`, `domain`,
  `ports`, and `api` via `import-linter` (`7` contracts) and deferred off import paths.
- **Conversation Manager (Task 4.2)** ([`domain/conversation.py`](../src/felops/domain/conversation.py), [`ports/conversations.py`](../src/felops/ports/conversations.py), [`services/conversation_manager.py`](../src/felops/services/conversation_manager.py), [`adapters/postgres/conversations.py`](../src/felops/adapters/postgres/conversations.py)):
  Durable workspace-scoped thread metadata (`mode`: `active | assistance_requested | human_control | closed`,
  V1 pinned `active_sub_agent_id="customer_support"`, `audience="external"`) and job-to-thread bindings.
  `conversation_messages` is intentionally omitted: `felops-backend` owns the user-facing `messages`
  transcript and LangGraph `checkpoints` is the sole AI-side cognitive message store.
  `ALLOWED_MODE_TRANSITIONS` aligns with Backend contract §8 for MVP: `human_control` may only stay
  `human_control` or close (`→ closed`), `closed` is terminal (`→ closed`), neither may regress to
  `assistance_requested`, and `set_mode(..., actor=None)` accepts `{mode}`-only Backend calls.
  `request_assistance()` uses conditional `expected_modes={ACTIVE}` under
  a distinct `conv:`-prefixed (seed `42`) Postgres transaction advisory lock
  (`InMemoryConversationRepository` has contract parity with upfront validation and ref-counted
  locks). `guardrails_in` skips `block_predicate` for silent modes (`human_control`, `closed`),
  `make_router_node` refreshes live mode and routes silent turns straight to `END` with zero
  LLM/retrieval/tool/SSE reply activity and `job.completed` (`status="done"`) still delivered, and
  `make_responder_node` + `run_graph_job` enforce live silence for mid-flight takeovers and
  `resume_approval` runs while settling `approval.resolved` and `job.completed`. `responder` sets
  `assistance_requested` from `active` on handoff; `MessageService.submit_message()` binds the job and
  resolves thread mode / `active_sub_agent_id` in one atomic `conversation_manager.bind_job(...)`
  call only after `jobs.create()` returns `created=True` with `BaseException`/shielded cancellation
  cleanup (no duplicate, orphan, or wedged `queued` jobs), `run_graph_job` checks live silent mode on
  `MESSAGE_FINAL` without writing to a duplicate messages table, `MessageService` binds
  `resume_approval` jobs only after `paused_job` finalizes, drains `_flush_buffered`
  incrementally without duplicating `approval.required` or retrying timed-out approval webhooks on
  cancellation, and persists `handoff.requested` before SSE publish. `get_conversation_manager`
  ([`deps.py`](../src/felops/api/deps.py)) exposes the port without importing Postgres vendors
  (wired into `POST .../mode` in Task `4.3`). Live-verified against Postgres 16 (`felops_task42_v2`),
  Qdrant, TEI BGE-M3, Mock Backend webhooks, and DeepSeek (`tests/integration/test_conversations_live.py`
  3/3 passed in 9.52s; live HTTP §8 MVP smoke check passed 100%; `lint-imports` 7/7 kept across 187
  files and 976 dependencies; offline CI suite `2944 passed, 34 skipped, 53 deselected`).
- **Wiring** ([`container.py`](../src/felops/app/container.py), [`main.py`](../src/felops/api/main.py)):
  the file prompt store when the prompts root exists, LiteLLM when a real key and provider are set,
  TEI embeddings and Qdrant when their URLs are set, `PostgresPool` (`Container.postgres`) and
  `AsyncPostgresSaver` when Postgres checkpointing is active (opened lazily and initialized via
  `startup_container()`, with `postgres.close` pushed first onto `AsyncExitStack` so LIFO teardown
  runs `message_service.shutdown()` before closing the pool), `Container.jobs` wiring
  `PostgresJobRepository(PostgresPool)` when Postgres is active (falling back to
  `InMemoryJobRepository` otherwise) into both `MessageService` and `get_jobs`
  ([`deps.py`](../src/felops/api/deps.py)), `Container.conversation_repository` /
  `Container.conversation_manager` wiring `PostgresConversationRepository(PostgresPool)` when Postgres
  is active (falling back to `InMemoryConversationRepository` otherwise) into `build_graph()`,
  `MessageService`, and `get_conversation_manager` ([`deps.py`](../src/felops/api/deps.py)), `BackendConnector` when
  `BACKEND__URL` and `AUTH__AI_IDENTITY_TOKEN` are set, a dense retriever over embeddings/vector
  store, an ingestion pipeline (`HttpSourceFetcher`, `LightweightPdfParser` over `pdfplumber` +
  `pypdfium2` and `LightweightDocxParser` over `python-docx` + `lxml`, with `LocalFileImageStore`
  and optional `LiteLLMVisionClient`, `TrafilaturaUrlParser` over `trafilatura`, plus
  `_resolve_chunker` selecting `HeadingAwareChunker` (`heading`) or `FixedSizeChunker` (`fixed`)
  from `Settings.ingestion.chunking`), `ToolRegistry` into `MessageService` and `config:validate` when `tools.catalog_path`
  and `tools.subagents_dir` exist, and `ToolRegistry` + `PolicyEngine` + `Executor` into
  `build_graph()` when `BACKEND__URL` (which requires a valid `AUTH__AI_IDENTITY_TOKEN` at startup)
  and the seed catalog (`tools.catalog_path` copied in [`Dockerfile`](../docker/Dockerfile)) are
  present. `Container.planner` auto-wires `Planner(llm, tool_registry, prompt_store)` when LLM and
  tools are configured, passing `planner`, `max_plan_steps`, and `max_plan_duration_seconds` to
  `build_graph()`. `Container.ledger` wires `PostgresLedger(PostgresPool)` when Postgres is active and
  falls back to `InMemoryLedger` otherwise, injecting the resolved ledger into `Executor` via
  `ExecutorOptions(ledger=...)`. `KnowledgeSourceService` receives the resolved `JobRepository`,
  vector store, hoisted `ImageStore`, and `Container.event_sender` (`BackendWebhookSender` when
  `BACKEND__URL` and `AUTH__AI_IDENTITY_TOKEN` are configured, or injected via
  `init_container(..., event_sender=...)`), with `PostgresKnowledgeSourceRepository` when Postgres
  is active and `InMemoryKnowledgeSourceRepository` otherwise. `Container.catalog_source` and
  `Container.event_sender` are built late from the validated connector config, `lifespan` runs the
  startup sync before serving, and both clients are closed on shutdown (`event_sender` after
  `catalog_source` and before Postgres, which closes last). When `BACKEND__URL` is omitted, the
  graph runs RAG-only without proposing unexecutable tools.
- **Settings** ([`settings.py`](../src/felops/app/settings.py)): priority is constructor arguments,
  environment (nested with `__`), root `.env`, [`config/default.yaml`](../config/default.yaml),
  then file secrets ([#145](https://github.com/FelOps-platform/felops-ai/pull/145)). Groups:
  `embedding`, `vector`, `ingestion` (`chunking` with `strategy: heading|fixed`, `chunk_size`,
  `chunk_overlap`, `include_heading_context`; `fetch`, `pdf`, `docx`, `url`, `vision`,
  `image_store`),
  `llm`, `prompts`, `planner` (`max_steps` capped at `2`, `plan_timeout_seconds`,
  `max_duration_seconds`), `tools` (`max_steps` default `2`), `auth`, `backend`
  (`timeout`, `max_running_polls`, `running_poll_interval`, `webhook_timeout`,
  `webhook_max_attempts`, `webhook_retry_interval`), `database`.
  `docker/.env` is read only by Compose and the [`Makefile`](../Makefile), never by the app.
- **Prompts** ([`file_store.py`](../src/felops/adapters/prompts/file_store.py)): files under
  [`prompts/`](../prompts/) keyed by `sub_agent_id`, falling back to `prompts/platform/`; the version
  is a content hash, and files are reread on every call
  ([#147](https://github.com/FelOps-platform/felops-ai/pull/147)). Task 4.1 adds
  [`tool_block.md`](../prompts/platform/tool_block.md) (`[[tool_ids]]`) and
  [`planner_tool_block.md`](../prompts/platform/planner_tool_block.md) (`[[tools_list]]`),
  generalizes single-pass `render_slots` in [`domain/prompts.py`](../src/felops/domain/prompts.py),
  and wires `prompt_store` across `router`, `planner`, `reasoner`, and `responder` via
  [`graph.py`](../src/felops/orchestrator/graph.py). Every template actually applied on a turn
  records its `sha256:<16 hex>` hash in `AgentState.prompt_versions` (reset to `{}` in
  `guardrails_in` each turn) and `PlanResult.prompt_versions`; `responder` appends a per-turn
  snapshot to `AgentState.prompt_version_history` (and `message_service.py` logs the latest map
  at `INFO` on job completion) so prior-turn hashes survive resets without altering `execution_trace`
  or Contract §9 `message.final` payloads. `router` skips resolution in `human_control`,
  `wizard_block` is recorded only when rendered non-empty, and `reasoner` gates `tool_block` on
  the winning attempt actually appending it.
- **Tool domain** ([`domain/tools.py`](../src/felops/domain/tools.py), [`ports/tools.py`](../src/felops/ports/tools.py)):
  `SideEffectClass`, `ToolSpec`, `ToolOutcome` (including `deduplicated`), `ExecutionScope`, `ToolCallRequest`,
  `ProposedToolCall`, `ToolResult`, `ToolError`, `mock_preview_write`, pure `effective_tools(P, S)`
  (task 1.11), the `CatalogSnapshot` loader schema (task 1.12), plus `ToolRegistryPort`,
  `CatalogSource` with `CatalogFetchError`, and `ToolExecutor` protocols.
- **Tool registry & catalog sync** ([`tool_registry.py`](../src/felops/services/tool_registry.py), [`catalog_sync.py`](../src/felops/services/catalog_sync.py), [`catalog.py`](../src/felops/api/routes/catalog.py), [`customer_support.json`](../config/subagents/customer_support.json)):
  `ToolRegistry` (task 2.1) loads the sub-agent manifests (`SubAgentSpec`) and the seed catalog, derives
  `E_s = P_s ∩ S` for usable tools, and validates call arguments against each tool's JSON Schema, with
  every read pinned to one snapshot. Task 2.10 `#158` adds the sync paths: global `PUT /catalog`
  (Backend-identity auth checked before JSON decoding, `200 {applied: true}`, `503` when
  unconfigured, redacted `422` leaving the prior copy intact) and a startup pull of
  `GET /catalog?full=true` via `BackendCatalogClient` that fails soft to the seed and logs
  missing/deprecated predefined ids without rejecting the snapshot.
- **Executor** ([`executor.py`](../src/felops/services/executor.py)):
  `Executor` v0 (task 2.2) validates arguments against the catalog, requires an explicit
  `ExecutionScope` (no fake default ids), builds catalog-verified `ToolCallRequest` payloads
  through `Connector.call`, and mocks side-effecting preview writes. Task 3.6 uses
  `IdempotencyLedger` for all non-preview calls, both reads and side-effecting calls; each new
  invocation receives a fresh `idem_key` in `tool_selector`. It replays stored terminal outcomes
  with `attempts=0` and `deduplicated=True`, emitting `tool.started` and `tool.completed`. Live calls
  retry only non-terminal Backend failures (`backend_timeout`, `backend_unavailable`,
  `execution_in_progress`) with the same `idem_key`; terminal provider errors remain the Backend's
  retry responsibility. The ledger skips retryable, transport, auth, and malformed failures, and
  fails open while logging only safe `type(exc).__name__` values or the `corrupt_ledger_entry` marker.
  Best-effort `tool.*` events are also wired per call via
  [`emit_to_stream`](../src/felops/orchestrator/stream_events.py) in
  [`nodes/executor.py`](../src/felops/orchestrator/nodes/executor.py), so `MessageService` publishes
  live SSE envelopes without duplicating them in `execution_trace`.
- **Idempotency ledger** ([`ports/ledger.py`](../src/felops/ports/ledger.py), [`adapters/postgres/ledger.py`](../src/felops/adapters/postgres/ledger.py), [`services/ledger.py`](../src/felops/services/ledger.py)):
  `IdempotencyLedger` is workspace-scoped and first-writer-wins. A cold-miss race is reconciled
  when `put()` returns `False`: the executor re-reads and uses the winning stored result. The
  Postgres adapter uses the shared pool and `0003_idempotency_ledger.sql`; `InMemoryLedger` provides
  the fallback. Only terminal outcomes are cached, excluding retryable, transport, auth, and
  malformed failures; lookup and store errors fail open with safe exception-type or
  `corrupt_ledger_entry` logging.
- **Backend connector** ([`connector/backend.py`](../src/felops/adapters/connector/backend.py)):
  `BackendConnector` implements the `Connector` port over `POST /internal/workspaces/{workspace_id}/tools/call`
  with `AUTH__AI_IDENTITY_TOKEN`, omits `conversationId` for preview reads, and polls bounded `202 running`
  responses with the same `idempotencyKey` ([#148](https://github.com/FelOps-platform/felops-ai/issues/148)).
  The direct `McpConnector` and `MOCK_MCP_URL` path have been removed.
- **Policy engine** ([`policy.py`](../src/felops/services/policy.py), [`domain/policy.py`](../src/felops/domain/policy.py), [`ports/policy.py`](../src/felops/ports/policy.py)):
  `PolicyEngine` v1 (tasks 2.3 and 3.3) implements `PolicyEvaluator`, evaluates proposed calls
  against `ToolRegistry.effective_for` (`DENY` outside `E_s` or on missing `agent_config`) and
  `requires_approval` (`REQUIRE_APPROVAL` / `ALLOW`), and is wired into `policy_check` in
  [`graph.py`](../src/felops/orchestrator/graph.py).
- **Ports** ([`ports/`](../src/felops/ports/)): connector, conversations (`ConversationRepository`,
  `ConversationManagerPort`), embedding, events, ingestion, jobs,
  knowledge_sources, ledger (`IdempotencyLedger`, `CorruptLedgerEntryError`), llm, memory,
  planner (`PlannerPort`), policy, prompts, retrieval, tools, vector. No memory adapter exists.
- **Mocks** ([`mocks/`](../mocks/)): the mock backend serves `/catalog`, `/catalog/push`, config
  fixtures, `/files` (text, binary `.pdf`/`.docx`, and `.html` KB documents), `/webhooks/ai`, and
  `POST /internal/workspaces/{workspace_id}/tools/call` ([`app.py`](../mocks/mock_backend/app.py)).
- **Fixtures** ([`fixtures/`](../fixtures/)): five EN and five AR text KB documents, sample EN/AR
  PDF, DOCX, and HTML fixtures, 20 bilingual Q&A items, and six catalog tools in [`catalog.json`](../fixtures/catalog/catalog.json).
- **Evaluation harness** ([`evals/`](../evals/)): `evals/retrieval/` loads the five EN + five AR
  manifest docs and the 20-row Q&A seed into isolated English-only and Arabic-only Qdrant namespaces,
  runs the production `IngestionPipeline` → `HeadingAwareChunker(1000, 100)` (`heading-v1`,
  `--chunker fixed` for `FixedSizeChunker`) → `DenseRetriever` path, and scores document- and
  section-level `Recall@{1,3,5}` and `MRR` across six atomic slices plus six roll-ups through
  `run_suite`, while `compare` diffs a candidate against a saved report. The CLI and
  `run_live_eval` resolve the chunker from `Settings.ingestion.chunking` (`--chunker` overrides only
  the strategy), and `EvalProvenance` records `include_heading_context` and `chunker_identity`
  alongside `chunk_size` and `chunk_overlap`. The committed live
  `BAAI/bge-m3` + Qdrant P2 `fixed-v0` baseline
  ([`retrieval_dense_v0.json`](../evals/baselines/retrieval_dense_v0.json)) shows doc
  `Recall@1`/`MRR` of `0.938`/`0.969` overall, `0.925`/`0.963` same-language, `0.950`/`0.975`
  cross-lingual and `0.917`/`0.948` on noisy Arabic variants (section `Recall@1` `0.812`, `0.800`,
  `0.825`, `0.708` respectively), with `Recall@5` at `1.000` in every slice. The Task 3.12
  live `BAAI/bge-m3` + Qdrant `heading-v1` baseline
  ([`retrieval_heading_v1.json`](../evals/baselines/retrieval_heading_v1.json), 27 EN + 27 AR
  heading chunks with `heading`/`heading_path` metadata) reaches doc `Recall@1`/`MRR` of
  `0.988`/`0.994` overall, `0.975`/`0.988` same-language, `1.000`/`1.000` cross-lingual, and
  `0.917`/`0.951` on `ar_variants` (section `Recall@1`/`MRR` `0.887`/`0.936`, `0.900`/`0.944`,
  `0.875`/`0.929`, `0.750`/`0.838`; `Recall@5` `1.000` across all 12 slices), and live
  integration suites (`test_retrieval_eval_live.py`, `test_ingestion_qdrant.py`,
  `test_knowledge_sources_live.py`) passed 10/10 against live TEI, Qdrant, and Postgres 16.
- **Local stack** ([`docker/docker-compose.yml`](../docker/docker-compose.yml)): `api`, `postgres`,
  `qdrant`, `mock-backend`, and `tei-cpu` or `tei-gpu` by profile; `make up` defaults to `cpu`.
  Named volume `ingested_assets` mounts at `/data/ingested_images` on `api` for interim V1 image storage.
- **Checks** ([`ci.yml`](../.github/workflows/ci.yml)): ruff, import-linter, pytest and the Compose
  config check on pushes and pull requests to `dev` and `main`. CI sets no `LLM__API_KEY`, so the
  `live` tests skip ([`test_litellm_live.py`](../tests/unit/adapters/test_litellm_live.py)).

## Execution Plan progress (local git and GitHub, 21 December 2026)

Task names follow the Execution Plan at `ffa6fa3`. States come from GitHub issues and pull requests:
Done is a closed issue with a merged PR; In review is an open PR; Not started is an open issue with
no PR. Open PRs are matched to tasks by the ID in their title. Tasks 2.9 and 2.10 are confirmed from
merge commits `4be37b4` (#160) and `ba5cf45` (#158) in local `dev` history; their GitHub issue state
was not read.

**P0, Foundations:** all ten done.

| ID | Task | State | Issue | PR |
| --- | --- | --- | --- | --- |
| 0.1 | Repo skeleton, import-linter, CI | Done | [#2](https://github.com/FelOps-platform/felops-ai/issues/2) | [#115](https://github.com/FelOps-platform/felops-ai/pull/115) |
| 0.2 | Docker Compose stack | Done | [#3](https://github.com/FelOps-platform/felops-ai/issues/3) | [#115](https://github.com/FelOps-platform/felops-ai/pull/115) |
| 0.3 | Domain types | Done | [#4](https://github.com/FelOps-platform/felops-ai/issues/4) | [#116](https://github.com/FelOps-platform/felops-ai/pull/116) |
| 0.4 | LLMProvider, PromptStore protocols | Done | [#5](https://github.com/FelOps-platform/felops-ai/issues/5) | [#118](https://github.com/FelOps-platform/felops-ai/pull/118) |
| 0.5 | VectorStore, EmbeddingModel protocols | Done | [#1](https://github.com/FelOps-platform/felops-ai/issues/1) | [#117](https://github.com/FelOps-platform/felops-ai/pull/117) |
| 0.6 | Connector, MemoryStore protocols | Done | [#6](https://github.com/FelOps-platform/felops-ai/issues/6) | [#119](https://github.com/FelOps-platform/felops-ai/pull/119) |
| 0.7 | LiteLLM adapter, file PromptStore | Done | [#7](https://github.com/FelOps-platform/felops-ai/issues/7) | [#123](https://github.com/FelOps-platform/felops-ai/pull/123) |
| 0.8 | Mock backend | Done | [#8](https://github.com/FelOps-platform/felops-ai/issues/8) | [#120](https://github.com/FelOps-platform/felops-ai/pull/120) |
| 0.9 | Walking skeleton graph | Done | [#9](https://github.com/FelOps-platform/felops-ai/issues/9) | [#122](https://github.com/FelOps-platform/felops-ai/pull/122) |
| 0.10 | Fixtures | Done | [#10](https://github.com/FelOps-platform/felops-ai/issues/10) | [#121](https://github.com/FelOps-platform/felops-ai/pull/121) |

[#129](https://github.com/FelOps-platform/felops-ai/pull/129) later fixed gaps across 0.1–0.10.

**P1, RAG slice:** all twelve done.

| ID | Task | State | Issue | PR |
| --- | --- | --- | --- | --- |
| 1.1 | Qdrant VectorStore adapter | Done | [#11](https://github.com/FelOps-platform/felops-ai/issues/11) | [#124](https://github.com/FelOps-platform/felops-ai/pull/124) |
| 1.2 | BGE-M3 embeddings via TEI | Done | [#12](https://github.com/FelOps-platform/felops-ai/issues/12) | [#137](https://github.com/FelOps-platform/felops-ai/pull/137) |
| 1.3 | Ingestion v0 | Done | [#13](https://github.com/FelOps-platform/felops-ai/issues/13) | [#138](https://github.com/FelOps-platform/felops-ai/pull/138) |
| 1.4 | Retriever v0 | Done | [#14](https://github.com/FelOps-platform/felops-ai/issues/14) | [#139](https://github.com/FelOps-platform/felops-ai/pull/139) |
| 1.5 | Graph v1 | Done | [#15](https://github.com/FelOps-platform/felops-ai/issues/15) | [#141](https://github.com/FelOps-platform/felops-ai/pull/141) |
| 1.6 | `customer_support` persona, wizard block | Done | [#16](https://github.com/FelOps-platform/felops-ai/issues/16) | [#143](https://github.com/FelOps-platform/felops-ai/pull/143) |
| 1.7 | `POST .../messages` | Done | [#17](https://github.com/FelOps-platform/felops-ai/issues/17) | [#130](https://github.com/FelOps-platform/felops-ai/pull/130) |
| 1.8 | SSE `.../events` | Done | [#18](https://github.com/FelOps-platform/felops-ai/issues/18) | [#144](https://github.com/FelOps-platform/felops-ai/pull/144) |
| 1.9 | Knowledge-sources API | Done | [#19](https://github.com/FelOps-platform/felops-ai/issues/19) | [#140](https://github.com/FelOps-platform/felops-ai/pull/140) |
| 1.10 | Mock MCP server, Connector adapter | Done | [#20](https://github.com/FelOps-platform/felops-ai/issues/20) | [#125](https://github.com/FelOps-platform/felops-ai/pull/125), [#127](https://github.com/FelOps-platform/felops-ai/pull/127) |
| 1.11 | `effective_tools(P, S)` | Done | [#21](https://github.com/FelOps-platform/felops-ai/issues/21) | [#126](https://github.com/FelOps-platform/felops-ai/pull/126) |
| 1.12 | Catalog entries | Done | [#22](https://github.com/FelOps-platform/felops-ai/issues/22) | [#128](https://github.com/FelOps-platform/felops-ai/pull/128) |

**P2, Tool slice:** all ten done.

| ID | Task | State | Issue | PR |
| --- | --- | --- | --- | --- |
| 2.1 | Tool Registry v0 | Done | [#23](https://github.com/FelOps-platform/felops-ai/issues/23) | [#131](https://github.com/FelOps-platform/felops-ai/pull/131) |
| 2.2 | Executor v0 | Done | [#24](https://github.com/FelOps-platform/felops-ai/issues/24) | [#134](https://github.com/FelOps-platform/felops-ai/pull/134) |
| 2.3 | Policy Engine v0 | Done | [#25](https://github.com/FelOps-platform/felops-ai/issues/25) | [#132](https://github.com/FelOps-platform/felops-ai/pull/132) |
| 2.4 | Graph v2 | Done ([brief](work/2.4-graph-v2/brief.md)) | [#26](https://github.com/FelOps-platform/felops-ai/issues/26) | [#155](https://github.com/FelOps-platform/felops-ai/pull/155) |
| 2.5 | Per-request `agent_config`, minimal `config:validate` | Done | [#27](https://github.com/FelOps-platform/felops-ai/issues/27) | [#153](https://github.com/FelOps-platform/felops-ai/pull/153) |
| 2.6 | `retrieval.completed` and `tool.*` events | Done ([plan](work/2.6-events-retrieval-tool-envelope/plan.md)) | [#28](https://github.com/FelOps-platform/felops-ai/issues/28) | [#154](https://github.com/FelOps-platform/felops-ai/pull/154) |
| 2.7 | PDF and DOCX parsers | Done ([brief](work/2.7-document-parsers/brief.md)) | [#29](https://github.com/FelOps-platform/felops-ai/issues/29) | [#152](https://github.com/FelOps-platform/felops-ai/pull/152), [#156](https://github.com/FelOps-platform/felops-ai/pull/156) |
| 2.8 | Web URL parser | Done ([plan](work/2.8-web-url-parser/plan.md)) | [#30](https://github.com/FelOps-platform/felops-ai/issues/30) | [#157](https://github.com/FelOps-platform/felops-ai/pull/157) |
| 2.9 | Retrieval eval seed | Done ([brief](work/2.9-retrieval-eval-seed/brief.md), [plan](work/2.9-retrieval-eval-seed/plan.md)) | [#31](https://github.com/FelOps-platform/felops-ai/issues/31) | [#160](https://github.com/FelOps-platform/felops-ai/pull/160) |
| 2.10 | Catalog sync | Done ([brief](work/2.10-catalog-sync/brief.md), [plan](work/2.10-catalog-sync/plan.md)) | [#142](https://github.com/FelOps-platform/felops-ai/issues/142) | [#158](https://github.com/FelOps-platform/felops-ai/pull/158) |

**P3, Approval and resume:** ten done (3.1 [#162](https://github.com/FelOps-platform/felops-ai/pull/162), 3.2 [#164](https://github.com/FelOps-platform/felops-ai/pull/164), 3.3 [#133](https://github.com/FelOps-platform/felops-ai/pull/133), 3.4 [#166](https://github.com/FelOps-platform/felops-ai/pull/166), 3.5 [#163](https://github.com/FelOps-platform/felops-ai/pull/163), 3.6 [#135](https://github.com/FelOps-platform/felops-ai/pull/135), 3.8 [#165](https://github.com/FelOps-platform/felops-ai/pull/165), 3.10 [#168](https://github.com/FelOps-platform/felops-ai/pull/168), 3.11 [#167](https://github.com/FelOps-platform/felops-ai/pull/167), 3.12 [#169](https://github.com/FelOps-platform/felops-ai/pull/169)), two superseded (3.7 [#38](https://github.com/FelOps-platform/felops-ai/issues/38), 3.9 [#40](https://github.com/FelOps-platform/felops-ai/issues/40) — folded into 2.4, 3.4, 3.8, and 5.3); post-P3 integration fixes and live verification landed in [#170](https://github.com/FelOps-platform/felops-ai/pull/170).

| ID | Task | State | Issue | PR |
| --- | --- | --- | --- | --- |
| 3.1 | Postgres checkpointer | Done ([brief](work/3.1-postgres-checkpointer/brief.md), [plan](work/3.1-postgres-checkpointer/plan.md)) | [#32](https://github.com/FelOps-platform/felops-ai/issues/32) | [#162](https://github.com/FelOps-platform/felops-ai/pull/162) |
| 3.2 | `approval_gate` | Done ([brief](work/3.2-approval-gate/brief.md), [plan](work/3.2-approval-gate/plan.md), [ADR-0009](adr/ADR-0009-two-node-approval-gate-interrupt.md)) | [#33](https://github.com/FelOps-platform/felops-ai/issues/33) | [#164](https://github.com/FelOps-platform/felops-ai/pull/164) |
| 3.3 | Policy v1: `requires_approval` | Done | [#34](https://github.com/FelOps-platform/felops-ai/issues/34) | [#133](https://github.com/FelOps-platform/felops-ai/pull/133) |
| 3.4 | Approval decision endpoint | Done ([brief](work/3.4-approval-decision-endpoint/brief.md), [plan](work/3.4-approval-decision-endpoint/plan.md); [#170](https://github.com/FelOps-platform/felops-ai/pull/170) fixed the Planner v0 regression in 3.4's live approval test and added post-approval `provider_error` coverage) | [#35](https://github.com/FelOps-platform/felops-ai/issues/35) | [#166](https://github.com/FelOps-platform/felops-ai/pull/166), [#170](https://github.com/FelOps-platform/felops-ai/pull/170) |
| 3.5 | Jobs table, `GET .../jobs/{id}` | Done ([brief](work/3.5-jobs-table-status-endpoint/brief.md), [plan](work/3.5-jobs-table-status-endpoint/plan.md)) | [#36](https://github.com/FelOps-platform/felops-ai/issues/36) | [#163](https://github.com/FelOps-platform/felops-ai/pull/163) |
| 3.6 | Idempotency ledger | Done ([brief](work/3.6-idempotency-ledger/brief.md), [plan](work/3.6-idempotency-ledger/plan.md)) | [#37](https://github.com/FelOps-platform/felops-ai/issues/37) | [#135](https://github.com/FelOps-platform/felops-ai/pull/135) |
| 3.7 | Tool outcome handling (the issue still says Verifier v0, marked superseded) | Superseded | [#38](https://github.com/FelOps-platform/felops-ai/issues/38) | [#136](https://github.com/FelOps-platform/felops-ai/pull/136) (closed) |
| 3.8 | Planner v0 | Done ([brief](work/3.8-planner-v0/brief.md), [plan](work/3.8-planner-v0/plan.md), [ADR-0010](adr/ADR-0010-bounded-planner-v0-port-and-hybrid-dispatch.md)) | [#39](https://github.com/FelOps-platform/felops-ai/issues/39) | [#165](https://github.com/FelOps-platform/felops-ai/pull/165) |
| 3.9 | Tool failure path (folded into 2.4 [#155](https://github.com/FelOps-platform/felops-ai/pull/155), 3.4 [#166](https://github.com/FelOps-platform/felops-ai/pull/166), 3.8 [#165](https://github.com/FelOps-platform/felops-ai/pull/165), and 5.3; verification moved to Backend per [ADR-0004](adr/ADR-0004-backend-owns-verification.md)) | Superseded | [#40](https://github.com/FelOps-platform/felops-ai/issues/40) | – |
| 3.10 | Webhook sender | Done ([brief](work/3.10-backend-webhook-sender/brief.md), [plan](work/3.10-backend-webhook-sender/plan.md)) | [#41](https://github.com/FelOps-platform/felops-ai/issues/41) | [#168](https://github.com/FelOps-platform/felops-ai/pull/168) |
| 3.11 | Ingestion status machine | Done ([brief](work/3.11-ingestion-status/brief.md), [plan](work/3.11-ingestion-status/plan.md)) | [#42](https://github.com/FelOps-platform/felops-ai/issues/42) | [#167](https://github.com/FelOps-platform/felops-ai/pull/167) |
| 3.12 | Heading-aware chunking | Done ([brief](work/3.12-heading-aware-chunking/brief.md), [plan](work/3.12-heading-aware-chunking/plan.md), [review](work/3.12-heading-aware-chunking/review-pr-169.md)) | [#43](https://github.com/FelOps-platform/felops-ai/issues/43) | [#169](https://github.com/FelOps-platform/felops-ai/pull/169) |

**P4, Config, modes, preview:** Tasks `4.1` ([#174](https://github.com/FelOps-platform/felops-ai/pull/174)) and `4.2` ([#172](https://github.com/FelOps-platform/felops-ai/pull/172)) merged; Task `4.3` verified with [PR #173](https://github.com/FelOps-platform/felops-ai/pull/173) targeting `dev`; remaining issues (`#47`–`#53`) and P5+ issues through `#114` remain open with no PR ([issue list](https://github.com/FelOps-platform/felops-ai/issues)).

| ID | Task | State | Issue | PR |
| --- | --- | --- | --- | --- |
| 4.1 | File prompt templates v1 | Done ([brief](work/4.1-file-prompt-templates-v1/brief.md), [plan](work/4.1-file-prompt-templates-v1/plan.md)) | [#44](https://github.com/FelOps-platform/felops-ai/issues/44) | [#174](https://github.com/FelOps-platform/felops-ai/pull/174) |
| 4.2 | Conversation Manager | Done ([brief](work/4.2-conversation-manager/brief.md), [plan](work/4.2-conversation-manager/plan.md); live Postgres 16, TEI BGE-M3, Qdrant, Mock Backend & DeepSeek verified) | [#45](https://github.com/FelOps-platform/felops-ai/issues/45) | [#172](https://github.com/FelOps-platform/felops-ai/pull/172) |
| 4.3 | `POST .../conversations/{id}/mode` | Verified ([brief](work/4.3-conversation-mode-endpoint/brief.md), [plan](work/4.3-conversation-mode-endpoint/plan.md); live Postgres 16, TEI BGE-M3, Qdrant, Mock Backend & DeepSeek verified) | [#46](https://github.com/FelOps-platform/felops-ai/issues/46) (close on merge) | [#173](https://github.com/FelOps-platform/felops-ai/pull/173) |
| 4.6 | Guardrails v1 (injection regex, output language & forbidden content) | Verified ([brief](work/4.6-guardrails-v1/brief.md), [plan](work/4.6-guardrails-v1/plan.md), [ADR-0012](adr/ADR-0012-guardrails-v1-and-buffered-output-screening.md); live Postgres 16, TEI BGE-M3, Qdrant, Mock Backend & DeepSeek verified) | [#49](https://github.com/FelOps-platform/felops-ai/issues/49) | [#176](https://github.com/FelOps-platform/felops-ai/pull/176) |

## In flight

- **[#38](https://github.com/FelOps-platform/felops-ai/issues/38)** (task 3.7): a 27 November comment marks the Verifier v0 scope superseded
  because verification moved to the Backend ([ADR-0004](adr/ADR-0004-backend-owns-verification.md)).
- **[#40](https://github.com/FelOps-platform/felops-ai/issues/40)** (task 3.9): closed as superseded — folded into tasks 2.4 ([#155](https://github.com/FelOps-platform/felops-ai/pull/155)), 3.4 ([#166](https://github.com/FelOps-platform/felops-ai/pull/166)), 3.8 ([#165](https://github.com/FelOps-platform/felops-ai/pull/165)), and 5.3 (verification moved to the Backend per [ADR-0004](adr/ADR-0004-backend-owns-verification.md)).

## Known gaps

- **Orphaned jobs after an ungraceful crash:** a process crash can leave `queued` / `running` rows behind, and startup does not resume or fail them yet; recovery is Task `5.8`.
- **Single-replica ingestion serialization:** per-source locking in `KnowledgeSourceService` uses an in-process `asyncio.Lock` (matching Execution Plan §1's single-process V1 assumption); multi-replica deployments will need a Postgres lease or advisory lock before horizontal scaling.
- **Backend webhook handler coordination:** the AI Service now sends `job.completed`, `approval.required`, and `ingestion.status` to `POST /webhooks/ai` (matching the mock sink, which validates and deduplicates by `event_id`). The real Backend handler must accept `job.completed` with `data.status: "done" | "failed"` and optional `data.error`, and empty/`null` `conversation_id` on `ingestion.status` (plus `processing` status and ingest `job_id` from Task `3.11`). `docs/new_version/ai-service-contract.md` was left unchanged; its Backend copy may need the `job.completed` failure shape and `usage.recorded` emission (Task `5.4`).
- **Catalog sync built; full `config:validate` diagnostics still pending:** Task 2.10 `#158` adds
  the `PUT /catalog` push and the startup `GET /catalog?full=true` pull with fail-soft seeding (see
  Tool registry above). What remains is task 4.10's richer validation: `config:validate` still
  returns the minimal task 2.5 stub, so user-facing `unknown_tool` / `tool_removed` /
  `tool_unreachable` diagnostics are not built yet.
- **`tool.*` events are stream-only:** live `tool.started` / `tool.completed` reach SSE through
  LangGraph's `custom` stream ([`emit_to_stream`](../src/felops/orchestrator/stream_events.py)), while
  `state.execution_trace` records `retrieval.completed`, `approval.required`, `approval.resolved`, and `message.final`. The canonical
  `/trace` endpoint and Postgres events table are task 4.4.
- **Router and responder remain deterministic:** `router` and `responder` now resolve
  `prompts/platform/router.md` and `prompts/platform/responder.md` by `sub_agent_id` to record
  content-hash versions in `AgentState.prompt_versions` (Task 4.1), but neither invokes an LLM yet;
  LLM routing belongs to Task 4.7.
- **SSE replay is process-local:** [`EventBus`](../src/felops/services/event_bus.py) keeps a bounded
  history of 1000 events per conversation in memory; a restart wipes it and deltas are not retained,
  so durable `Last-Event-ID` replay is task 4.4.
- **Catalog copy is volatile:** the synced catalog lives in `ToolRegistry._catalog` memory and falls
  back to the seed file on restart. [ADR-0008](adr/ADR-0008-shared-postgres-pool-migrations-and-checkpointer.md)
  defers Postgres catalog persistence for V1 because startup pull plus seed fallback is sufficient,
  and flags Contract §1 and design §4.3 wording for Backend sync.
- **Real Backend catalog shape unverified:** the [2.10 plan](work/2.10-catalog-sync/plan.md) records
  that Backend PR #13 exposed `GET /internal/catalog` with 7 fields and omitted templates, while the
  AI Service expects the 8-field `GET /catalog?full=true` shape. Whether the real Backend now matches
  is Unknown until the Backend team confirms.
- **`202 running` status contract detail:** [`BackendConnector`](../src/felops/adapters/connector/backend.py)
  polls `POST .../tools/call` with the same `idempotencyKey` up to `backend.max_running_polls` times
  and returns `execution_in_progress` (`retryable=True`) if still running; a dedicated Backend execution
  status endpoint is not defined in the contract.
