-- Task 3.5: jobs table and partial unique indexes for idempotency, approval lookup,
-- and conversation concurrency/pause invariants.

CREATE TABLE IF NOT EXISTS jobs (
    job_id          UUID        PRIMARY KEY,
    workspace_id    TEXT        NOT NULL,
    conversation_id TEXT        NOT NULL,
    agent_id        TEXT        NOT NULL,
    job_type        TEXT        NOT NULL CHECK (job_type IN ('interactive', 'resume', 'ingest')),
    status          TEXT        NOT NULL CHECK (status IN ('queued', 'running', 'waiting_approval', 'done', 'failed')),
    idempotency_key TEXT        CHECK (idempotency_key IS NULL OR btrim(idempotency_key) <> ''),
    approval_id     TEXT        CHECK (approval_id IS NULL OR btrim(approval_id) <> ''),
    request         JSONB       NOT NULL,
    error           TEXT,
    created_at      TIMESTAMPTZ NOT NULL,
    updated_at      TIMESTAMPTZ NOT NULL,
    finished_at     TIMESTAMPTZ
);

-- F3/F13: same key -> same job; many NULL keys allowed.
CREATE UNIQUE INDEX IF NOT EXISTS jobs_idempotency_uq
    ON jobs (workspace_id, idempotency_key) WHERE idempotency_key IS NOT NULL;

-- F9: lookup by approval_id, one job per approval.
CREATE UNIQUE INDEX IF NOT EXISTS jobs_approval_uq
    ON jobs (workspace_id, approval_id) WHERE approval_id IS NOT NULL;

-- F4: at most one active (queued/running) interactive/resume job per conversation.
CREATE UNIQUE INDEX IF NOT EXISTS jobs_one_active_per_conversation_uq
    ON jobs (workspace_id, conversation_id)
    WHERE status IN ('queued', 'running') AND job_type IN ('interactive', 'resume');

-- At most one paused waiting_approval job per conversation.
CREATE UNIQUE INDEX IF NOT EXISTS jobs_one_waiting_approval_per_conversation_uq
    ON jobs (workspace_id, conversation_id)
    WHERE status = 'waiting_approval';

-- Guarantee no two interactive jobs can race past a waiting_approval pause.
CREATE UNIQUE INDEX IF NOT EXISTS jobs_one_interactive_open_per_conversation_uq
    ON jobs (workspace_id, conversation_id)
    WHERE job_type = 'interactive' AND status IN ('queued', 'running', 'waiting_approval');
