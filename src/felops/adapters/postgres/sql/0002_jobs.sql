-- Task 3.5: jobs table and partial unique indexes for idempotency, approval lookup,
-- and one active job per conversation.

CREATE TABLE IF NOT EXISTS jobs (
    job_id          UUID        PRIMARY KEY,
    workspace_id    TEXT        NOT NULL,
    conversation_id TEXT        NOT NULL,
    agent_id        TEXT        NOT NULL,
    job_type        TEXT        NOT NULL CHECK (job_type IN ('interactive', 'resume')),
    status          TEXT        NOT NULL CHECK (status IN ('queued', 'running', 'waiting_approval', 'done', 'failed')),
    idempotency_key TEXT,
    approval_id     TEXT,
    request         JSONB       NOT NULL,
    error           TEXT,
    created_at      TIMESTAMPTZ NOT NULL,
    updated_at      TIMESTAMPTZ NOT NULL
);

-- F3/F13: same key -> same job; many NULL keys allowed.
CREATE UNIQUE INDEX IF NOT EXISTS jobs_idempotency_uq
    ON jobs (workspace_id, idempotency_key) WHERE idempotency_key IS NOT NULL;

-- F9: lookup by approval_id, one job per approval.
CREATE UNIQUE INDEX IF NOT EXISTS jobs_approval_uq
    ON jobs (workspace_id, approval_id) WHERE approval_id IS NOT NULL;

-- F4: at most one active (queued/running) job per conversation.
CREATE UNIQUE INDEX IF NOT EXISTS jobs_one_active_per_conversation_uq
    ON jobs (workspace_id, conversation_id) WHERE status IN ('queued', 'running');
