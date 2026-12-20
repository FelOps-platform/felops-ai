-- Task 4.2: durable conversation threads, ordered messages, and job bindings.
-- Scoped by workspace_id (colon-free) so thread IDs stay unambiguous and isolated.

CREATE TABLE IF NOT EXISTS conversations (
    workspace_id        TEXT        NOT NULL CHECK (btrim(workspace_id) <> '' AND position(':' in workspace_id) = 0),
    conversation_id     TEXT        NOT NULL CHECK (btrim(conversation_id) <> ''),
    agent_id            TEXT        CHECK (agent_id IS NULL OR btrim(agent_id) <> ''),
    active_sub_agent_id TEXT        NOT NULL DEFAULT 'customer_support' CHECK (btrim(active_sub_agent_id) <> ''),
    audience            TEXT        NOT NULL DEFAULT 'external' CHECK (audience IN ('external', 'internal')),
    mode                TEXT        NOT NULL DEFAULT 'active' CHECK (mode IN ('active', 'assistance_requested', 'human_control', 'closed')),
    mode_updated_by     TEXT        CHECK (mode_updated_by IS NULL OR btrim(mode_updated_by) <> ''),
    mode_updated_at     TIMESTAMPTZ,
    last_job_id         TEXT        CHECK (last_job_id IS NULL OR btrim(last_job_id) <> ''),
    message_count       INTEGER     NOT NULL DEFAULT 0 CHECK (message_count >= 0),
    created_at          TIMESTAMPTZ NOT NULL,
    updated_at          TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (workspace_id, conversation_id)
);

CREATE TABLE IF NOT EXISTS conversation_messages (
    workspace_id    TEXT        NOT NULL CHECK (btrim(workspace_id) <> '' AND position(':' in workspace_id) = 0),
    conversation_id TEXT        NOT NULL CHECK (btrim(conversation_id) <> ''),
    seq             INTEGER     NOT NULL CHECK (seq >= 1),
    message_id      TEXT        NOT NULL CHECK (btrim(message_id) <> ''),
    role            TEXT        NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content         TEXT        NOT NULL,
    sender_id       TEXT,
    sender_name     TEXT,
    job_id          TEXT        CHECK (job_id IS NULL OR btrim(job_id) <> ''),
    channel         TEXT        NOT NULL DEFAULT '',
    locale          TEXT        NOT NULL DEFAULT 'en',
    created_at      TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (workspace_id, conversation_id, seq),
    UNIQUE (workspace_id, conversation_id, message_id),
    FOREIGN KEY (workspace_id, conversation_id)
        REFERENCES conversations (workspace_id, conversation_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS conversation_jobs (
    workspace_id    TEXT        NOT NULL CHECK (btrim(workspace_id) <> '' AND position(':' in workspace_id) = 0),
    job_id          TEXT        NOT NULL CHECK (btrim(job_id) <> ''),
    conversation_id TEXT        NOT NULL CHECK (btrim(conversation_id) <> ''),
    created_at      TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (workspace_id, job_id),
    FOREIGN KEY (workspace_id, conversation_id)
        REFERENCES conversations (workspace_id, conversation_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS conversation_jobs_thread_idx
    ON conversation_jobs (workspace_id, conversation_id, created_at);
