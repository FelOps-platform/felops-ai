-- Task 3.11: durable knowledge-source status rows.
-- Keyed by workspace and Backend-assigned source_id; no unique content_hash index
-- because dedupe is scoped to one source.

CREATE TABLE IF NOT EXISTS knowledge_sources (
    workspace_id      TEXT        NOT NULL CHECK (btrim(workspace_id) <> ''),
    source_id         TEXT        NOT NULL CHECK (btrim(source_id) <> ''),
    agent_id          TEXT        NOT NULL CHECK (btrim(agent_id) <> ''),
    source_type       TEXT        NOT NULL CHECK (source_type IN ('text', 'txt', 'url', 'pdf', 'docx')),
    name              TEXT        NOT NULL CHECK (btrim(name) <> ''),
    status            TEXT        NOT NULL CHECK (status IN ('processing', 'ready', 'failed')),
    chunks            INTEGER     NOT NULL DEFAULT 0 CHECK (chunks >= 0),
    error             TEXT        CHECK (error IS NULL OR btrim(error) <> ''),
    content_hash      TEXT        CHECK (content_hash IS NULL OR btrim(content_hash) <> ''),
    index_fingerprint TEXT        CHECK (index_fingerprint IS NULL OR btrim(index_fingerprint) <> ''),
    job_id            TEXT        CHECK (job_id IS NULL OR btrim(job_id) <> ''),
    created_at        TIMESTAMPTZ NOT NULL,
    updated_at        TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (workspace_id, source_id),
    CONSTRAINT knowledge_sources_ready_invariants CHECK (
        status <> 'ready'
        OR (
            chunks >= 1
            AND content_hash IS NOT NULL
            AND btrim(content_hash) <> ''
            AND index_fingerprint IS NOT NULL
            AND btrim(index_fingerprint) <> ''
            AND error IS NULL
        )
    ),
    CONSTRAINT knowledge_sources_failed_invariants CHECK (
        status <> 'failed' OR (error IS NOT NULL AND btrim(error) <> '')
    ),
    CONSTRAINT knowledge_sources_processing_invariants CHECK (
        status <> 'processing' OR error IS NULL
    )
);

-- Agent purge lookup.
CREATE INDEX IF NOT EXISTS knowledge_sources_workspace_agent_idx
    ON knowledge_sources (workspace_id, agent_id);
