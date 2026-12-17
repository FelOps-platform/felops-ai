-- Task 3.6: Durable workspace-scoped idempotency ledger for tool calls (ADR-0008).

CREATE TABLE IF NOT EXISTS idempotency_ledger (
    workspace_id TEXT        NOT NULL CHECK (btrim(workspace_id) <> ''),
    idem_key     TEXT        NOT NULL CHECK (btrim(idem_key) <> ''),
    result       JSONB       NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (workspace_id, idem_key)
);

CREATE INDEX IF NOT EXISTS idempotency_ledger_created_at_idx
    ON idempotency_ledger (created_at);
