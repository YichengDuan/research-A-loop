-- Phase 4 causal hypothesis graph (in-run records only; still NOT long-term memory)
-- Versioned schema: hg-4.0 (see researchloop/hypgraph/schema.py). Bodies are the Pydantic JSON.
CREATE TABLE hg_nodes (
    run_id              TEXT NOT NULL,
    node_id             TEXT NOT NULL,
    kind                TEXT NOT NULL,
    status              TEXT NOT NULL,
    body_json           TEXT NOT NULL,
    updated_at          REAL NOT NULL,
    PRIMARY KEY (run_id, node_id)
);

-- Edge table: typed relations with scope, provenance, status and evidence ids.
CREATE TABLE hg_edges (
    run_id              TEXT NOT NULL,
    edge_id             TEXT NOT NULL,
    src                 TEXT NOT NULL,
    rel                 TEXT NOT NULL,
    dst                 TEXT NOT NULL,
    status              TEXT NOT NULL,
    causal              INTEGER NOT NULL DEFAULT 0,
    body_json           TEXT NOT NULL,
    updated_at          REAL NOT NULL,
    PRIMARY KEY (run_id, edge_id)
);
CREATE INDEX hg_edges_src ON hg_edges(run_id, src);
CREATE INDEX hg_edges_dst ON hg_edges(run_id, dst);

-- Structured evidence (experiment ids + predeclared design) behind every status change.
CREATE TABLE hg_evidence (
    run_id              TEXT NOT NULL,
    evidence_id         TEXT NOT NULL,
    kind                TEXT NOT NULL,
    body_json           TEXT NOT NULL,
    created_at          REAL NOT NULL,
    PRIMARY KEY (run_id, evidence_id)
);

-- Version DAG (mirrors git lineage; never rewrites it).
CREATE TABLE hg_versions (
    run_id              TEXT NOT NULL,
    commit_sha          TEXT NOT NULL,
    status              TEXT NOT NULL,
    body_json           TEXT NOT NULL,
    updated_at          REAL NOT NULL,
    PRIMARY KEY (run_id, commit_sha)
);

-- Append-only audit of status changes.
CREATE TABLE hg_audit (
    run_id              TEXT NOT NULL,
    seq                 INTEGER NOT NULL,
    target              TEXT NOT NULL,
    new_status          TEXT NOT NULL,
    body_json           TEXT NOT NULL,
    created_at          REAL NOT NULL,
    PRIMARY KEY (run_id, seq)
);
