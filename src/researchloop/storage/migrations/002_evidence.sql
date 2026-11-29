-- Phase 2 evidence layer (in-run records only; still NOT long-term memory)
ALTER TABLE iterations ADD COLUMN evidence_json TEXT;

-- One row per policy decision point: candidates, scores, constraints, choice, then what was observed.
CREATE TABLE decision_traces (
    run_id              TEXT NOT NULL,
    iteration_id        TEXT NOT NULL DEFAULT '',
    attempt             INTEGER NOT NULL DEFAULT 0,
    point               TEXT NOT NULL,          -- evidence | review | next_iteration | linear
    step                INTEGER NOT NULL,
    policy              TEXT NOT NULL,
    chosen              TEXT NOT NULL,
    trace_json          TEXT NOT NULL,
    created_at          REAL NOT NULL,
    PRIMARY KEY (run_id, iteration_id, attempt, point, step)
);

-- Every measurement the evidence layer used, with its fidelity, arm and fingerprint.
CREATE TABLE evidence_observations (
    run_id              TEXT NOT NULL,
    iteration_id        TEXT NOT NULL,
    attempt             INTEGER NOT NULL,
    experiment_id       TEXT NOT NULL,
    fidelity            INTEGER NOT NULL,
    arm                 TEXT NOT NULL,          -- cand | ref
    pair                INTEGER NOT NULL,
    fingerprint         TEXT,
    value               REAL,
    ok                  INTEGER NOT NULL,
    elapsed_s           REAL,
    reused_from         TEXT,
    created_at          REAL NOT NULL,
    PRIMARY KEY (run_id, iteration_id, attempt, fidelity, arm, pair)
);
CREATE INDEX evidence_obs_fp ON evidence_observations(run_id, fingerprint);
