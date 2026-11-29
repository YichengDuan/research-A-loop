-- ResearchLoop runtime state (run tracking; NOT long-term memory)
CREATE TABLE runs (
    run_id              TEXT PRIMARY KEY,
    project             TEXT NOT NULL,
    status              TEXT NOT NULL,
    state               TEXT NOT NULL,
    control             TEXT NOT NULL DEFAULT 'none',
    config_json         TEXT NOT NULL,
    config_hash         TEXT NOT NULL,
    goal                TEXT NOT NULL DEFAULT '',
    current_iteration   INTEGER NOT NULL DEFAULT 0,
    baseline_commit     TEXT,
    baseline_info_json  TEXT,
    baseline_metrics_json TEXT,
    best_commit         TEXT,
    best_iteration      INTEGER,
    best_metrics_json   TEXT,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    no_progress_count   INTEGER NOT NULL DEFAULT 0,
    gpu_seconds         REAL NOT NULL DEFAULT 0,
    agent_calls         INTEGER NOT NULL DEFAULT 0,
    cost_usd            REAL NOT NULL DEFAULT 0,
    cost_unavailable_calls INTEGER NOT NULL DEFAULT 0,
    stop_reason         TEXT,
    driver_pid          INTEGER,
    driver_ctime        REAL,
    created_at          REAL NOT NULL,
    updated_at          REAL NOT NULL
);

CREATE TABLE iterations (
    iteration_id        TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL REFERENCES runs(run_id),
    idx                 INTEGER NOT NULL,
    state               TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'active',
    mode                TEXT NOT NULL DEFAULT 'new',   -- new | revise | branch
    parent_commit       TEXT,
    branch              TEXT,
    worktree            TEXT,
    hypothesis_id       TEXT,
    candidate_commit    TEXT,
    tunable_params_json TEXT,
    experiment_attempt  INTEGER NOT NULL DEFAULT 0,
    validation_json     TEXT,
    evaluation_json     TEXT,
    review_json         TEXT,
    decision            TEXT,
    decision_rationale  TEXT,
    next_direction      TEXT,
    created_at          REAL NOT NULL,
    updated_at          REAL NOT NULL,
    UNIQUE (run_id, idx)
);

CREATE TABLE hypotheses (
    run_id              TEXT NOT NULL REFERENCES runs(run_id),
    hypothesis_id       TEXT NOT NULL,
    iteration_id        TEXT NOT NULL,
    body_json           TEXT NOT NULL,
    created_at          REAL NOT NULL,
    PRIMARY KEY (run_id, hypothesis_id)
);

CREATE TABLE agent_tasks (
    task_id             TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL,
    iteration_id        TEXT,
    role                TEXT NOT NULL,
    kind                TEXT NOT NULL,
    harness             TEXT NOT NULL,
    attempt             INTEGER NOT NULL DEFAULT 1,
    status              TEXT NOT NULL,          -- pending|running|succeeded|failed|interrupted|cancelled
    request_json        TEXT NOT NULL,
    result_json         TEXT,
    external_json       TEXT,                   -- harness refs: session id, pid, orca run/task/dispatch ids
    usage_json          TEXT,
    error               TEXT,
    created_at          REAL NOT NULL,
    started_at          REAL,
    finished_at         REAL
);
CREATE INDEX agent_tasks_iter ON agent_tasks(iteration_id, kind);

CREATE TABLE experiments (
    experiment_id       TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL,
    iteration_id        TEXT,
    kind                TEXT NOT NULL,
    spec_json           TEXT NOT NULL,
    spec_hash           TEXT NOT NULL,
    status              TEXT NOT NULL,
    priority            INTEGER NOT NULL DEFAULT 0,
    gpus_requested      INTEGER NOT NULL DEFAULT 0,
    supervisor_pid      INTEGER,
    supervisor_ctime    REAL,
    result_json         TEXT,
    cancel_requested    INTEGER NOT NULL DEFAULT 0,
    queued_at           REAL NOT NULL,
    started_at          REAL,
    finished_at         REAL
);
CREATE INDEX experiments_status ON experiments(status, priority, queued_at);

CREATE TABLE metrics (
    experiment_id       TEXT NOT NULL REFERENCES experiments(experiment_id),
    name                TEXT NOT NULL,
    value               REAL,
    value_json          TEXT NOT NULL,
    PRIMARY KEY (experiment_id, name)
);

CREATE TABLE decisions (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT NOT NULL,
    iteration_id        TEXT,
    proposed            TEXT,
    final               TEXT NOT NULL,
    rationale           TEXT,
    override_reason     TEXT,
    created_at          REAL NOT NULL
);

CREATE TABLE events (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                  REAL NOT NULL,
    run_id              TEXT,
    iteration_id        TEXT,
    type                TEXT NOT NULL,
    payload_json        TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX events_run ON events(run_id, id);

-- One row per held resource. resource is a GPU UUID or '__machine__'.
CREATE TABLE reservations (
    resource            TEXT PRIMARY KEY,
    experiment_id       TEXT NOT NULL,
    created_at          REAL NOT NULL
);

-- Inbound-message dedup (e.g. Orca deliveries). Persist before ack.
CREATE TABLE processed_messages (
    source              TEXT NOT NULL,
    message_id          TEXT NOT NULL,
    task_id             TEXT,
    processed_at        REAL NOT NULL,
    PRIMARY KEY (source, message_id)
);
