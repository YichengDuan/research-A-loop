-- Phase 3 hardware world model (in-run records only; still NOT long-term memory)
-- Every prediction the runtime made, with the model version and hardware it came from; the measured
-- outcome is joined later for error analysis. A prediction never replaces a measurement.
CREATE TABLE hw_predictions (
    prediction_id       TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL,
    iteration_id        TEXT NOT NULL DEFAULT '',
    attempt             INTEGER NOT NULL DEFAULT 0,
    fidelity            INTEGER NOT NULL DEFAULT 4,
    model_version       TEXT NOT NULL,
    hardware            TEXT NOT NULL,
    device_uuid         TEXT,
    prediction_json     TEXT NOT NULL,
    observed_effect_pct REAL,
    created_at          REAL NOT NULL
);
CREATE INDEX hw_predictions_run ON hw_predictions(run_id, iteration_id);

-- Diagnostic actions (timelines, counters, degraded paths) and their outcomes.
CREATE TABLE hw_observations (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT,
    iteration_id        TEXT,
    action              TEXT NOT NULL,
    observation_json    TEXT NOT NULL,
    created_at          REAL NOT NULL
);
