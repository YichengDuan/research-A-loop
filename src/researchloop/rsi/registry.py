"""The trusted kernel's state: policy versions, candidates, evaluation cache, resource ledger, audit log.

A separate SQLite database (never a run-state DB). Properties the meta loop relies on:

- **Append-only audit log.** Every kernel decision is an event whose hash chains to the previous one;
  UPDATE/DELETE on events, versions and ledger rows are refused by triggers. ``verify()`` re-computes the
  chain. (This is tamper-*evidence* inside one trust domain; it is not OS isolation. See ADR-0006.)
- **Versioned policies.** A version is immutable; which version is active is derived from the last
  ``promote``/``rollback`` event, so rollback never rewrites history.
- **Resource ledger.** Every campaign the kernel runs is charged once (cache hits are free), with its
  purpose (static check, dev screen, promotion, canary, final test, proposer tokens). Meta budgets are
  enforced against it.
- **Sealed final test.** ``open_final()`` succeeds once per meta run.
- **Human stop.** ``request_stop()`` is honoured at the next checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from researchloop.rsi.surface import canonical, policy_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta_runs(run_id TEXT PRIMARY KEY, created_at REAL, config_json TEXT, config_hash TEXT);
CREATE TABLE IF NOT EXISTS versions(run_id TEXT, version INTEGER, parent INTEGER, overlay_json TEXT,
    policy_hash TEXT, candidate_id TEXT, created_at REAL, PRIMARY KEY(run_id, version));
CREATE TABLE IF NOT EXISTS candidates(run_id TEXT, candidate_id TEXT, generation INTEGER, json TEXT,
    status TEXT, detail_json TEXT, PRIMARY KEY(run_id, candidate_id));
CREATE TABLE IF NOT EXISTS evaluations(key TEXT PRIMARY KEY, result_json TEXT);
CREATE TABLE IF NOT EXISTS ledger(run_id TEXT, seq INTEGER, category TEXT, campaigns INTEGER, gpu_s REAL,
    tokens REAL, wall_s REAL, note TEXT, created_at REAL, PRIMARY KEY(run_id, seq));
CREATE TABLE IF NOT EXISTS events(run_id TEXT, seq INTEGER, kind TEXT, payload_json TEXT, prev_hash TEXT,
    hash TEXT, created_at REAL, PRIMARY KEY(run_id, seq));
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS versions_no_update BEFORE UPDATE ON versions BEGIN SELECT RAISE(ABORT, 'immutable'); END;
CREATE TRIGGER IF NOT EXISTS versions_no_delete BEFORE DELETE ON versions BEGIN SELECT RAISE(ABORT, 'immutable'); END;
CREATE TRIGGER IF NOT EXISTS ledger_no_update BEFORE UPDATE ON ledger BEGIN SELECT RAISE(ABORT, 'append-only'); END;
CREATE TRIGGER IF NOT EXISTS ledger_no_delete BEFORE DELETE ON ledger BEGIN SELECT RAISE(ABORT, 'append-only'); END;
"""

LEDGER_CATEGORIES = ("diagnosis", "static", "dev", "promotion", "canary", "final", "proposer")


class KernelError(RuntimeError):
    pass


def default_path(name: str) -> Path:
    import os

    base = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state")) / "researchloop" / "rsi"
    return base / f"{name}.db"


class Registry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), timeout=60, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")  # WAL stays consistent; a crash may lose only the last commits,
        # which resume recomputes (evaluations are deterministic and generations are recorded atomically at the end)
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------------ runs
    def create_run(self, run_id: str, config: dict[str, Any]) -> None:
        row = self.db.execute("SELECT config_hash FROM meta_runs WHERE run_id=?", (run_id,)).fetchone()
        h = hashlib.sha256(canonical(config).encode()).hexdigest()
        if row is not None:
            if row["config_hash"] != h:
                raise KernelError(f"meta run {run_id} exists with a different frozen config")
            return
        self.db.execute("INSERT INTO meta_runs VALUES(?,?,?,?)", (run_id, time.time(), canonical(config), h))
        self.event(run_id, "run_created", {"config_hash": h})

    def run_config(self, run_id: str) -> dict[str, Any]:
        row = self.db.execute("SELECT config_json FROM meta_runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KernelError(f"unknown meta run {run_id}")
        return json.loads(row["config_json"])

    def runs(self) -> list[str]:
        return [r["run_id"] for r in self.db.execute("SELECT run_id FROM meta_runs ORDER BY created_at")]

    # ------------------------------------------------------------------ events (hash chain)
    def event(self, run_id: str, kind: str, payload: dict[str, Any]) -> int:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            last = self.db.execute("SELECT seq, hash FROM events WHERE run_id=? ORDER BY seq DESC LIMIT 1",
                                   (run_id,)).fetchone()
            seq = (last["seq"] + 1) if last else 0
            prev = last["hash"] if last else "genesis"
            body = canonical({"run_id": run_id, "seq": seq, "kind": kind, "payload": payload, "prev": prev})
            h = hashlib.sha256(body.encode()).hexdigest()
            self.db.execute("INSERT INTO events VALUES(?,?,?,?,?,?,?)",
                            (run_id, seq, kind, canonical(payload), prev, h, time.time()))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return seq

    def events(self, run_id: str, kind: str | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM events WHERE run_id=?" + (" AND kind=?" if kind else "") + " ORDER BY seq"
        rows = self.db.execute(q, (run_id, kind) if kind else (run_id,)).fetchall()
        return [{"seq": r["seq"], "kind": r["kind"], "payload": json.loads(r["payload_json"]),
                 "created_at": r["created_at"]} for r in rows]

    def verify(self, run_id: str) -> dict[str, Any]:
        prev = "genesis"
        rows = self.db.execute("SELECT * FROM events WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
        for i, r in enumerate(rows):
            body = canonical({"run_id": run_id, "seq": r["seq"], "kind": r["kind"],
                              "payload": json.loads(r["payload_json"]), "prev": prev})
            if r["seq"] != i or r["prev_hash"] != prev or hashlib.sha256(body.encode()).hexdigest() != r["hash"]:
                return {"ok": False, "events": len(rows), "broken_at": r["seq"]}
            prev = r["hash"]
        return {"ok": True, "events": len(rows), "head": prev}

    # ------------------------------------------------------------------ versions
    def add_version(self, run_id: str, overlay: dict[str, Any], parent: int | None,
                    candidate_id: str | None) -> int:
        row = self.db.execute("SELECT MAX(version) AS v FROM versions WHERE run_id=?", (run_id,)).fetchone()
        v = 0 if row["v"] is None else row["v"] + 1
        self.db.execute("INSERT INTO versions VALUES(?,?,?,?,?,?,?)",
                        (run_id, v, parent, canonical(overlay), policy_hash(overlay), candidate_id, time.time()))
        return v

    def version(self, run_id: str, v: int) -> dict[str, Any]:
        r = self.db.execute("SELECT * FROM versions WHERE run_id=? AND version=?", (run_id, v)).fetchone()
        if r is None:
            raise KernelError(f"no version {v} in {run_id}")
        return {"version": r["version"], "parent": r["parent"], "overlay": json.loads(r["overlay_json"]),
                "policy_hash": r["policy_hash"], "candidate_id": r["candidate_id"]}

    def versions(self, run_id: str) -> list[dict[str, Any]]:
        return [self.version(run_id, r["version"]) for r in
                self.db.execute("SELECT version FROM versions WHERE run_id=? ORDER BY version", (run_id,))]

    def active_version(self, run_id: str) -> int:
        ev = [e for e in self.events(run_id) if e["kind"] in ("promote", "rollback", "activate")]
        if not ev:
            raise KernelError(f"meta run {run_id} has no active version")
        return int(ev[-1]["payload"]["version"])

    def activate(self, run_id: str, v: int, kind: str, detail: dict[str, Any]) -> None:
        self.version(run_id, v)  # must exist
        self.event(run_id, kind, {"version": v, **detail})

    # ------------------------------------------------------------------ candidates
    def put_candidate(self, run_id: str, cand: dict[str, Any], status: str, detail: dict[str, Any] | None = None) -> None:
        self.db.execute("INSERT INTO candidates VALUES(?,?,?,?,?,?) ON CONFLICT(run_id, candidate_id) DO UPDATE "
                        "SET status=excluded.status, detail_json=excluded.detail_json",
                        (run_id, cand["candidate_id"], cand["generation"], canonical(cand), status,
                         canonical(detail or {})))

    def candidates(self, run_id: str, generation: int | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM candidates WHERE run_id=?" + (" AND generation=?" if generation is not None else "")
        rows = self.db.execute(q + " ORDER BY generation, rowid",
                               (run_id, generation) if generation is not None else (run_id,)).fetchall()
        return [{**json.loads(r["json"]), "status": r["status"], "detail": json.loads(r["detail_json"])} for r in rows]

    # ------------------------------------------------------------------ evaluation cache
    def get(self, key: str) -> dict[str, Any] | None:
        r = self.db.execute("SELECT result_json FROM evaluations WHERE key=?", (key,)).fetchone()
        return json.loads(r["result_json"]) if r else None

    def put(self, key: str, result: dict[str, Any]) -> None:
        self.db.execute("INSERT OR IGNORE INTO evaluations VALUES(?,?)", (key, canonical(result)))

    # ------------------------------------------------------------------ ledger
    def charge(self, run_id: str, category: str, *, campaigns: int = 0, gpu_s: float = 0.0, tokens: float | None = 0.0,
               wall_s: float = 0.0, note: str = "") -> None:
        if category not in LEDGER_CATEGORIES:
            raise KernelError(f"unknown ledger category {category}")
        row = self.db.execute("SELECT MAX(seq) AS s FROM ledger WHERE run_id=?", (run_id,)).fetchone()
        seq = 0 if row["s"] is None else row["s"] + 1
        self.db.execute("INSERT INTO ledger VALUES(?,?,?,?,?,?,?,?,?)",
                        (run_id, seq, category, campaigns, gpu_s, tokens, wall_s, note, time.time()))

    def ledger(self, run_id: str) -> dict[str, dict[str, float | None]]:
        out: dict[str, dict[str, float | None]] = {}
        for r in self.db.execute("SELECT category, SUM(campaigns) c, SUM(gpu_s) g, SUM(tokens) t, "
                                 "SUM(tokens IS NULL) tn, SUM(wall_s) w FROM ledger WHERE run_id=? GROUP BY category",
                                 (run_id,)):
            out[r["category"]] = {"campaigns": r["c"], "gpu_s": r["g"], "tokens": None if r["tn"] else r["t"],
                                  "wall_s": r["w"]}
        return out

    def meta_spent(self, run_id: str, exclude: tuple[str, ...] = ("final",)) -> float:
        """Simulated GPU-s spent on meta work (the final test is evaluation of the result, not meta work)."""
        return sum(v["gpu_s"] or 0.0 for k, v in self.ledger(run_id).items() if k not in exclude)

    # ------------------------------------------------------------------ sealed final test, stop
    def open_final(self, run_id: str) -> None:
        if self.events(run_id, "final_opened"):
            raise KernelError("the final test set of this meta run was already opened (it is sealed after one use)")
        self.event(run_id, "final_opened", {})

    def request_stop(self, run_id: str, reason: str = "human") -> None:
        self.event(run_id, "stop_requested", {"reason": reason})

    def stop_requested(self, run_id: str) -> bool:
        return bool(self.events(run_id, "stop_requested"))
