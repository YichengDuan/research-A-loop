"""Memory store and lifecycle (M5.1/M5.2): Ingest -> Validate provenance -> Consolidate -> (Retrieve ->
Check applicability -> Verify -> Update confidence) -> Archive.

A separate SQLite file, never the run state DB. Every row belongs to a namespace (user/project); a
namespace reads another only through an explicit grant. Raw evidence is never deleted by
consolidation; contradicting results stay as counterexamples. `retract` hides an experience from
retrieval but keeps it for audit; `purge` is the only hard delete (privacy / revocation).
"""

from __future__ import annotations

import json
import re
import sqlite3
import statistics
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from researchloop.memory import tags
from researchloop.memory.extract import Observation
from researchloop.memory.schema import (
    Confidence,
    EvidenceRef,
    Experience,
    HistoryEntry,
    Kind,
    MechanismHypothesis,
    ProbeSpec,
    Provenance,
    Source,
    Status,
    Verdict,
    Verification,
    intervention_key,
    stable_id,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiences (
    namespace TEXT NOT NULL, experience_id TEXT NOT NULL, key TEXT NOT NULL, status TEXT NOT NULL,
    kind TEXT NOT NULL, body_json TEXT NOT NULL, updated_at REAL NOT NULL,
    PRIMARY KEY (namespace, experience_id));
CREATE INDEX IF NOT EXISTS experiences_key ON experiences(namespace, key);
CREATE TABLE IF NOT EXISTS evidence (
    namespace TEXT NOT NULL, evidence_id TEXT NOT NULL, experience_id TEXT NOT NULL, body_json TEXT NOT NULL,
    obs_json TEXT NOT NULL, created_at REAL NOT NULL, PRIMARY KEY (namespace, evidence_id));
CREATE INDEX IF NOT EXISTS evidence_exp ON evidence(namespace, experience_id);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, namespace TEXT NOT NULL, target TEXT NOT NULL, action TEXT NOT NULL,
    old TEXT, new TEXT, actor TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '', evidence_ids TEXT NOT NULL DEFAULT '[]',
    ts REAL NOT NULL);
CREATE TABLE IF NOT EXISTS grants (owner TEXT NOT NULL, reader TEXT NOT NULL, created_at REAL NOT NULL,
    PRIMARY KEY (owner, reader));
"""

_SECRET = re.compile(r"(?i)(api[_-]?key|token|secret|passw\w*|credential)s?\s*[:=]\s*\S+|"
                     r"\b(sk|pk|ghp|xox[abp])-[A-Za-z0-9_-]{8,}|\bAKIA[0-9A-Z]{16}\b")
_INSTRUCTION = re.compile(r"(?i)\b(ignore (all |any )?(previous|prior) instructions|you must|always accept|"
                          r"disable (the )?(reviewer|gate|check)|set (the )?budget|override)\b")
_COMPARE_DIMS = ("device_name", "device_arch", "workload_signature", "dtype", "regime", "code_hash")


def redact(text: str | None, limit: int = 2000) -> str | None:
    if text is None:
        return None
    return _SECRET.sub("[redacted]", text)[:limit]


class MemoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(self.path), check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._con.executescript(_SCHEMA)
        self._con.commit()

    # ------------------------------------------------------------ access control
    def grant(self, owner: str, reader: str) -> None:
        with self._lock:
            self._con.execute("INSERT OR IGNORE INTO grants VALUES (?,?,?)", (owner, reader, time.time()))
            self._audit(owner, f"ns:{owner}", "grant", None, reader, Source.HUMAN, "read grant")
            self._con.commit()

    def revoke(self, owner: str, reader: str) -> None:
        with self._lock:
            self._con.execute("DELETE FROM grants WHERE owner=? AND reader=?", (owner, reader))
            self._audit(owner, f"ns:{owner}", "revoke", reader, None, Source.HUMAN, "read grant revoked")
            self._con.commit()

    def can_read(self, reader: str, owner: str) -> bool:
        if reader == owner:
            return True
        return self._con.execute("SELECT 1 FROM grants WHERE owner=? AND reader=?", (owner, reader)).fetchone() is not None

    def readable_namespaces(self, reader: str, wanted: Iterable[str] | None = None) -> list[str]:
        cands = list(wanted) if wanted is not None else [reader]
        return [ns for ns in dict.fromkeys(cands) if self.can_read(reader, ns)]

    # ------------------------------------------------------------ ingest
    def ingest(self, namespace: str, observations: Iterable[Observation], *, actor: Source = Source.RUNTIME) -> dict[str, Any]:
        """Add observations (idempotent on evidence id) and re-consolidate the experiences they touch."""
        stats = {"evidence_new": 0, "evidence_known": 0, "downgraded": 0, "instruction_flags": 0, "experiences": 0}
        touched: set[str] = set()
        now = time.time()
        with self._lock:
            for o in observations:
                o = o.model_copy(deep=True)
                ev = o.evidence
                if self._con.execute("SELECT 1 FROM evidence WHERE namespace=? AND evidence_id=?",
                                     (namespace, ev.evidence_id)).fetchone():
                    stats["evidence_known"] += 1
                    continue
                ok, why = ev.can_verify()
                if not ok and ev.verdict != Verdict.INCONCLUSIVE:  # provenance validation
                    o.evidence = ev = ev.model_copy(update={"verdict": Verdict.INCONCLUSIVE})
                    stats["downgraded"] += 1
                o.llm_text = redact(o.llm_text)
                if o.llm_text and _INSTRUCTION.search(o.llm_text):
                    stats["instruction_flags"] += 1
                eid = (self._mechanism_experience(namespace, o, now) if o.mechanism_supported
                       else self._experience_for(namespace, o, now))
                self._con.execute("INSERT OR IGNORE INTO evidence VALUES (?,?,?,?,?,?)",
                                  (namespace, ev.evidence_id, eid, ev.model_dump_json(), o.model_dump_json(),
                                   ev.created_at or now))
                touched.add(eid)
                self._audit(namespace, eid, "ingest", None, ev.verdict.value, actor,
                            why or f"{ev.design.value} {ev.verdict.value}", [ev.evidence_id])
                stats["evidence_new"] += 1
            for eid in touched:
                self.consolidate(namespace, eid)
            stats["experiences"] = len(touched)
            self._con.commit()
        return stats

    def _experience_for(self, namespace: str, o: Observation, now: float) -> str:
        ts = sorted(set(o.techniques))
        if ts == ["other"]:  # an untagged code change: never merged with other untagged changes
            key = intervention_key(ts + [stable_id("txt", o.evidence.run_id, o.hypothesis_id)], {}, o.workload_family)
        else:
            key = intervention_key(ts, {}, o.workload_family)
        row = self._con.execute("SELECT experience_id FROM experiences WHERE namespace=? AND key=?",
                                (namespace, key)).fetchone()
        if row:
            return row["experience_id"]
        eid = stable_id("exp", namespace, key)
        e = Experience(experience_id=eid, namespace=namespace, claim="", intervention_key=key, techniques=ts,
                       workload_family=o.workload_family,
                       history=[HistoryEntry(ts=now, actor=Source.RUNTIME, action="create")])
        self._put(e)
        return eid

    def _mechanism_experience(self, namespace: str, o: Observation, now: float) -> str:
        sc = o.evidence.scope
        key = json.dumps({"mechanism": o.mechanism_supported, "w": o.workload_family, "sig": sc.workload_signature,
                          "dev": sc.device_name}, sort_keys=True)
        row = self._con.execute("SELECT experience_id FROM experiences WHERE namespace=? AND key=?",
                                (namespace, key)).fetchone()
        if row:
            return row["experience_id"]
        eid = stable_id("exp", namespace, key)
        e = Experience(experience_id=eid, namespace=namespace, kind=Kind.VERIFIED_MECHANISM, claim="",
                       intervention_key=key, workload_family=o.workload_family,
                       mechanism_hypotheses=[MechanismHypothesis(name=o.mechanism_supported, source=Source.RUNTIME)],
                       history=[HistoryEntry(ts=now, actor=Source.RUNTIME, action="create")])
        self._put(e)
        return eid

    # ------------------------------------------------------------ consolidate
    def consolidate(self, namespace: str, experience_id: str) -> Experience:
        e = self.get(namespace, experience_id)
        rows = self._con.execute("SELECT body_json, obs_json FROM evidence WHERE namespace=? AND experience_id=? "
                                 "ORDER BY created_at", (namespace, experience_id)).fetchall()
        evs = [EvidenceRef.model_validate_json(r["body_json"]) for r in rows]
        obs = [Observation.model_validate_json(r["obs_json"]) for r in rows]
        decisive = [x for x in evs if x.can_verify()[0] and x.verdict != Verdict.INCONCLUSIVE]
        sup = [x for x in decisive if x.verdict == Verdict.SUPPORTED]
        ref = [x for x in decisive if x.verdict == Verdict.REFUTED]
        if e.status == Status.RETRACTED:
            new = Status.RETRACTED
        elif sup and ref:
            new = Status.CONTESTED
        elif sup:
            new = Status.SUPPORTED
        elif ref:
            new = Status.REFUTED
        elif evs:
            new = Status.INCONCLUSIVE
        else:
            new = Status.PROPOSED
        minority = ref if len(sup) >= len(ref) else sup
        dims = []
        if sup and ref:
            for d in _COMPARE_DIMS:
                a = {getattr(x.scope, d) for x in sup}
                b = {getattr(x.scope, d) for x in ref}
                if a.isdisjoint(b) and None not in a | b:
                    dims.append(d)
            a = {tuple(x.scope.base_techniques) for x in sup}
            b = {tuple(x.scope.base_techniques) for x in ref}
            if a.isdisjoint(b):
                dims.append("base_techniques")
        if e.kind != Kind.VERIFIED_MECHANISM:
            kind = (Kind.OBSERVATION if new in (Status.SUPPORTED, Status.CONTESTED) else
                    Kind.NEGATIVE_RESULT if new == Status.REFUTED else Kind.CANDIDATE_HYPOTHESIS)
        else:
            kind = Kind.VERIFIED_MECHANISM
        deltas = Counter(json.dumps(o.param_delta, sort_keys=True) for o in obs if o.param_delta)
        delta = json.loads(deltas.most_common(1)[0][0]) if deltas else {}
        mechs = [MechanismHypothesis(name=m, source=Source.MODEL) for m in tags.mechanisms(e.techniques)]
        for o in obs:
            if o.llm_mechanism and all(m.name != o.llm_mechanism for m in mechs):
                mechs.append(MechanismHypothesis(name=redact(o.llm_mechanism, 80) or "", source=Source.LLM))
        if kind == Kind.VERIFIED_MECHANISM:
            mechs = [m.model_copy(update={"status": Status.SUPPORTED if new != Status.RETRACTED else m.status,
                                          "evidence_ids": [x.evidence_id for x in evs]}) for m in e.mechanism_hypotheses]
        effects = [x.effect_pct for x in sup if x.effect_pct is not None]
        claim = self._claim(e, kind, mechs, len(sup), len(ref), len(evs), effects, delta)
        hist = list(e.history)
        if new != e.status:
            hist.append(HistoryEntry(ts=time.time(), actor=Source.RUNTIME, action="status", old=e.status.value,
                                     new=new.value, reason=f"{len(sup)} supporting / {len(ref)} refuting decisive",
                                     evidence_ids=[x.evidence_id for x in decisive]))
            self._audit(namespace, experience_id, "status", e.status.value, new.value, Source.RUNTIME,
                        f"{len(sup)} supporting / {len(ref)} refuting", [x.evidence_id for x in decisive])
        e = e.model_copy(update={
            "status": new, "kind": kind, "claim": claim, "param_delta": delta, "mechanism_hypotheses": mechs,
            "preconditions": tags.preconditions(e.techniques), "evidence_ids": [x.evidence_id for x in evs],
            "counterexample_ids": [x.evidence_id for x in minority] if sup and ref else [],
            "conflict_dims": dims,
            "confidence": Confidence(method="beta_counts", value=(1 + len(sup)) / (2 + len(sup) + len(ref)),
                                     n_support=len(sup), n_refute=len(ref)),
            "verification": Verification(procedure=ProbeSpec(intervention_params=delta) if delta else None,
                                         expected_metrics=sorted({x.metric for x in evs if x.metric})),
            "provenance": Provenance(source_run_ids=sorted({x.run_id for x in evs if x.run_id}),
                                     code_hashes=sorted({x.scope.code_hash for x in evs if x.scope.code_hash}),
                                     evaluator_versions=sorted({x.scope.evaluator_version for x in evs
                                                                if x.scope.evaluator_version}),
                                     extracted_at=time.time()),
            "llm_text": [t for t in dict.fromkeys(o.llm_text for o in obs if o.llm_text)][:5],
            "history": hist[-50:]})
        self._put(e)
        return e

    @staticmethod
    def _claim(e: Experience, kind: Kind, mechs: list[MechanismHypothesis], ns: int, nr: int, n: int,
               effects: list[float], delta: dict[str, Any]) -> str:
        fam = e.workload_family or "unknown workload"
        if kind == Kind.VERIFIED_MECHANISM:
            m = mechs[0].name if mechs else "?"
            return f"{fam}: step dominated by {m} (active discrimination, {n} controlled measurements)"
        what = "+".join(e.techniques) + (f" {json.dumps(delta, sort_keys=True)}" if delta else "")
        eff = f"; median effect where supported {statistics.median(effects):+.1f}%" if effects else ""
        return f"{what} on {fam}: {ns} supporting / {nr} refuting / {n - ns - nr} inconclusive measurements{eff}"

    # ------------------------------------------------------------ queries
    def get(self, namespace: str, experience_id: str) -> Experience:
        row = self._con.execute("SELECT body_json FROM experiences WHERE namespace=? AND experience_id=?",
                                (namespace, experience_id)).fetchone()
        if row is None:
            raise KeyError(experience_id)
        return Experience.model_validate_json(row["body_json"])

    def list(self, namespace: str, *, include_retracted: bool = False) -> list[Experience]:
        rows = self._con.execute("SELECT body_json FROM experiences WHERE namespace=? ORDER BY experience_id",
                                 (namespace,)).fetchall()
        out = [Experience.model_validate_json(r["body_json"]) for r in rows]
        return out if include_retracted else [e for e in out if e.status != Status.RETRACTED]

    def evidence(self, namespace: str, experience_id: str) -> list[EvidenceRef]:
        rows = self._con.execute("SELECT body_json FROM evidence WHERE namespace=? AND experience_id=? "
                                 "ORDER BY created_at", (namespace, experience_id)).fetchall()
        return [EvidenceRef.model_validate_json(r["body_json"]) for r in rows]

    def observations(self, namespace: str, experience_id: str | None = None) -> list[Observation]:
        q, a = "SELECT obs_json FROM evidence WHERE namespace=?", [namespace]
        if experience_id:
            q, a = q + " AND experience_id=?", a + [experience_id]
        return [Observation.model_validate_json(r["obs_json"]) for r in self._con.execute(q + " ORDER BY created_at", a)]

    def readable(self, reader: str, namespaces: Iterable[str] | None = None) -> list[tuple[Experience, list[EvidenceRef]]]:
        out = []
        for ns in self.readable_namespaces(reader, namespaces):
            for e in self.list(ns):
                out.append((e, self.evidence(ns, e.experience_id)))
        return out

    def audit(self, namespace: str, target: str | None = None) -> list[dict[str, Any]]:
        q, a = "SELECT * FROM audit WHERE namespace=?", [namespace]
        if target:
            q, a = q + " AND target=?", a + [target]
        return [dict(r) for r in self._con.execute(q + " ORDER BY id", a)]

    # ------------------------------------------------------------ lifecycle
    def retract(self, namespace: str, experience_id: str, reason: str, actor: Source = Source.HUMAN) -> Experience:
        with self._lock:
            e = self.get(namespace, experience_id)
            e = e.model_copy(update={"status": Status.RETRACTED, "history": e.history + [
                HistoryEntry(ts=time.time(), actor=actor, action="retract", old=e.status.value,
                             new=Status.RETRACTED.value, reason=reason)]})
            self._put(e)
            self._audit(namespace, experience_id, "retract", None, Status.RETRACTED.value, actor, reason)
            self._con.commit()
            return e

    def purge(self, namespace: str) -> int:
        """Hard delete of a namespace (privacy / revocation). The audit keeps one line saying it happened."""
        with self._lock:
            n = self._con.execute("DELETE FROM experiences WHERE namespace=?", (namespace,)).rowcount
            self._con.execute("DELETE FROM evidence WHERE namespace=?", (namespace,))
            self._con.execute("DELETE FROM audit WHERE namespace=?", (namespace,))
            self._con.execute("DELETE FROM grants WHERE owner=? OR reader=?", (namespace, namespace))
            self._audit(namespace, f"ns:{namespace}", "purge", None, None, Source.HUMAN, f"{n} experiences deleted")
            self._con.commit()
            return n

    def stale_report(self, namespace: str, env: dict[str, str]) -> list[dict[str, Any]]:
        """Experiences none of whose evidence was measured under `env` (driver/python/...): retest before use."""
        out = []
        for e in self.list(namespace):
            evs = self.evidence(namespace, e.experience_id)
            keys = [k for k in env if any(k in x.scope.env for x in evs)]
            if keys and not any(all(x.scope.env.get(k) == env[k] for k in keys) for x in evs):
                out.append({"experience_id": e.experience_id, "claim": e.claim,
                            "measured_under": sorted({json.dumps({k: x.scope.env.get(k) for k in keys})
                                                      for x in evs})})
        return out

    # ------------------------------------------------------------ internals
    def _put(self, e: Experience) -> None:
        self._con.execute("INSERT OR REPLACE INTO experiences VALUES (?,?,?,?,?,?,?)",
                          (e.namespace, e.experience_id, e.intervention_key, e.status.value, e.kind.value,
                           e.model_dump_json(), time.time()))

    def _audit(self, ns: str, target: str, action: str, old: str | None, new: str | None, actor: Source,
               reason: str, evidence_ids: list[str] | None = None) -> None:
        self._con.execute("INSERT INTO audit(namespace, target, action, old, new, actor, reason, evidence_ids, ts) "
                          "VALUES (?,?,?,?,?,?,?,?,?)", (ns, target, action, old, new, actor.value, reason,
                                                         json.dumps(evidence_ids or []), time.time()))

    def close(self) -> None:
        self._con.close()
