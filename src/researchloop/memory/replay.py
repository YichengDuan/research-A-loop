"""M5.3 real-data replay: would memory built from EARLIER real runs have predicted later real outcomes?

Targets are the decisive iterations (supported / refuted) of the real agent runs, in time order. For
each target, memory contains only observations measured strictly earlier and in OTHER runs (cross-run
transfer; within-run reuse is Phase 4's job), ingested through the real store. Each method predicts
P(supported) for the target's intervention:

- structured / success_only / full_history / ablations: the item about exactly the target's technique
  set (abstain when memory has none);
- bm25: pure text retrieval: the target's own proposed-change text as the query, the top-1 experience
  (whatever it is about) gives the prediction.

Metrics on the targets each method covers, paired on the common subset: Brier score, false warnings
(supported targets predicted < 0.5: misapplication), warned repeats (refuted targets predicted < 0.5).
"""

from __future__ import annotations

import random
import statistics
import tempfile
from pathlib import Path
from typing import Any

from researchloop.memory.extract import Observation
from researchloop.memory.retrieve import ABLATIONS, BM25, RetrievalConfig, Target, _doc, lookup, retrieve
from researchloop.memory.schema import Verdict
from researchloop.memory.store import MemoryStore

METHODS = ["structured", "bm25", "full_history", "success_only", *[a for a in ABLATIONS if a != "structured"]]


def _predict(method: str, records: list, target: Target, techniques: list[str], text: str) -> float | None:
    if method == "bm25":
        if not records:
            return None
        sc = BM25([_doc(e) for e, _ in records]).scores(text)
        i = max(range(len(records)), key=lambda k: sc[k])
        if sc[i] <= 0:
            return None
        e, evs = records[i]
        dec = [x for x in evs if x.can_verify()[0] and x.verdict != Verdict.INCONCLUSIVE]
        return (1 + sum(x.verdict == Verdict.SUPPORTED for x in dec)) / (2 + len(dec))
    m, cfg = (method, RetrievalConfig()) if method not in ABLATIONS else ("structured", ABLATIONS[method])
    it = lookup(retrieve(records, target, cfg, method=m), techniques)
    if it is None:
        return None
    return 0.0 if it.excluded else it.p_applicable


def replay(run_obs: list[Observation], extra_obs: list[Observation] | None = None) -> list[dict[str, Any]]:
    extra = extra_obs or []
    targets = sorted((o for o in run_obs if o.evidence.verdict != Verdict.INCONCLUSIVE and o.techniques != ["other"]),
                     key=lambda o: o.created_at)
    rows = []
    for o in targets:
        hist = [x for x in run_obs + extra if x.created_at < o.created_at and x.evidence.run_id != o.evidence.run_id]
        with tempfile.TemporaryDirectory() as d:
            st = MemoryStore(Path(d) / "m.db")
            st.ingest("r", hist)
            records = st.readable("r")
            st.close()
        tg = Target(scope=o.evidence.scope, capabilities={"triton": True}, query_text=o.llm_text or "")
        row = {"evidence_id": o.evidence.evidence_id, "run_id": o.evidence.run_id, "techniques": o.techniques,
               "device": o.evidence.scope.device_name, "family": o.workload_family,
               "outcome": 1 if o.evidence.verdict == Verdict.SUPPORTED else 0, "history": len(hist), "p": {}}
        for m in METHODS:
            row["p"][m] = _predict(m, records, tg, o.techniques, o.llm_text or " ".join(o.techniques))
        rows.append(row)
    return rows


def _boot(xs: list[float], n: int = 4000, seed: int = 7) -> list[float]:
    if not xs:
        return [float("nan"), float("nan")]
    r = random.Random(seed)
    bs = sorted(statistics.fmean(r.choices(xs, k=len(xs))) for _ in range(n))
    return [bs[int(0.025 * n)], bs[int(0.975 * n) - 1]]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    per = {}
    for m in METHODS:
        cov = [r for r in rows if r["p"][m] is not None]
        sup = [r for r in cov if r["outcome"] == 1]
        ref = [r for r in cov if r["outcome"] == 0]
        per[m] = {"coverage": len(cov), "brier": statistics.fmean((r["p"][m] - r["outcome"]) ** 2 for r in cov)
                  if cov else None,
                  "false_warning_rate": (sum(r["p"][m] < 0.5 for r in sup) / len(sup)) if sup else None,
                  "warned_repeat_rate": (sum(r["p"][m] < 0.5 for r in ref) / len(ref)) if ref else None,
                  "n_supported": len(sup), "n_refuted": len(ref)}

    def paired(a: str, b: str, f) -> dict[str, Any]:
        common = [r for r in rows if r["p"][a] is not None and r["p"][b] is not None]
        d = [f(r, a) - f(r, b) for r in common]
        return {"n": len(common), "mean": statistics.fmean(d) if d else None, "ci": _boot(d)}

    brier = lambda r, m: (r["p"][m] - r["outcome"]) ** 2  # noqa: E731
    fw = lambda r, m: float(r["outcome"] == 1 and r["p"][m] < 0.5)  # noqa: E731
    cross = [r for r in rows if r["device"] and "3070" in r["device"] and r["outcome"] == 1
             and r["techniques"] in (["tf32"], ["fp16"]) and r["p"]["structured"] is not None]
    return {"targets": len(rows), "per_method": per,
            "R1_brier_structured_minus_bm25": paired("structured", "bm25", brier),
            "R2_brier_structured_minus_full_history": paired("structured", "full_history", brier),
            "R3_false_warning_structured_minus_full_history": paired("structured", "full_history", fw),
            "R4_warned_repeat_rate_structured": per["structured"]["warned_repeat_rate"],
            "R5_cross_device_3070Ti": [{"techniques": r["techniques"], "p": r["p"]["structured"]} for r in cross]}
