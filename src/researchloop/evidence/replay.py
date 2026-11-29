"""Offline replay of recorded evidence decisions.

Each DecisionTrace stores the full EvidenceState the policy saw. Replaying re-runs
propose/score/choose on that state with the same or a different policy/config and reports
where the choices differ. Same config => identical choices (determinism check); a different
config answers "what would this policy have done at the same decision points".
"""

from __future__ import annotations

import json
from typing import Any

from researchloop.evidence.actions import DecisionTrace, EvidenceState
from researchloop.evidence.config import EvidenceConfig
from researchloop.evidence.policy import build_policy
from researchloop.storage.sqlite import Store


def load_traces(store: Store, run_id: str, point: str | None = None) -> list[DecisionTrace]:
    q = "SELECT trace_json FROM decision_traces WHERE run_id=?"
    args: list[Any] = [run_id]
    if point:
        q += " AND point=?"
        args.append(point)
    q += " ORDER BY created_at, iteration_id, attempt, step"
    return [DecisionTrace.model_validate_json(r["trace_json"]) for r in store.all(q, *args)]


def replay(store: Store, run_id: str, cfg: EvidenceConfig, policy: str | None = None) -> dict[str, Any]:
    pol = build_policy(cfg, policy)
    rows = []
    for t in load_traces(store, run_id, "evidence"):
        state = EvidenceState.model_validate(t.state)
        cands = [pol.score(state, pol.feasibility(state, a)) for a in pol.propose_actions(state)]
        ch = pol.choose(state, cands)
        rows.append({"iteration_id": t.iteration_id, "attempt": t.attempt, "step": t.step,
                     "recorded_policy": t.policy, "recorded": t.chosen.label(), "replayed": ch.label(),
                     "agree": ch.label() == t.chosen.label(),
                     "replayed_scores": {a.label(): a.score for a in cands}})
    n = len(rows)
    return {"run_id": run_id, "policy": pol.name, "ablate": cfg.ablate, "decisions": n,
            "agreement": (sum(r["agree"] for r in rows) / n) if n else None, "rows": rows}


def format_replay(rep: dict[str, Any]) -> str:
    out = [f"replay of {rep['run_id']} with {rep['policy']} (ablate={rep['ablate']}): "
           f"{rep['decisions']} decision points, agreement "
           + ("n/a" if rep["agreement"] is None else f"{rep['agreement']:.0%}")]
    for r in rep["rows"]:
        mark = "=" if r["agree"] else "≠"
        out.append(f"  {r['iteration_id']} r{r['attempt']} step {r['step']}: recorded {r['recorded']:<18} "
                   f"{mark} replayed {r['replayed']}")
    return "\n".join(out)


__all__ = ["replay", "load_traces", "format_replay", "json"]
