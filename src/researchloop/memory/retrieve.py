"""Experience retrieval and applicability (M5.2), plus the baselines it is compared against.

Structured retrieval, three stages:

1. hard conditions: preconditions the target decides (compute capability, accuracy budget, input
   dtype, available capabilities). A failed precondition excludes the experience; an undecided one is
   listed as unverified.
2. scope-weighted evidence: each measurement is weighted by how close its scope is to the target
   (workload, device, dtype, already-applied techniques, code/evaluator version, environment). The
   applicability is a Beta posterior over weighted support/refutation, so a refutation from a distant
   scope lowers it only a little (no universal bans) and one from the same scope a lot. Mechanism
   hypotheses vs the target's regime (when known) scale the expected gain. Score:

       score = P(applicable) * E[gain] - lambda * C_verify - mu * (1 - P) * risk

3. transfer probe: when P is uncertain, the closest evidence is from another scope and the experience
   has a declarative probe, the item recommends running it (the runtime does that, not memory).

Baselines (same item interface): none, full_history (all experiences, unweighted), bm25 (lexical
top-k, unweighted) and success_only (scope-weighted, supporting evidence only).
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict, Field

from researchloop.memory import tags
from researchloop.memory.schema import EvidenceRef, Experience, Kind, Scope, Status, Verdict


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: Scope
    capabilities: dict[str, bool] = Field(default_factory=dict)  # e.g. {"triton": True}
    query_text: str = ""  # for the lexical baseline: goal + workload + device

    def facts(self) -> dict[str, Any]:
        s = self.scope
        return {"compute_capability": s.compute_capability, "tolerance": s.tolerance, "dtype": s.dtype,
                "capabilities": self.capabilities}


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 6
    use_conditions: bool = True  # stage 1 + scope weights
    use_mechanism: bool = True
    use_counterexamples: bool = True
    use_verification: bool = True  # probe recommendations
    use_uncertainty: bool = True  # Beta posterior (else point estimate from weighted votes)
    lam: float = 0.5  # pct per unit of verification cost
    mu: float = 1.0
    probe_cost: float = 0.25  # relative to one full measurement
    probe_band: tuple[float, float] = (0.2, 0.85)
    measure_value_pct: float = 10.0  # opportunity value of one full measurement (probe VOI threshold)
    stale_weight: float = 0.6
    default_risk_pct: float = 5.0


@dataclass
class Item:
    experience_id: str
    claim: str
    status: str
    kind: str
    techniques: list[str]
    p_applicable: float | None
    expected_gain_pct: float | None
    score: float
    n_evidence: int
    nearest: dict[str, Any] = field(default_factory=dict)
    counterexamples: list[dict[str, Any]] = field(default_factory=list)
    unverified_preconditions: list[str] = field(default_factory=list)
    failed_preconditions: list[str] = field(default_factory=list)
    needs_retest: bool = False
    recommend_probe: bool = False
    probe: dict[str, Any] | None = None
    excluded: str | None = None

    def as_context(self) -> dict[str, Any]:
        d = {"experience_id": self.experience_id, "claim": self.claim, "status": self.status, "kind": self.kind,
             "techniques": self.techniques,
             "p_applicable_here": None if self.p_applicable is None else round(self.p_applicable, 3),
             "expected_gain_pct": None if self.expected_gain_pct is None else round(self.expected_gain_pct, 2),
             "evidence": self.n_evidence, "closest_evidence_scope_differs_in": self.nearest.get("differs", [])}
        if self.counterexamples:
            d["counterexamples"] = self.counterexamples[:3]
        if self.unverified_preconditions:
            d["unverified_preconditions"] = self.unverified_preconditions
        if self.needs_retest:
            d["needs_retest"] = "all supporting evidence was measured under another driver/python/code version"
        if self.recommend_probe:
            d["recommend_probe"] = self.probe
        return d


# ---------------------------------------------------------------------- scope similarity
def similarity(ev: Scope, tg: Scope, cfg: RetrievalConfig = RetrievalConfig()) -> tuple[float, list[str], bool]:
    """(weight in (0,1], differing dimensions, stale)."""
    w, diff = 1.0, []
    if ev.workload_signature and ev.workload_signature == tg.workload_signature:
        pass
    elif ev.workload_family and ev.workload_family == tg.workload_family:
        w *= 0.75
        diff.append("workload_signature")
    else:
        w *= 0.45 if (ev.regime and ev.regime == tg.regime) else 0.25
        diff.append("workload_family")
    if ev.device_uuid and ev.device_uuid == tg.device_uuid:
        pass
    elif ev.device_name and ev.device_name == tg.device_name:
        w *= 0.95
    elif ev.device_arch and ev.device_arch == tg.device_arch and ev.device_arch != "unknown":
        w *= 0.7
        diff.append("device")
    else:
        w *= 0.4 if (ev.device_arch is None or tg.device_arch in (None, "unknown")) else 0.35
        diff.append("device_arch")
    if ev.dtype and tg.dtype and ev.dtype != tg.dtype:
        w *= 0.8
        diff.append("dtype")
    a, b = set(ev.base_techniques), set(tg.base_techniques)
    if a or b:
        j = len(a & b) / len(a | b)
        w *= 0.4 + 0.6 * j
        if j < 1:
            diff.append("base_techniques")
    if ev.code_hash and tg.code_hash and ev.code_hash != tg.code_hash:
        w *= 0.9
        diff.append("code_hash")
    if ev.evaluator_version and tg.evaluator_version and ev.evaluator_version != tg.evaluator_version:
        w *= 0.6
        diff.append("evaluator_version")
    stale = any(ev.env.get(k) and tg.env.get(k) and ev.env[k] != tg.env[k] for k in ("nvidia_driver", "python", "torch"))
    if stale:
        w *= cfg.stale_weight
        diff.append("env")
    return w, diff, stale


def _gain(ev: EvidenceRef) -> float | None:
    return ev.effect_pct if ev.effect_pct is not None else None


# ---------------------------------------------------------------------- structured
def assess(e: Experience, evs: list[EvidenceRef], target: Target, cfg: RetrievalConfig = RetrievalConfig(),
           *, supporting_only: bool = False) -> Item:
    facts = target.facts()
    failed, unverified = [], []
    for pre in e.preconditions:
        ok = tags.check_precondition(pre, facts)
        if ok is False:
            failed.append(pre)
        elif ok is None:
            unverified.append(pre)
    dec = [x for x in evs if x.can_verify()[0] and x.verdict != Verdict.INCONCLUSIVE]
    if supporting_only:
        dec = [x for x in dec if x.verdict == Verdict.SUPPORTED]
    elif not cfg.use_counterexamples and dec:
        maj = Verdict.SUPPORTED if sum(x.verdict == Verdict.SUPPORTED for x in dec) * 2 >= len(dec) else Verdict.REFUTED
        dec = [x for x in dec if x.verdict == maj]
    weighted = []
    for x in dec:
        if cfg.use_conditions:
            w, diff, stale = similarity(x.scope, target.scope, cfg)
        else:
            w, diff, stale = 1.0, [], False
        weighted.append((w, diff, stale, x))
    ws = sum(w for w, _d, _s, x in weighted if x.verdict == Verdict.SUPPORTED)
    wr = sum(w for w, _d, _s, x in weighted if x.verdict == Verdict.REFUTED)
    if cfg.use_uncertainty:
        p = (1 + ws) / (2 + ws + wr)
    else:
        p = ws / (ws + wr) if ws + wr > 0 else 0.5
    sup = [(w, x) for w, _, _, x in weighted if x.verdict == Verdict.SUPPORTED and _gain(x) is not None]
    gain = (sum(w * _gain(x) for w, x in sup) / sum(w for w, _ in sup)) if sup else 0.0
    refs = [x for *_, x in weighted if x.verdict == Verdict.REFUTED]
    losses = [-_gain(x) for x in refs if _gain(x) is not None and _gain(x) < 0]
    risk = statistics.fmean(losses) if losses else cfg.default_risk_pct
    m = 1.0
    if cfg.use_mechanism and target.scope.regime:
        regs = {tags.MECHANISM_REGIME.get(mh.name) for mh in e.mechanism_hypotheses} - {None}
        if regs:
            m = 1.0 if target.scope.regime in regs else 0.5
    probe = e.verification.procedure
    nearest = max(weighted, key=lambda t: t[0]) if weighted else None
    c_verify = cfg.probe_cost if probe is not None else 1.0
    exp_gain = p * gain * m
    score = exp_gain - cfg.lam * c_verify - cfg.mu * (1 - p) * risk
    stale_sup = [st for _w, _d, st, x in weighted if x.verdict == Verdict.SUPPORTED]
    # myopic value of a (perfect) probe: without it the candidate is measured iff EV > 0; with it, only if it works
    ev_no = p * gain * m - (1 - p) * risk
    voi = (1 - p) * risk if ev_no > 0 else p * gain * m
    rec = bool(cfg.use_verification and cfg.use_uncertainty and probe is not None
               and cfg.probe_band[0] <= p <= cfg.probe_band[1] and nearest is not None and nearest[0] < 0.9
               and voi > cfg.probe_cost * cfg.measure_value_pct)
    cx = []
    for w, diff, _, x in sorted(weighted, key=lambda t: -t[0]):
        if (x.verdict == Verdict.REFUTED) == (p >= 0.5):
            cx.append({"evidence_id": x.evidence_id, "verdict": x.verdict.value, "effect_pct": x.effect_pct,
                       "weight": round(w, 3), "differs_in": diff, "device": x.scope.device_name,
                       "failed_constraints": x.failed_constraints})
    item = Item(experience_id=e.experience_id, claim=e.claim, status=e.status.value, kind=e.kind.value,
                techniques=e.techniques, p_applicable=p, expected_gain_pct=exp_gain, score=score,
                n_evidence=len(evs), nearest={"weight": nearest[0], "differs": nearest[1]} if nearest else {},
                counterexamples=cx if cfg.use_counterexamples else [], unverified_preconditions=unverified,
                failed_preconditions=failed,
                needs_retest=bool(stale_sup) and all(stale_sup),
                recommend_probe=rec, probe=(probe.model_dump() if rec and probe else None))
    if e.kind == Kind.VERIFIED_MECHANISM:  # context, not an intervention: never ranked among candidates
        item.expected_gain_pct, item.score, item.recommend_probe, item.probe = None, -1e6 + p, False, None
    if failed and cfg.use_conditions:
        item.excluded = "failed preconditions: " + ", ".join(failed)
        item.p_applicable, item.expected_gain_pct, item.score = 0.0, 0.0, -1e9
    return item


def retrieve(records: Iterable[tuple[Experience, list[EvidenceRef]]], target: Target,
             cfg: RetrievalConfig = RetrievalConfig(), *, method: str = "structured") -> list[Item]:
    """Ranked items (excluded ones last, flagged). `method`: structured | success_only | full_history | bm25 | none."""
    recs = [(e, evs) for e, evs in records if e.status != Status.RETRACTED]
    if method == "none":
        return []
    if method in ("structured", "success_only"):
        items = [assess(e, evs, target, cfg, supporting_only=(method == "success_only")) for e, evs in recs]
    elif method == "full_history":
        items = [_unweighted(e, evs) for e, evs in recs]
    elif method == "bm25":
        docs = [_doc(e) for e, _ in recs]
        scores = BM25(docs).scores(target.query_text)
        order = sorted(range(len(recs)), key=lambda i: -scores[i])[: cfg.top_k]
        items = [_unweighted(*recs[i]) for i in order]
        for it, i in zip(items, order):
            it.score = scores[i]
        return items
    else:
        raise ValueError(f"unknown retrieval method {method!r}")
    items.sort(key=lambda it: (it.excluded is not None, -it.score))
    return items


def select_for_context(items: list[Item], k: int) -> list[Item]:
    """k items for a bounded context: the best candidates AND the strongest warnings (lowest scores with
    evidence), so a budget cut never hides what is predicted to fail. Mechanism items are not counted."""
    cands = [i for i in items if i.kind != Kind.VERIFIED_MECHANISM.value and i.excluded is None]
    pos = [i for i in cands if i.score >= 0]
    neg = sorted((i for i in cands if i.score < 0 and i.n_evidence), key=lambda i: i.score)
    n_neg = min(len(neg), k // 2) if pos else min(len(neg), k)
    out = pos[: k - n_neg] + neg[:n_neg]
    if len(out) < k:
        out += [i for i in cands if i not in out][: k - len(out)]
    return out


def _unweighted(e: Experience, evs: list[EvidenceRef]) -> Item:
    dec = [x for x in evs if x.can_verify()[0] and x.verdict != Verdict.INCONCLUSIVE]
    ns = sum(x.verdict == Verdict.SUPPORTED for x in dec)
    p = (1 + ns) / (2 + len(dec))
    effs = [x.effect_pct for x in dec if x.verdict == Verdict.SUPPORTED and x.effect_pct is not None]
    g = statistics.fmean(effs) if effs else 0.0
    return Item(experience_id=e.experience_id, claim=e.claim, status=e.status.value, kind=e.kind.value,
                techniques=e.techniques, p_applicable=p, expected_gain_pct=p * g, score=p * g, n_evidence=len(evs))


def _doc(e: Experience) -> str:
    return " ".join([e.claim, " ".join(e.techniques), e.workload_family or "", " ".join(e.llm_text)])


_TOK = re.compile(r"[a-z0-9_]+")


class BM25:
    """Okapi BM25 over whitespace/underscore tokens (the auditable lexical baseline)."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.toks = [_TOK.findall(d.lower()) for d in docs]
        self.k1, self.b = k1, b
        self.avg = statistics.fmean(len(t) for t in self.toks) if self.toks else 0.0
        df: Counter[str] = Counter()
        for t in self.toks:
            df.update(set(t))
        n = len(self.toks)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query: str) -> list[float]:
        q = _TOK.findall(query.lower())
        out = []
        for t in self.toks:
            tf = Counter(t)
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf.get(w, 0.0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(t) / (self.avg or 1)))
            out.append(s)
        return out


def lookup(items: list[Item], techniques: list[str]) -> Item | None:
    """The retrieved item about exactly this technique set (None: memory says nothing about it)."""
    key = sorted(set(techniques))
    for it in items:
        if sorted(set(it.techniques)) == key and it.kind != Kind.VERIFIED_MECHANISM.value:
            return it
    return None


ABLATIONS: dict[str, RetrievalConfig] = {
    "structured": RetrievalConfig(),
    "no_conditions": RetrievalConfig(use_conditions=False),
    "no_mechanism": RetrievalConfig(use_mechanism=False),
    "no_counterexamples": RetrievalConfig(use_counterexamples=False),
    "no_verification": RetrievalConfig(use_verification=False),
    "no_uncertainty": RetrievalConfig(use_uncertainty=False),
}


def config_for(name: str) -> tuple[str, RetrievalConfig]:
    if name in ABLATIONS:
        return "structured", ABLATIONS[name]
    return name, RetrievalConfig()

