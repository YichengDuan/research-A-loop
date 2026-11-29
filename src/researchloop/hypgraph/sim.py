"""Synthetic worlds with known causal structure for the Phase 4 study (offline; no GPU, no LLM).

Three studies, one per hypothesis of the roadmap. Every world is generated from its seed alone, and
every strategy sees the same world and the same measurement noise stream (common random numbers),
so differences between strategies are paired.

A (H4.2, M4.1) discrimination. k competing explanations of a slowdown, one of them true (or, in
  10% of worlds, none of them: an unforeseen cause). Interventions declare per-hypothesis
  predictions; observations come from the true cause with model misspecification (bias, inflated
  noise). Strategies: active I/C (Phase 4), predicted gain, random, round robin (one hypothesis
  at a time), info-only (ablation: no cost), no catch-all (ablation), active + hardware prior.
B (H4.3, M4.2) combination. K optimizations with known main effects and pairwise interactions
  (redundant within a mechanism, occasional destructive conflicts and synergies, some quality
  conflicts). Strategies: blind merge of all positives, greedy sequential merge, and the
  interaction-aware graph strategy (2x2 factorials of the riskiest pairs, merge only what the
  estimates support, independent retest).
C (H4.1, M4.3) search. Mechanisms with hidden time shares, a pool of LLM-proposed candidates
  (biased towards no particular mechanism, with rephrased duplicates, harmful candidates and
  shared preconditions). Strategies: linear (proposal order), random, greedy, equal-budget
  hypothesis tree, MCTS over mechanisms, evolutionary search with blind crossover, the graph
  policy, and its ablations.
"""

from __future__ import annotations

import math
import random
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from researchloop.hypgraph import discriminate as D
from researchloop.hypgraph import interaction as X
from researchloop.hypgraph import search as S

# ============================================================================ helpers
def _rng(*parts: Any) -> random.Random:
    return random.Random(_seed(*parts))


def _seed(*parts: Any) -> int:
    import hashlib

    return int(hashlib.sha256(repr(("hg4",) + parts).encode()).hexdigest()[:12], 16)


def bootstrap_ci(diffs: list[float], n: int = 4000, seed: int = 7, conf: float = 0.95) -> tuple[float, float, float]:
    r = random.Random(seed)
    m = statistics.fmean(diffs)
    k = len(diffs)
    means = sorted(statistics.fmean(diffs[r.randrange(k)] for _ in range(k)) for _ in range(n))
    lo = means[int((1 - conf) / 2 * n)]
    hi = means[int((1 + conf) / 2 * n) - 1]
    return m, lo, hi


# ============================================================================ Study A: discrimination
@dataclass
class WorldA:
    hyps: list[str]
    truth: str  # one of hyps, or "outside"
    options: list[D.InterventionOption]
    obs_mean: dict[str, float]  # option -> true mean of the observation
    obs_sd: dict[str, float]
    hw_prior: dict[str, float]
    budget: float


def make_world_a(seed: int, budget: float = 4.0, p_outside: float = 0.1) -> WorldA:
    r = _rng("A", seed)
    k = r.choice([3, 4])
    hyps = [f"H{i + 1}" for i in range(k)]
    truth = "outside" if r.random() < p_outside else r.choice(hyps)
    opts: list[D.InterventionOption] = []
    for h in hyps:  # one targeted intervention per hypothesis
        big = r.uniform(15, 40)
        preds = {g: D.Pred(mean=big if g == h else r.uniform(-2, 4), sd=r.uniform(2, 5)) for g in hyps}
        opts.append(D.InterventionOption(option_id=f"target-{h}", cost=round(r.uniform(0.5, 1.5), 2), predictions=preds,
                                         targets=h))
    for j in range(r.choice([1, 2])):  # generic speed-ups: large predicted gain everywhere, no discrimination
        m = r.uniform(20, 35)
        opts.append(D.InterventionOption(option_id=f"generic-{j}", cost=round(r.uniform(0.3, 0.8), 2),
                                         predictions={g: D.Pred(mean=m + r.uniform(-2, 2), sd=r.uniform(3, 5))
                                                      for g in hyps}))
    vals = r.sample(range(0, 60, 12), k)  # a diagnostic that separates all hypotheses, expensive
    opts.append(D.InterventionOption(option_id="diagnostic", cost=round(r.uniform(1.5, 3.0), 2),
                                     predictions={g: D.Pred(mean=float(vals[i]), sd=r.uniform(2, 4))
                                                  for i, g in enumerate(hyps)}))
    vals2 = r.sample(range(0, 80, 15), k)  # informative but confounded (not isolable)
    opts.append(D.InterventionOption(option_id="confounded", cost=0.2, isolated=False, confounders=["clock boost"],
                                     predictions={g: D.Pred(mean=float(vals2[i]), sd=2.0) for i, g in enumerate(hyps)}))
    obs_mean, obs_sd = {}, {}
    for o in opts:
        if truth == "outside":
            obs_mean[o.option_id], obs_sd[o.option_id] = r.uniform(-3, 30), 4.0
        else:
            p = o.predictions[truth]
            obs_mean[o.option_id] = p.mean + r.gauss(0, 1.0)  # model misspecification
            obs_sd[o.option_id] = p.sd * r.uniform(1.0, 1.3)
    hw = {h: math.exp(r.gauss(1.2 if h == truth else 0.0, 0.8)) for h in hyps}
    z = sum(hw.values())
    return WorldA(hyps=hyps, truth=truth, options=opts, obs_mean=obs_mean, obs_sd=obs_sd,
                  hw_prior={h: v / z for h, v in hw.items()}, budget=budget)


A_STRATEGIES = {
    "active": dict(strategy="active"),
    "predicted_gain": dict(strategy="predicted_gain"),
    "random": dict(strategy="random"),
    "round_robin": dict(strategy="round_robin"),
    "info_only": dict(strategy="info_only"),
    "active_no_other": dict(strategy="active", p_other=0.0),
    "active_hw": dict(strategy="active", hw=True),
}


def run_a(world: WorldA, seed: int, strategy: str = "active", p_other: float = 0.1, hw: bool = False,
          support_at: float = 0.9) -> dict[str, Any]:
    prior = world.hw_prior if hw else {h: 1 / len(world.hyps) for h in world.hyps}
    d = D.Discriminator(prior, world.options, p_other=p_other, other_sd=20.0, eps=0.05, support_at=support_at)
    rr = random.Random(_seed("A-choice", seed, strategy))
    noise = {o.option_id: random.Random(_seed("A-noise", seed, o.option_id)).gauss(0, 1) for o in world.options}
    first_correct_cost = None
    while True:
        nxt, _ = d.next(strategy=strategy, budget_left=world.budget - d.spent, rng=rr)  # type: ignore[arg-type]
        if nxt is None:
            break
        y = world.obs_mean[nxt.option_id] + world.obs_sd[nxt.option_id] * noise[nxt.option_id]
        d.observe(nxt.option_id, y)
        c = d.conclusion()
        if first_correct_cost is None and c.status.get(world.truth) == "supported":
            first_correct_cost = d.spent
    c = d.conclusion(final=True)
    supported = [h for h, s in c.status.items() if s == "supported"]
    correct = world.truth in supported
    wrong = bool(supported) and not correct
    return {"truth": world.truth, "outside": world.truth == "outside", "correct": correct, "wrong": wrong,
            "inconclusive": not supported, "cost": d.spent, "experiments": len(d.done),
            "cost_to_correct": first_correct_cost if correct else world.budget,  # censored at the budget
            "leader": c.leader, "posterior_truth": c.posterior.get(world.truth)}


def study_a(seeds: list[int]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in A_STRATEGIES}
    for sd in seeds:
        w = make_world_a(sd)
        for name, kw in A_STRATEGIES.items():
            out[name].append(run_a(w, sd, **kw))
    return out


# ============================================================================ Study B: combination
@dataclass
class WorldB:
    u: list[float]  # main effects (log utility)
    mech: list[int]
    delta: dict[tuple[int, int], float]
    qconflict: dict[tuple[int, int], bool]
    declared: dict[tuple[int, int], bool]
    noise: float = 0.015
    drift: float = 0.01
    budget: float = 30.0

    def U(self, s: frozenset[int]) -> float | None:
        if any(self.qconflict.get((i, j)) for i in s for j in s if i < j):
            return None
        return sum(self.u[i] for i in s) + sum(self.delta.get((i, j), 0.0) for i in s for j in s if i < j)


def make_world_b(seed: int, K: int = 5) -> WorldB:
    r = _rng("B", seed)
    u = [r.uniform(0.02, 0.15) if r.random() > 0.2 else r.uniform(-0.05, 0.01) for _ in range(K)]
    mech = [r.randrange(3) for _ in range(K)]
    delta, qc, dec = {}, {}, {}
    for i in range(K):
        for j in range(i + 1, K):
            lo = min(u[i], u[j])
            same = mech[i] == mech[j]
            x = r.random()
            if same and x < 0.7 and lo > 0:
                delta[(i, j)] = -r.uniform(0.5, 1.0) * lo  # redundant: both relieve the same bottleneck
            elif x < 0.08:
                delta[(i, j)] = -r.uniform(1.0, 2.0) * max(abs(u[i]), abs(u[j]))  # destructive conflict
            elif not same and x < 0.2 and lo > 0:
                delta[(i, j)] = r.uniform(0.2, 0.5) * lo  # synergy
            if r.random() < 0.07:
                qc[(i, j)] = True
                dec[(i, j)] = r.random() < 0.5
    return WorldB(u=u, mech=mech, delta=delta, qconflict=qc, declared=dec)


class LabB:
    """Measurement service for study B: each run costs 1; blocks share a drift term."""

    def __init__(self, w: WorldB, seed: int, tag: str):
        self.w, self.r = w, random.Random(_seed("B-lab", seed, tag))
        self.spent = 0.0

    def block(self, sets: list[frozenset[int]]) -> list[tuple[float | None, bool]]:
        drift = self.r.gauss(0, self.w.drift)
        out = []
        for s in sets:
            self.spent += 1
            u = self.w.U(s)
            if u is None:
                out.append((None, False))
            else:
                out.append((u + drift + self.r.gauss(0, self.w.noise), True))
        return out


def _singles(lab: LabB, K: int, reps: int) -> dict[int, list[float]]:
    est: dict[int, list[float]] = {i: [] for i in range(K)}
    for _ in range(reps):
        for i in range(K):
            if lab.spent + 2 > lab.w.budget:
                return est
            (b, _), (c, ok) = lab.block([frozenset(), frozenset([i])])
            if b is not None and c is not None:
                est[i].append(c - b)
    return est


def _retest(lab: LabB, final: frozenset[int], best_single: frozenset[int]) -> frozenset[int]:
    """Independent retest of a merged version against the best single (and baseline)."""
    if len(final) <= 1 or lab.spent + 2 > lab.w.budget:
        return final
    (m, okm), (s, oks) = lab.block([final, best_single])
    if not okm or m is None or (s is not None and m < s):
        return best_single
    return final


def run_b(w: WorldB, seed: int, strategy: str, thr: float = 0.01) -> dict[str, Any]:
    K = len(w.u)
    lab = LabB(w, seed, strategy)
    single_true = {i: w.U(frozenset([i])) for i in range(K)}
    best_true_single = max([0.0] + [v for v in single_true.values() if v is not None])
    if strategy in ("blind_merge", "graph_no_interaction"):
        est = _singles(lab, K, reps=2)
        mean = {i: statistics.fmean(v) for i, v in est.items() if v}
        pos = [i for i, m in mean.items() if m > thr]
        if strategy == "graph_no_interaction":  # precheck removes declared quality conflicts
            pos = _drop_declared(pos, w, mean)
        best = frozenset([max(mean, key=mean.get)]) if mean and max(mean.values()) > thr else frozenset()
        final = _retest(lab, frozenset(pos), best)
    elif strategy == "greedy_sequential":
        est = _singles(lab, K, reps=1)
        mean = {i: statistics.fmean(v) for i, v in est.items() if v}
        order = sorted((i for i in mean if mean[i] > thr), key=lambda i: -mean[i])
        cur: frozenset[int] = frozenset()
        for i in order:
            if lab.spent + 2 > w.budget:
                break
            nxt = cur | {i}
            (a, oka), (b, okb) = lab.block([cur, nxt])
            if okb and b is not None and a is not None and b - a > thr:
                cur = nxt
        final = cur
    elif strategy in ("graph", "graph_no_mechanism", "graph_seq"):
        est = _singles(lab, K, reps=1)
        mean = {i: statistics.fmean(v) for i, v in est.items() if v}
        pos = _drop_declared([i for i, m in mean.items() if m > thr], w, mean)
        pairs = [(i, j) for a, i in enumerate(pos) for j in pos[a + 1:]]
        mech_aware = strategy == "graph"
        # riskiest first: shared mechanism (likely redundant), then the larger smaller-effect
        pairs.sort(key=lambda p: (-(w.mech[p[0]] == w.mech[p[1]]) if mech_aware else 0,
                                  -min(mean[p[0]], mean[p[1]])))
        deltas: dict[tuple[int, int], X.InteractionEstimate] = {}
        for (i, j) in pairs:
            if lab.spent + 8 + 2 > w.budget:
                break
            cells = []
            for blk in range(2):
                order = X.block_order(blk)
                sets = {"00": frozenset(), "10": frozenset([i]), "01": frozenset([j]), "11": frozenset([i, j])}
                res = lab.block([sets[c] for c in order])
                for c, (v, ok) in zip(order, res):
                    cells.append(X.Cell(cell=c, block=blk, value=math.exp(-v) if v is not None else None,
                                        quality_ok=ok))
            deltas[(i, j)] = X.estimate(str(i), str(j), cells, check=False)
        # main effects pooled over the single runs and every factorial block that measured them
        pooled = {i: list(est.get(i, [])) for i in pos}
        for (i, j), e in deltas.items():
            if e.main_a is not None:
                pooled[i] += [e.main_a] * max(1, e.usable_blocks)
                pooled[j] += [e.main_b] * max(1, e.usable_blocks)
        mean = {**mean, **{i: statistics.fmean(v) for i, v in pooled.items() if v}}
        best = frozenset([max(mean, key=mean.get)]) if mean and max(mean.values()) > thr else frozenset()
        if strategy == "graph_seq":
            final = _sequential_confirm(lab, pos, mean, deltas, w, thr)
        else:
            final = _choose_set(pos, mean, deltas, w, mech_aware)
            final = _retest(lab, final, best)
    else:
        raise ValueError(strategy)
    u_final = w.U(final)
    shipped_quality_failure = u_final is None
    uf = u_final if u_final is not None else -1.0
    return {"final": sorted(final), "u_final": uf, "gain_pct": (1 - math.exp(-uf)) * 100 if u_final is not None
            else None, "best_single_u": best_true_single, "degraded": uf < best_true_single - 0.005,
            "quality_failure": shipped_quality_failure, "spent": lab.spent,
            "oracle_u": _oracle(w)}


def _sequential_confirm(lab: LabB, pos: list[int], mean: dict[int, float],
                        deltas: dict[tuple[int, int], X.InteractionEstimate], w: WorldB, thr: float) -> frozenset[int]:
    """Build the combination one optimization at a time (measured against the current set), skipping
    additions the graph already predicts to be useless (measured antagonism/quality failure, or an
    untested same-mechanism pair whose prior marginal is below the threshold)."""
    cur: frozenset[int] = frozenset()
    for i in sorted(pos, key=lambda i: -mean[i]):
        marg, bad = mean[i], False
        for j in cur:
            e = deltas.get((min(i, j), max(i, j)))
            if e is not None:
                if e.verdict == "invalid":
                    bad = True
                marg += e.delta or 0.0
            elif w.mech[i] == w.mech[j]:
                marg -= 0.5 * min(mean[i], mean[j])
        if bad or marg <= thr or lab.spent + 2 > w.budget:
            continue
        nxt = cur | {i}
        (a, oka), (b, okb) = lab.block([cur, nxt])
        if okb and b is not None and a is not None and b - a > thr:
            cur = nxt
    return cur


def _drop_declared(pos: list[int], w: WorldB, mean: dict[int, float]) -> list[int]:
    keep = sorted(pos, key=lambda i: -mean[i])
    out: list[int] = []
    for i in keep:
        if not any(w.declared.get((min(i, j), max(i, j))) for j in out):
            out.append(i)
    return out


def _choose_set(pos: list[int], mean: dict[int, float], deltas: dict[tuple[int, int], X.InteractionEstimate],
                w: WorldB, mech_aware: bool) -> frozenset[int]:
    def pair_delta(i: int, j: int) -> float | None:
        e = deltas.get((min(i, j), max(i, j)))
        if e is not None:
            if e.verdict == "invalid":
                return None  # quality failure seen: never combine
            return e.delta if e.delta is not None else 0.0
        if mech_aware and w.mech[i] == w.mech[j]:
            return -0.5 * min(mean[i], mean[j])  # untested same-mechanism pair: assume partly redundant
        return 0.0

    best, best_u = frozenset(), 0.0
    n = len(pos)
    for mask in range(1, 1 << n):
        s = [pos[b] for b in range(n) if mask >> b & 1]
        u, ok = sum(mean[i] for i in s), True
        for a in range(len(s)):
            for b in range(a + 1, len(s)):
                d = pair_delta(s[a], s[b])
                if d is None:
                    ok = False
                    break
                u += d
            if not ok:
                break
        if ok and u > best_u:
            best, best_u = frozenset(s), u
    return best


def _oracle(w: WorldB) -> float:
    K = len(w.u)
    best = 0.0
    for mask in range(1, 1 << K):
        u = w.U(frozenset(b for b in range(K) if mask >> b & 1))
        if u is not None and u > best:
            best = u
    return best


B_STRATEGIES = ["blind_merge", "greedy_sequential", "graph", "graph_no_interaction", "graph_no_mechanism"]


def study_b(seeds: list[int]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in B_STRATEGIES}
    for sd in seeds:
        w = make_world_b(sd)
        for s in B_STRATEGIES:
            out[s].append(run_b(w, sd, s))
    return out


# ============================================================================ Study C: graph-driven search
MECHS = ["m0", "m1", "m2", "m3", "m4"]
CONDS = ["c0", "c1", "c2"]


@dataclass
class CandC:
    cid: str
    key: str
    mech: str
    keep: float  # true fraction of mechanism time that remains (> 1 = harmful)
    keep_pred: float
    requires: list[str]
    cond_ok: bool  # this candidate's own preconditions hold
    risk_fail: bool  # fails for an unrelated reason


@dataclass
class WorldC:
    shares: dict[str, float]
    pool: list[CandC]
    hw_shares: dict[str, float]
    budget: float = 15.0
    noise_pct: float = 1.5
    min_effect: float = 2.0
    measure_cost: float = 1.0
    precheck_cost: float = 0.2
    profile_cost: float = 0.3

    def latency(self, s: list[CandC]) -> float:
        t = dict(self.shares)
        for c in s:
            t[c.mech] *= c.keep
        return sum(t.values())

    def cur_shares(self, s: list[CandC]) -> dict[str, float]:
        t = dict(self.shares)
        for c in s:
            t[c.mech] *= c.keep
        z = sum(t.values())
        return {m: v / z for m, v in t.items()}


def make_world_c(seed: int, n: int = 40) -> WorldC:
    r = _rng("C", seed)
    g = [r.gammavariate(0.6, 1.0) for _ in MECHS]
    z = sum(g)
    shares = {m: v / z for m, v in zip(MECHS, g)}
    q = {c: r.uniform(0.1, 0.95) for c in CONDS}
    pool: list[CandC] = []
    for i in range(n):
        if pool and r.random() < 0.2:  # an LLM rephrasing of an earlier idea
            src = r.choice(pool)
            pool.append(CandC(cid=f"x{i}", key=src.key, mech=src.mech, keep=src.keep, keep_pred=src.keep_pred,
                              requires=src.requires, cond_ok=src.cond_ok, risk_fail=r.random() < 0.05))
            continue
        mech = r.choice(MECHS)
        keep = r.uniform(1.0, 1.3) if r.random() < 0.15 else r.uniform(0.2, 0.9)
        req = [r.choice(CONDS)] if r.random() < 0.4 else []
        pool.append(CandC(cid=f"x{i}", key=f"k{i}", mech=mech, keep=keep,
                          keep_pred=min(0.98, max(0.05, keep + r.gauss(0, 0.15))) if keep <= 1 else
                          min(0.98, max(0.05, r.uniform(0.4, 0.9))),
                          requires=req, cond_ok=all(r.random() < q[c] for c in req), risk_fail=r.random() < 0.05))
    hw = {m: shares[m] * math.exp(r.gauss(0, 0.5)) for m in MECHS}
    zh = sum(hw.values())
    return WorldC(shares=shares, pool=pool, hw_shares={m: v / zh for m, v in hw.items()})


class LabC:
    def __init__(self, w: WorldC, seed: int, tag: str):
        self.w = w
        self.r = random.Random(_seed("C-lab", seed, tag))
        self.spent = 0.0
        self.curve: list[tuple[float, float]] = [(0.0, 0.0)]  # (spent, true gain of accepted set)
        self.measured: list[str] = []

    def measure(self, s: list[CandC], c: CandC) -> float | None:
        self.spent += self.w.measure_cost
        self.measured.append(c.key)
        if not c.cond_ok or c.risk_fail:
            return None
        a, b = self.w.latency(s), self.w.latency(s + [c])
        return (a - b) / a * 100 + self.r.gauss(0, self.w.noise_pct)

    def measure_set(self, s: list[CandC]) -> float | None:
        """Evolutionary search: evaluate a whole set against the baseline."""
        self.spent += self.w.measure_cost
        if any(not c.cond_ok or c.risk_fail for c in s):
            return None
        return (1 - self.w.latency(s)) * 100 + self.r.gauss(0, self.w.noise_pct)

    def profile(self, s: list[CandC]) -> dict[str, float]:
        self.spent += self.w.profile_cost
        return {m: v * math.exp(self.r.gauss(0, 0.25)) for m, v in self.w.cur_shares(s).items()}

    def precheck(self, c: CandC) -> bool:
        self.spent += self.w.precheck_cost
        return c.cond_ok

    def mark(self, s: list[CandC]) -> None:
        self.curve.append((self.spent, (1 - self.w.latency(s)) * 100))


def _finish(w: WorldC, lab: LabC, S_: list[CandC], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    gain = (1 - w.latency(S_)) * 100
    keys = lab.measured
    rep = (len(keys) - len(set(keys))) / len(keys) if keys else 0.0

    def at(frac: float) -> float:
        lim = frac * w.budget + 1e-9
        v = 0.0
        for sp, g in lab.curve:
            if sp <= lim:
                v = g
        return v

    false_acc = 0
    cur: list[CandC] = []
    for c in S_:
        if w.latency(cur + [c]) > w.latency(cur):
            false_acc += 1
        cur.append(c)
    out = {"gain_pct": gain, "repeat_ratio": rep, "measurements": len(keys),
           "mechanisms_tried": len({c.mech for c in w.pool if c.key in set(keys)}),
           "false_accepts": false_acc, "curve": {f"{int(f * 100)}": at(f) for f in (0.25, 0.5, 0.75, 1.0)},
           "spent": lab.spent}
    out.update(extra or {})
    return out


def _accept_loop(w: WorldC, lab: LabC, order: Callable[[list[CandC], dict[str, Any]], CandC | None]) -> list[CandC]:
    S_: list[CandC] = []
    st: dict[str, Any] = {"tried": set(), "results": []}
    while lab.spent + w.measure_cost <= w.budget + 1e-9:
        c = order(S_, st)
        if c is None:
            break
        st["tried"].add(c.cid)
        g = lab.measure(S_, c)
        st["results"].append((c, g))
        if g is not None and g >= w.min_effect:
            S_.append(c)
        lab.mark(S_)
    return S_


def run_c(w: WorldC, seed: int, strategy: str) -> dict[str, Any]:
    lab = LabC(w, seed, strategy)
    pool = w.pool
    t0 = time.perf_counter()
    if strategy == "linear":
        it = iter(pool)
        S_ = _accept_loop(w, lab, lambda s, st: next(it, None))
        return _finish(w, lab, S_)
    if strategy == "random":
        order = list(pool)
        random.Random(_seed("C-rand", seed)).shuffle(order)
        it = iter(order)
        S_ = _accept_loop(w, lab, lambda s, st: next(it, None))
        return _finish(w, lab, S_)
    if strategy == "greedy":
        it = iter(sorted(pool, key=lambda c: (c.keep_pred, c.cid)))
        S_ = _accept_loop(w, lab, lambda s, st: next(it, None))
        return _finish(w, lab, S_)
    if strategy == "tree":
        return _finish(w, lab, _accept_loop(w, lab, _tree_order(pool)))
    if strategy == "mcts":
        return _finish(w, lab, _accept_loop(w, lab, _mcts_order(pool)))
    if strategy == "evolution":
        return _evolution(w, lab, seed)
    if strategy.startswith("graph"):
        res = _graph(w, lab, seed, strategy)
        res["policy_ms"] = (time.perf_counter() - t0) * 1000
        return res
    raise ValueError(strategy)


def _tree_order(pool: list[CandC]) -> Callable[[list[CandC], dict[str, Any]], CandC | None]:
    """Equal-budget hypothesis tree (Arbor-like): branches are mechanisms; refine the branch with the best
    result so far, backtrack after two non-accepted children in a row."""
    def order(s: list[CandC], st: dict[str, Any]) -> CandC | None:
        left = [c for c in pool if c.cid not in st["tried"]]
        if not left:
            return None
        best: dict[str, float] = {}
        fails: dict[str, int] = {}
        for c, g in st["results"]:
            best[c.mech] = max(best.get(c.mech, -1e9), g if g is not None else -1e9)
            fails[c.mech] = 0 if (g is not None and g >= 2.0) else fails.get(c.mech, 0) + 1
        open_ = sorted({c.mech for c in left}, key=lambda m: (fails.get(m, 0) >= 2, -best.get(m, 0.0), m))
        m = open_[0]
        return min((c for c in left if c.mech == m), key=lambda c: (c.keep_pred, c.cid))
    return order


def _mcts_order(pool: list[CandC], c_ucb: float = 1.0) -> Callable[[list[CandC], dict[str, Any]], CandC | None]:
    def order(s: list[CandC], st: dict[str, Any]) -> CandC | None:
        left = [c for c in pool if c.cid not in st["tried"]]
        if not left:
            return None
        n: dict[str, int] = {}
        rew: dict[str, float] = {}
        for c, g in st["results"]:
            n[c.mech] = n.get(c.mech, 0) + 1
            rew[c.mech] = rew.get(c.mech, 0.0) + max(0.0, g or 0.0) / 10.0
        tot = sum(n.values()) + 1
        arms = sorted({c.mech for c in left})
        def ucb(m: str) -> float:
            if m not in n:
                return 1e9
            return rew[m] / n[m] + c_ucb * math.sqrt(math.log(tot) / n[m])
        m = max(arms, key=lambda a: (ucb(a), a))
        return min((c for c in left if c.mech == m), key=lambda c: (c.keep_pred, c.cid))
    return order


def _evolution(w: WorldC, lab: LabC, seed: int) -> dict[str, Any]:
    """ShinkaEvolve-like: archive of evaluated sets; mutate (add an untried candidate) or crossover (union of two
    parents, merged blindly); keep the archive; final = best measured set."""
    r = random.Random(_seed("C-evo", seed))
    archive: list[tuple[float, list[CandC]]] = [(0.0, [])]
    used: set[str] = set()
    while lab.spent + w.measure_cost <= w.budget + 1e-9:
        par = max(r.sample(archive, min(3, len(archive))), key=lambda a: a[0])
        if len(archive) >= 3 and r.random() < 0.4:
            other = max(r.sample(archive, min(3, len(archive))), key=lambda a: a[0])
            child = list({c.cid: c for c in par[1] + other[1]}.values())
        else:
            left = [c for c in w.pool if c.cid not in used]
            if not left:
                break
            c = r.choice(left)
            used.add(c.cid)
            child = par[1] + [c]
        lab.measured.extend(c.key for c in child[-1:])
        f = lab.measure_set(child)
        if f is not None:
            archive.append((f, child))
        best = max(archive, key=lambda a: a[0])
        lab.mark(best[1])
    best = max(archive, key=lambda a: a[0])
    return _finish(w, lab, best[1])


GRAPH_VARIANTS = {
    "graph": {},
    "graph_no_mechanism": {"use_mechanism": False},
    "graph_no_info_gain": {"use_info_gain": False},
    "graph_no_interaction": {"use_interaction": False},
    "graph_no_conditions": {"use_conditions": False},
    "graph_no_dedup": {"dedup": False},
    "graph_no_hw_prior": {},
    "graph_ban": {"ban_on_shared_failure": True},
}


def _graph(w: WorldC, lab: LabC, seed: int, variant: str) -> dict[str, Any]:
    cfg = S.SearchConfig(min_effect_pct=w.min_effect, precheck_cost=w.precheck_cost, profile_cost=w.profile_cost,
                         **GRAPH_VARIANTS[variant])
    b = S.Beliefs.uniform(MECHS) if variant == "graph_no_hw_prior" else S.Beliefs.from_prior(w.hw_shares)
    cands = [S.SearchCandidate(cand_id=c.cid, key=c.key, mechanism=c.mech, keep=c.keep_pred, requires=c.requires,
                               cost=w.measure_cost, risk=0.05) for c in w.pool]
    by = {c.cid: c for c in w.pool}
    S_: list[CandC] = []
    tried: set[str] = set()
    decisions = 0
    banned_ok = 0
    while True:
        live = [c for c in cands if c.cand_id not in tried]
        act = S.select(live, b, cfg, budget_left=w.budget - lab.spent)
        decisions += 1
        if act is None:
            break
        if act["action"] == "profile":
            b = S.observe_profile(b, lab.profile(S_))
        elif act["action"] == "precheck":
            holds = lab.precheck(by[act["cand_id"]])
            b = S.observe_precheck(b, act["cand_id"], act["condition"], holds, cfg)
            if not holds:
                tried.add(act["cand_id"])  # its own precondition fails: skip it (recorded, not banned wholesale)
        else:
            c = by[act["cand_id"]]
            tried.add(c.cid)
            g = lab.measure(S_, c)
            failed = [r for r in c.requires] if (g is None and not c.cond_ok) else None
            acc = g is not None and g >= w.min_effect
            if acc:
                S_.append(c)
            sc = next(x for x in cands if x.cand_id == c.cid)
            b = S.observe_measure(b, sc, g, acc, cfg, failed_conditions=failed)
            if cfg.ban_on_shared_failure and failed:
                before = set(b.banned)
                b = S.apply_bans(cands, b)
                for cid in set(b.banned) - before:
                    if not cid.startswith("cond:") and cid not in tried and by[cid].cond_ok:
                        banned_ok += 1
        lab.mark(S_)
    pdom = b.p_dominant()
    lead = max(pdom, key=lambda m: pdom[m])
    cur = w.cur_shares(S_)
    true_lead = max(cur, key=lambda m: cur[m])
    claimed = pdom[lead] >= 0.9
    return _finish(w, lab, S_, {"false_prunes": banned_ok, "decisions": decisions, "profiles": b.profiles,
                                "claimed_dominant": claimed, "wrong_dominant": claimed and lead != true_lead})


C_STRATEGIES = ["linear", "random", "greedy", "tree", "mcts", "evolution", *GRAPH_VARIANTS]


def study_c(seeds: list[int], strategies: list[str] | None = None) -> dict[str, list[dict[str, Any]]]:
    strategies = strategies or C_STRATEGIES
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in strategies}
    for sd in seeds:
        w = make_world_c(sd)
        for s in strategies:
            out[s].append(run_c(w, sd, s))
    return out


# ============================================================================ summaries
def mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else float("nan")


def summarize_a(res: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, float]]:
    out = {}
    for s, rows in res.items():
        ins = [r for r in rows if not r["outside"]]
        outs = [r for r in rows if r["outside"]]
        out[s] = {"correct": mean([r["correct"] for r in ins]), "wrong": mean([r["wrong"] for r in rows]),
                  "wrong_outside": mean([r["wrong"] for r in outs]) if outs else float("nan"),
                  "inconclusive": mean([r["inconclusive"] for r in rows]),
                  "cost_to_correct": mean([r["cost_to_correct"] for r in ins]),
                  "experiments_when_correct": mean([r["experiments"] for r in ins if r["correct"]]),
                  "cost": mean([r["cost"] for r in rows])}
    return out


def summarize_b(res: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, float]]:
    return {s: {"u_final": mean([r["u_final"] for r in rows]),
                "gain_pct": mean([(1 - math.exp(-r["u_final"])) * 100 for r in rows]),
                "regret_vs_oracle": mean([r["oracle_u"] - r["u_final"] for r in rows]),
                "degraded": mean([r["degraded"] for r in rows]),
                "quality_failure": mean([r["quality_failure"] for r in rows]),
                "spent": mean([r["spent"] for r in rows])} for s, rows in res.items()}


def summarize_c(res: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, float]]:
    out = {}
    for s, rows in res.items():
        d = {"gain_pct": mean([r["gain_pct"] for r in rows]), "repeat_ratio": mean([r["repeat_ratio"] for r in rows]),
             "mechanisms_tried": mean([r["mechanisms_tried"] for r in rows]),
             "false_accepts": mean([r["false_accepts"] for r in rows]),
             "measurements": mean([r["measurements"] for r in rows])}
        for f in ("25", "50", "75", "100"):
            d[f"curve_{f}"] = mean([r["curve"][f] for r in rows])
        if rows and "false_prunes" in rows[0]:
            d["false_prunes"] = mean([r["false_prunes"] for r in rows])
            d["wrong_dominant"] = mean([r["wrong_dominant"] for r in rows])
            d["claimed_dominant"] = mean([r["claimed_dominant"] for r in rows])
            d["policy_ms"] = mean([r.get("policy_ms", 0.0) for r in rows])
            d["decisions"] = mean([r["decisions"] for r in rows])
        out[s] = d
    return out


def paired(res: dict[str, list[dict[str, Any]]], a: str, b: str, key: str | Callable[[dict[str, Any]], float],
           rows_filter: Callable[[dict[str, Any]], bool] | None = None) -> tuple[float, float, float]:
    f = key if callable(key) else (lambda r: float(r[key]))
    pairs = [(f(x), f(y)) for x, y in zip(res[a], res[b]) if rows_filter is None or rows_filter(x)]
    return bootstrap_ci([x - y for x, y in pairs])
