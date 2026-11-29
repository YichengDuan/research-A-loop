"""M5.3 simulation study: does scoped, falsifiable memory improve later campaigns? (H5.1-H5.3)

Each world (one seed) has devices of five architectures, workloads of six families whose regime
(compute / memory / launch / transfer bound) depends on family and size, and twelve techniques with
regime-dependent effects, preconditions (compute capability, accuracy budget, triton), redundancy
with already-applied techniques, and a hidden per-architecture factor (so behaviour on an unseen
architecture is only partly predictable). A history of campaigns on three "old" architectures is
ingested through the real `MemoryStore`; then test campaigns run on old and new architectures with a
fixed budget of full measurements, using the real `retrieve` code for every memory policy.

Policies differ only in the memory they consult; the agent rule is the same: estimate each remaining
candidate's value (memory item if there is one, else a noisy prior), skip predicted failures, measure
the best; a recommended transfer probe costs `probe_cost` of a measurement and adds probe evidence.

This is a model built by us around the mechanisms the memory exploits (stated limits in the
pre-registration); it tests that the implementation uses that structure, not that real research has it.
"""

from __future__ import annotations

import math
import random
import statistics
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from researchloop.memory.extract import Observation
from researchloop.memory.retrieve import ABLATIONS, RetrievalConfig, Target, lookup, retrieve, select_for_context
from researchloop.memory.schema import Design, EvidenceRef, Scope, Verdict, stable_id
from researchloop.memory.store import MemoryStore

ARCHS = {"volta": "7.0", "turing": "7.5", "ampere": "8.6", "ada": "8.9", "hopper": "9.0"}
OLD, NEW = ["volta", "turing", "ampere"], ["ada", "hopper"]
FAMILIES = {  # family -> regime by size
    "gemm": {"small": "launch_bound", "large": "compute_bound"},
    "attention_fwd": {"small": "launch_bound", "large": "memory_bound"},
    "elementwise_chain": {"small": "launch_bound", "large": "memory_bound"},
    "conv": {"small": "memory_bound", "large": "compute_bound"},
    "reduction": {"small": "launch_bound", "large": "memory_bound"},
    "h2d_chain": {"small": "transfer_bound", "large": "transfer_bound"},
}
# technique -> (effect pct by regime, families (None = all), min cc, min tolerance, needs triton, slot, text)
TECH: dict[str, tuple[dict[str, float], set[str] | None, float, float, bool, str | None, str]] = {
    "tf32": ({"compute_bound": 45, "memory_bound": 3}, {"gemm", "conv", "attention_fwd"}, 8.0, 1e-3, False,
             "precision", "enable tf32 tensor core math for float32 matmul"),
    "fp16": ({"compute_bound": 55, "memory_bound": 28, "launch_bound": 2}, None, 7.0, 1e-3, False, "precision",
             "cast inputs and run the kernel in float16 half precision tensor core"),
    "bf16": ({"compute_bound": 50, "memory_bound": 26}, None, 8.0, 5e-3, False, "precision",
             "run the kernel in bfloat16 tensor core precision"),
    "fp16_accum": ({"compute_bound": 15}, {"gemm", "conv", "attention_fwd"}, 7.0, 1e-2, False, None,
                   "accumulate the matmul in fp16 for double rate tensor core"),
    "sdpa": ({"memory_bound": 60, "launch_bound": 55}, {"attention_fwd"}, 7.0, 0.0, False, "attn",
             "replace the per head loop with fused scaled dot product attention kernel"),
    "flash_attn_custom": ({"memory_bound": 65, "launch_bound": 20}, {"attention_fwd"}, 8.0, 0.0, True, "attn",
                          "custom triton flash attention kernel fused memory traffic"),
    "triton_gemm": ({"compute_bound": 8, "memory_bound": 4}, {"gemm", "conv", "attention_fwd"}, 7.5, 0.0, True,
                    None, "custom triton gemm kernel fused epilogue"),
    "cast_fusion": ({"memory_bound": 6, "launch_bound": 7}, None, 0.0, 0.0, False, None,
                    "fuse the standalone cast kernels into the gemm prologue memory traffic"),
    "fusion": ({"launch_bound": 50, "memory_bound": 12}, {"elementwise_chain", "reduction", "h2d_chain"}, 0.0, 0.0,
               False, None, "fuse the elementwise kernel chain into one kernel launch"),
    "cuda_graphs": ({"launch_bound": 35}, None, 7.0, 0.0, False, None, "capture the step in a cuda graph launch"),
    "pinned_memory": ({"transfer_bound": 30}, {"h2d_chain"}, 0.0, 0.0, False, None,
                      "pinned host memory for the host to device copy transfer"),
    "layout_opt": ({"memory_bound": 5}, None, 0.0, 0.0, False, None, "change the memory layout to avoid copies"),
}
MIN_EFFECT = 3.0
NOISE = 2.0


@dataclass
class Task:
    tid: str
    arch: str
    device: str
    family: str
    size: str
    tolerance: float
    triton: bool
    t: float
    regime_known: bool = False

    @property
    def regime(self) -> str:
        return FAMILIES[self.family][self.size]

    def scope(self, base: list[str], regime_known: bool) -> Scope:
        return Scope(device_name=self.device, device_arch=self.arch, compute_capability=ARCHS[self.arch],
                     device_uuid=f"uuid-{self.device}", workload_family=self.family,
                     workload_signature=f"{self.family}-{self.size}", regime=self.regime if regime_known else None,
                     dtype="float32", tolerance=self.tolerance, base_techniques=sorted(base),
                     env={"nvidia_driver": "615"})


@dataclass
class World:
    seed: int
    rng: random.Random
    arch_factor: dict[tuple[str, str], float] = field(default_factory=dict)
    prior_noise: dict[str, float] = field(default_factory=dict)

    def true_effect(self, tech: str, task: Task, base: list[str]) -> tuple[float, bool]:
        """(true effect pct, quality ok)."""
        eff_by, fams, cc, tol, trit, slot, _ = TECH[tech]
        if float(ARCHS[task.arch]) < cc or task.tolerance < tol or (trit and not task.triton):
            return -2.0, False  # precondition violated: build/accuracy failure
        if fams is not None and task.family not in fams:
            return 0.0, True
        e = eff_by.get(task.regime, -1.0) * self.arch_factor[(tech, task.arch)]
        if slot and any(TECH[b][5] == slot for b in base if b != tech):
            e *= 0.15  # redundant with an applied technique of the same slot
        if tech == "fp16_accum" and not ({"fp16", "bf16"} & set(base)):
            e = 0.0
        return e, True


def make_world(seed: int) -> World:
    rng = random.Random(seed)
    w = World(seed=seed, rng=rng)
    for t in TECH:
        for a in ARCHS:
            f = math.exp(rng.gauss(0, 0.35))
            if t in ("triton_gemm", "fp16_accum") and a in ("volta", "turing"):
                f *= -0.5  # these hurt on older archs
            if t == "fp16_accum" and a == "hopper":
                f *= rng.choice([1.0, -0.3])  # unpredictable on the new arch
            w.arch_factor[(t, a)] = f
        w.prior_noise[t] = rng.gauss(0, 15)
    return w


def make_task(w: World, i: int, archs: list[str], t: float) -> Task:
    r = w.rng
    arch = r.choice(archs)
    return Task(tid=f"s{w.seed}-t{i}", arch=arch, device=f"{arch}-{r.randint(1, 2)}", family=r.choice(list(FAMILIES)),
                size=r.choice(["small", "large"]), tolerance=r.choice([1e-4, 2e-3, 2e-3, 1e-2]),
                triton=r.random() < 0.7, t=t, regime_known=r.random() < 0.5)


def candidates(task: Task) -> list[str]:
    return [t for t, v in TECH.items() if v[1] is None or task.family in v[1]]


def prior(w: World, tech: str, task: Task) -> float:
    """The agent's own (noisy, scope-unaware) belief about a technique's gain."""
    best = max(TECH[tech][0].values())
    return 0.5 * best + w.prior_noise[tech] + w.rng.gauss(0, 5)


def measure(w: World, tech: str, task: Task, base: list[str], sd: float = NOISE) -> tuple[float, bool, bool]:
    e, ok = w.true_effect(tech, task, base)
    y = e + w.rng.gauss(0, sd)
    return y, ok, ok and y >= MIN_EFFECT


def history(w: World, store: MemoryStore, ns: str, n_tasks: int = 40, budget: int = 6) -> list[Observation]:
    obs = []
    for i in range(n_tasks):
        task = make_task(w, i, OLD, float(i))
        base: list[str] = []
        cands = sorted(candidates(task), key=lambda c: -prior(w, c, task))[:budget]
        known_regime = w.rng.random() < 0.3
        for k, c in enumerate(cands):
            y, ok, sup = measure(w, c, task, base)
            ev = EvidenceRef(evidence_id=stable_id("sim", task.tid, c), design=Design.PAIRED,
                             verdict=Verdict.SUPPORTED if sup else Verdict.REFUTED, run_id=task.tid,
                             experiment_ids=[f"{task.tid}-{c}"], effect_pct=y,
                             failed_constraints=[] if ok else ["max_rel_error"],
                             scope=task.scope(base, known_regime), created_at=task.t + k * 0.01)
            obs.append(Observation(evidence=ev, techniques=[c], workload_family=task.family, param_delta={c: True},
                                   llm_text=TECH[c][6], created_at=task.t))
            if sup:
                base.append(c)
    store.ingest(ns, obs)
    return obs


# ---------------------------------------------------------------------- policies
@dataclass
class Policy:
    name: str
    method: str = "structured"  # structured | success_only | full_history | bm25 | none | long_context
    cfg: RetrievalConfig = field(default_factory=RetrievalConfig)
    top_k: int | None = None  # equal-token-budget variants
    raw_records: int | None = None  # long_context: most recent raw records in context


def policies() -> list[Policy]:
    ps = [Policy("none", "none"), Policy("full_history", "full_history"), Policy("bm25", "bm25"),
          Policy("success_only", "success_only")]
    ps += [Policy(n, "structured", c) for n, c in ABLATIONS.items()]
    ps.append(Policy("no_verif_no_cx", "structured", RetrievalConfig(use_verification=False, use_counterexamples=False)))
    ps.append(Policy("structured_budget", "structured", RetrievalConfig(), top_k=10))
    ps.append(Policy("long_context", "long_context", raw_records=20))
    return ps


def _long_context_items(obs: list[Observation], n: int) -> dict[str, tuple[float, float]]:
    ctx = sorted(obs, key=lambda o: -o.created_at)[:n]
    by: dict[str, list[EvidenceRef]] = {}
    for o in ctx:
        by.setdefault(o.techniques[0], []).append(o.evidence)
    out = {}
    for t, evs in by.items():
        s = [e for e in evs if e.verdict == Verdict.SUPPORTED]
        p = (1 + len(s)) / (2 + len(evs))
        out[t] = (p, statistics.fmean([e.effect_pct for e in s]) if s else 0.0)
    return out


def campaign(w: World, pol: Policy, task: Task, records: list[tuple[Any, list[EvidenceRef]]],
             hist_obs: list[Observation], budget: float = 5.0, probe_cost: float = 0.25) -> dict[str, Any]:
    rng_state = w.rng.getstate()
    base: list[str] = []
    remaining = candidates(task)
    priors = {c: prior(w, c, task) for c in remaining}
    sig = f"{task.family}-{task.size}"
    hist_fail = {o.techniques[0] for o in hist_obs if o.evidence.scope.workload_signature == sig
                 and o.evidence.scope.device_arch == task.arch and o.evidence.verdict == Verdict.REFUTED}
    hist_fail_family = {o.techniques[0] for o in hist_obs if o.workload_family == task.family
                        and o.evidence.verdict == Verdict.REFUTED}
    probes: dict[str, list[EvidenceRef]] = {}
    spent, gain_log, repeats, misapply, skipped_good, probes_run, measured = 0.0, 0.0, 0, 0, 0, 0, []
    repeats_family = 0
    long_ctx = _long_context_items(hist_obs, pol.raw_records) if pol.method == "long_context" else {}
    while spent + 1.0 <= budget + 1e-9 and remaining:
        target = Target(scope=task.scope(base, regime_known=task.regime_known), capabilities={"triton": task.triton},
                        query_text=f"{task.family} {task.arch} {task.size} float32")
        recs = [(e, evs + probes.get(e.experience_id, [])) for e, evs in records]
        items = []
        if pol.method in ("structured", "success_only", "full_history", "bm25"):
            items = retrieve(recs, target, pol.cfg, method=pol.method)
            if pol.top_k:
                items = select_for_context(items, pol.top_k)
        est: dict[str, tuple[float, Any]] = {}
        for c in remaining:
            it = lookup(items, [c]) if items else None
            if pol.method == "long_context" and c in long_ctx:
                p, g = long_ctx[c]
                est[c] = (p * g - (1 - p) * 5.0, ("lc", p))
            elif it is not None and it.excluded:
                est[c] = (-1e9, it)
            elif it is not None:
                g = it.expected_gain_pct / it.p_applicable if it.p_applicable else 0.0
                est[c] = (it.p_applicable * g - (1 - it.p_applicable) * 5.0, it)
            else:
                est[c] = (0.5 * priors[c] - 2.5, None)
        order = sorted(remaining, key=lambda c: -est[c][0])
        c = order[0]
        val, it = est[c]
        if val < -1.0:  # every remaining candidate predicted to fail: memory-driven skips
            for x in order:
                e, ok = w.true_effect(x, task, base)
                if ok and e >= MIN_EFFECT and est[x][1] is not None:
                    skipped_good += 1
            break
        if (pol.method == "structured" and it is not None and getattr(it, "recommend_probe", False)
                and c not in probes and spent + probe_cost + 1.0 <= budget + 1e-9):
            y, ok, sup = measure(w, c, task, base, sd=3.0)
            spent += probe_cost
            probes_run += 1
            probes[it.experience_id] = [EvidenceRef(
                evidence_id=f"probe-{task.tid}-{c}", design=Design.PROBE,
                verdict=Verdict.SUPPORTED if sup else Verdict.REFUTED, run_id=task.tid,
                experiment_ids=[f"probe-{task.tid}-{c}"], effect_pct=y, scope=target.scope)]
            continue
        remaining.remove(c)
        y, ok, sup = measure(w, c, task, base)
        spent += 1.0
        measured.append(c)
        e_true, _ = w.true_effect(c, task, base)
        if not sup:
            if c in hist_fail:
                repeats += 1
            if c in hist_fail_family:
                repeats_family += 1
            p_mem = getattr(it, "p_applicable", None) if it is not None and not isinstance(it, tuple) else (
                it[1] if isinstance(it, tuple) else None)
            if p_mem is not None and p_mem >= 0.5:
                misapply += 1
        if sup:
            base.append(c)
            gain_log += -math.log(max(1e-3, 1 - min(e_true, 99.0) / 100.0)) if e_true > 0 else 0.0
    # skipped by an explicit memory exclusion although it would have helped
    for c in remaining:
        it = est.get(c, (0, None))[1] if remaining else None
        if it is not None and not isinstance(it, tuple) and getattr(it, "excluded", None):
            e, ok = w.true_effect(c, task, base)
            if ok and e >= MIN_EFFECT:
                skipped_good += 1
    w.rng.setstate(rng_state)
    return {"gain": gain_log, "repeat_failures": repeats, "repeat_failures_family": repeats_family,
            "misapply": misapply + skipped_good,
            "probes": probes_run, "measured": len(measured), "failures": sum(1 for _ in measured) - len(base)}


def run_world(seed: int, n_test: int = 6) -> dict[str, Any]:
    w = make_world(seed)
    with tempfile.TemporaryDirectory() as d:
        st = MemoryStore(Path(d) / "m.db")
        hist = history(w, st, "sim")
        records = st.readable("sim")
        st.close()
    tests = [make_task(w, 1000 + i, NEW if i % 2 else OLD, 1000.0 + i) for i in range(n_test)]
    out: dict[str, Any] = {"seed": seed, "tasks": [{"arch": t.arch, "new_arch": t.arch in NEW} for t in tests],
                           "policies": {}}
    for pol in policies():
        res = []
        for t in tests:
            res.append(campaign(w, pol, t, records, hist))
        out["policies"][pol.name] = res
    return out


def boot_ci(xs: list[float], n: int = 4000, seed: int = 7) -> tuple[float, float, float]:
    if not xs:
        return (float("nan"),) * 3  # type: ignore[return-value]
    r = random.Random(seed)
    m = statistics.fmean(xs)
    bs = sorted(statistics.fmean(r.choices(xs, k=len(xs))) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def per_world(worlds: list[dict[str, Any]], pol: str, metric: str, new_arch: bool | None = None) -> list[float]:
    out = []
    for wd in worlds:
        vals = [r[metric] for r, t in zip(wd["policies"][pol], wd["tasks"])
                if new_arch is None or t["new_arch"] == new_arch]
        out.append(statistics.fmean(vals) if vals else 0.0)
    return out


def diff(worlds, a, b, metric, new_arch=None):
    xa, xb = per_world(worlds, a, metric, new_arch), per_world(worlds, b, metric, new_arch)
    return boot_ci([x - y for x, y in zip(xa, xb)])


TESTS = [  # id, hypothesis, (a, b, metric, subset), rule
    ("S1a", "H5.1", ("structured", "bm25", "repeat_failures", None), "lt0"),
    ("S1b", "H5.1", ("structured", "full_history", "repeat_failures", None), "lt0"),
    ("S1c", "H5.1", ("structured", "none", "repeat_failures", None), "lt0"),
    ("S1d", "H5.1", ("structured", "bm25", "repeat_failures_family", None), "lt0"),
    ("S2a", "H5.2", ("structured", "no_verif_no_cx", "misapply", True), "lt0"),
    ("S2b", "H5.2", ("structured", "success_only", "misapply", True), "lt0"),
    ("S2c", "H5.2", ("structured", "full_history", "misapply", True), "lt0"),
    ("S3", "H5.3", ("structured_budget", "long_context", "gain", None), "gt0"),
    ("V1", "value", ("structured", "none", "gain", None), "gt0"),
    ("V2", "value", ("structured", "bm25", "gain", None), "gt0"),
    ("V3", "value", ("structured", "full_history", "gain", None), "gt0"),
    ("V4", "value", ("structured", "success_only", "gain", None), "gt0"),
    ("V5", "transfer", ("structured", "none", "gain", True), "gt0"),
    ("A1", "ablation", ("structured", "no_conditions", "gain", None), "gt0"),
    ("A2", "ablation", ("structured", "no_mechanism", "gain", None), "gt0"),
    ("A3", "ablation", ("structured", "no_counterexamples", "gain", None), "gt0"),
    ("A4", "ablation", ("structured", "no_verification", "gain", None), "gt0"),
    ("A5", "ablation", ("structured", "no_uncertainty", "gain", None), "gt0"),
]


def evaluate(worlds: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for tid, hyp, (a, b, metric, sub), rule in TESTS:
        m, lo, hi = diff(worlds, a, b, metric, sub)
        ok = hi < 0 if rule == "lt0" else lo > 0
        out[tid] = {"hypothesis": hyp, "a": a, "b": b, "metric": metric,
                    "subset": {None: "all", True: "new_arch", False: "old_arch"}[sub], "rule": rule,
                    "mean": m, "ci": [lo, hi], "pass": ok}
    means = {p: {m: statistics.fmean(per_world(worlds, p, m)) for m in ("gain", "repeat_failures",
                                                                         "repeat_failures_family", "misapply",
                                                                         "probes", "failures")}
             for p in worlds[0]["policies"]}
    return {"tests": out, "policy_means": means, "worlds": len(worlds)}


def format_summary(ev: dict[str, Any], label: str) -> str:
    lines = [f"# Phase 5 simulation ({label}, {ev['worlds']} worlds)", "",
             "| test | hypothesis | contrast | metric | subset | mean | 95% CI | pass |", "|---|---|---|---|---|---|---|---|"]
    for tid, t in ev["tests"].items():
        lines.append(f"| {tid} | {t['hypothesis']} | {t['a']} − {t['b']} | {t['metric']} | {t['subset']} | "
                     f"{t['mean']:+.3f} | [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] | {'pass' if t['pass'] else 'FAIL'} |")
    lines += ["", "| policy | gain (log) | repeat failures (same sig+arch) | repeat failures (family) | misapply | "
              "probes | failures |", "|---|---|---|---|---|---|---|"]
    for p, m in ev["policy_means"].items():
        lines.append(f"| {p} | {m['gain']:.3f} | {m['repeat_failures']:.2f} | {m['repeat_failures_family']:.2f} | "
                     f"{m['misapply']:.2f} | {m['probes']:.2f} | {m['failures']:.2f} |")
    return "\n".join(lines) + "\n"

