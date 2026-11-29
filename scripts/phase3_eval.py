"""Phase 3 evaluation (H3.1-H3.3, ablations, VRAM/OOM, decision study, diagnosis).

    uv run python scripts/phase3_eval.py --profiles docs/phase3/data/profiles-dev \
        --train docs/phase3/data/dev --test docs/phase3/data/test --out docs/phase3/results

All numbers are computed from measured probe records; nothing is simulated except the model's own
predictions. The pre-registered tests and thresholds are in docs/phase3/PREREGISTRATION.md.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from researchloop.evidence.stats import p_greater
from researchloop.hwmodel import workloads as W
from researchloop.hwmodel.model import HardwareModel, Options, records_from_probe
from researchloop.hwmodel.profile import DeviceProfile
from researchloop.hwmodel.schema import CalibrationRecord, Intervention

A = "GPU-4a0036d6-e688-1855-305d-d79937ae735c"
B = "GPU-50906442-4da9-44a7-4825-4f4f88288a00"
NAMES = {A: "A2000", B: "3070Ti"}
MIN_EFFECT = 3.0
BOOT = 2000


# ----------------------------------------------------------------------------- data
CONTENTION_RATIO = 1.25  # pre-registered: sentinel GEMM this much slower than at calibration -> excluded
EXCLUDED: list[dict[str, Any]] = []


def _cal_sentinels() -> dict[str, float]:
    out = {}
    for f in sorted(PROFILES.glob("*.profile.json")):
        p = DeviceProfile.model_validate_json(f.read_text())
        if p.sentinel and p.sentinel.get("gemm_s"):
            out[p.uuid] = p.sentinel["gemm_s"]
    return out


PROFILES = Path("docs/phase3/data/profiles-dev")


def load_records(d: Path) -> tuple[list[CalibrationRecord], list[dict[str, Any]]]:
    recs, fails = [], []
    cal = _cal_sentinels()
    for f in sorted(d.glob("*.json")):
        doc = json.loads(f.read_text())
        if "probe" not in doc:
            continue
        pr = doc["probe"]
        uu = pr.get("gpu_uuids") or []
        for r in records_from_probe(pr, uu[0], source=f.name):
            s, c = (r.sentinel or {}).get("gemm_s"), cal.get(r.device_uuid)
            if s and c and s / c > CONTENTION_RATIO:
                EXCLUDED.append({"workload": r.workload, "device": r.device_uuid, "sentinel_ratio": s / c})
                continue
            recs.append(r)
        free = (pr.get("device") or {}).get("free_memory_mb_at_start")
        for r in pr["records"]:
            if not r.get("ok"):
                fails.append({"workload": r["workload"], "device": uu[0], "devices": uu, "oom": r.get("oom"),
                              "error": r.get("error"), "free_mb": free})
            else:
                r["_free_mb"] = free
    return recs, fails


def free_mb_of(d: Path) -> dict[str, float]:
    out = {}
    for f in sorted(d.glob("single-*.json")):
        pr = json.loads(f.read_text())["probe"]
        out[pr["gpu_uuids"][0]] = pr["device"]["free_memory_mb_at_start"]
    return out


def make_model(profiles: Path, train: list[CalibrationRecord], **opt: Any) -> HardwareModel:
    m = HardwareModel(options=Options(**opt))
    for f in sorted(profiles.glob("*.profile.json")):
        m.add_profile(DeviceProfile.model_validate_json(f.read_text()))
    if train:
        m.calibrate(train)
    return m


def key_dev(r: CalibrationRecord) -> str:
    return "+".join(NAMES.get(u, u[-4:]) for u in (r.device_uuids or [r.device_uuid]))


# ----------------------------------------------------------------------------- statistics
def boot_ci(vals: list[float], seed: int = 0) -> tuple[float, float, float]:
    rnd = random.Random(seed)
    n = len(vals)
    if n == 0:
        return (float("nan"),) * 3
    means = sorted(statistics.mean(rnd.choices(vals, k=n)) for _ in range(BOOT))
    return statistics.mean(vals), means[int(0.025 * BOOT)], means[int(0.975 * BOOT) - 1]


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None

    def ranks(v: list[float]) -> list[float]:
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(o):
            r[i] = k
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = 1.96
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


# ----------------------------------------------------------------------------- latency evaluation
def evaluate_latency(m: HardwareModel, test: list[CalibrationRecord]) -> list[dict[str, Any]]:
    rows = []
    for r in test:
        uu = r.device_uuids or [r.device_uuid]
        pt = m.point(r.workload, uu)
        bl = pt["sim"].baselines
        rows.append({"family": W.family(r.workload), "kind": r.workload["kind"], "device": key_dev(r),
                     "workload": r.workload, "measured": r.measured_s, "pred": pt["T"], "lo": pt["lo"], "hi": pt["hi"],
                     "ood": pt["res"]["ood"], "schedule": pt["sim"].makespan, "sum": bl["sum"], "dag": bl["dag"],
                     "roofline": bl["roofline"], "vram_pred": pt["vram"]["peak_mb"],
                     "vram_upper": pt["vram"]["upper_mb"], "vram_meas": r.measured_vram_mb,
                     "bottleneck": pt["sim"].bottleneck()})
    return rows


def ape(pred: float, meas: float) -> float:
    return abs(pred / meas - 1.0)


def summarize_latency(rows: list[dict[str, Any]], keys=("pred", "schedule", "sum", "dag", "roofline")) -> dict:
    out = {}
    for k in keys:
        e = [ape(r[k], r["measured"]) for r in rows]
        out[k] = {"MAPE": statistics.mean(e) if e else None, "MdAPE": statistics.median(e) if e else None, "n": len(e)}
    return out


def paired_diff(rows: list[dict[str, Any]], a: str, b: str, seed: int = 0) -> tuple[float, float, float]:
    d = [ape(r[a], r["measured"]) - ape(r[b], r["measured"]) for r in rows]
    return boot_ci(d, seed)


def coverage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def cov(sub: list[dict[str, Any]]) -> dict[str, Any]:
        k = sum(r["lo"] <= r["measured"] <= r["hi"] for r in sub)
        w = [math.log(r["hi"] / r["lo"]) for r in sub if r["lo"] > 0]
        return {"n": len(sub), "coverage": k / len(sub) if sub else None, "wilson": wilson(k, len(sub)),
                "mean_log_width": statistics.mean(w) if w else None}
    return {"all": cov(rows), "in_dist": cov([r for r in rows if not r["ood"]]),
            "ood": cov([r for r in rows if r["ood"]])}


def rank_corr(rows: list[dict[str, Any]]) -> float | None:
    vals = []
    for _, g in itertools.groupby(sorted(rows, key=lambda r: (r["family"], r["device"])),
                                  key=lambda r: (r["family"], r["device"])):
        g = list(g)
        s = spearman([r["pred"] for r in g], [r["measured"] for r in g])
        if s is not None:
            vals.append(s)
    return statistics.mean(vals) if vals else None


# ----------------------------------------------------------------------------- decision study (H3.2)
SHAPE_KEYS = {"gemm": ("m", "k", "n"), "linear_cast": ("m", "k", "n"), "elementwise": ("n", "layers"),
              "mlp": ("tokens", "d", "layers"), "transformer_block": ("batch", "seq", "d", "heads"),
              "offload_mlp": ("tokens", "d", "layers"), "dual_gpu_mlp": ("tokens", "d", "layers")}
INTERVENED = {"gemm": ("dtype", "tf32"), "linear_cast": ("dtype", "tf32"), "elementwise": ("dtype",),
              "mlp": ("dtype",), "transformer_block": ("dtype", "attn"), "offload_mlp": ("mode", "pinned"),
              "dual_gpu_mlp": ("split", "microbatches")}


def shape_of(w: dict[str, Any]) -> tuple:
    return tuple(w.get(k) for k in SHAPE_KEYS[w["kind"]])


def candidates(test: list[CalibrationRecord]) -> list[dict[str, Any]]:
    """Ordered (baseline, candidate) pairs at one shape and device that differ only in intervened params."""
    groups: dict[tuple, list[CalibrationRecord]] = defaultdict(list)
    for r in test:
        k = r.workload["kind"]
        if k not in SHAPE_KEYS:
            continue
        rest = tuple(sorted((a, str(v)) for a, v in r.workload.items() if a not in INTERVENED[k]))
        groups[(key_dev(r), rest)].append(r)
    out = []
    for (dev, _), g in groups.items():
        for b, c in itertools.permutations(g, 2):
            out.append({"device": dev, "base": b, "cand": c, "kind": b.workload["kind"], "shape": shape_of(b.workload),
                        "effect": (b.measured_s - c.measured_s) / b.measured_s * 100.0})
    return out


def decision_study(m: HardwareModel, test: list[CalibrationRecord], *, repeats: int = 18,
                   proc_overhead_s: float = 3.0, prune_p: float = 0.10) -> dict[str, Any]:
    cands = candidates(test)
    smallest: dict[tuple, tuple] = {}
    for c in cands:
        k = (c["device"], c["kind"])
        if k not in smallest or _size(c["shape"]) < _size(smallest[k]):
            smallest[k] = c["shape"]
    low_of: dict[tuple, dict[str, Any]] = {}
    for c in cands:
        if c["shape"] == smallest[(c["device"], c["kind"])]:
            low_of[(c["device"], c["kind"], _iv(c))] = c
    full = [c for c in cands if c["shape"] != smallest[(c["device"], c["kind"])]]

    def cost(c: dict[str, Any]) -> float:  # one paired measurement: 2 processes, warmup + repeats each
        return 2 * proc_overhead_s + repeats * (c["base"].measured_s + c["cand"].measured_s)

    per = []
    for c in full:
        bu = c["base"].device_uuids or [c["base"].device_uuid]
        changes = {k: v for k, v in c["cand"].workload.items() if c["base"].workload.get(k) != v}
        drop = {k: None for k in c["base"].workload if k not in c["cand"].workload}
        p = m.predict(c["base"].workload, Intervention(name="iv", changes={**changes, **drop}), bu,
                      min_effect_pct=MIN_EFFECT)
        pt_b, pt_c = m.point(c["base"].workload, bu), m.point(c["cand"].workload, c["cand"].device_uuids or bu)
        roof = (pt_b["sim"].baselines["roofline"] - pt_c["sim"].baselines["roofline"]) / \
            pt_b["sim"].baselines["roofline"] * 100
        low = low_of.get((c["device"], c["kind"], _iv(c)))
        pim = p_greater(p.effect_pct, max(p.effect_sd_pct, 1e-6), MIN_EFFECT, 2 * m.residual.an)
        per.append({"device": c["device"], "kind": c["kind"], "true": c["effect"], "pred": p.effect_pct,
                    "pred_lo": p.effect_interval.low, "pred_hi": p.effect_interval.high, "sd": p.effect_sd_pct,
                    "p_improve": pim, "ood": p.out_of_distribution, "roofline": roof,
                    "low": low["effect"] if low else None, "cost": cost(c), "low_cost": cost(low) if low else None,
                    "base": c["base"].workload, "cand": c["cand"].workload})
    winners = [x for x in per if x["true"] >= MIN_EFFECT]

    def run(policy: str) -> dict[str, Any]:
        gpu = 0.0
        measured, pruned = [], []
        for x in per:
            if policy == "measure_all":
                go = True
            elif policy == "low_screen":
                go = x["low"] is None or x["low"] >= MIN_EFFECT
                gpu += x["low_cost"] or 0.0
            elif policy == "roofline":
                go = x["roofline"] >= MIN_EFFECT
            elif policy == "world_model":
                go = x["ood"] or x["p_improve"] >= prune_p
            elif policy == "world_model_point":  # ablation: no uncertainty (prune on the point estimate)
                go = x["pred"] >= MIN_EFFECT
            else:
                raise ValueError(policy)
            if go:
                gpu += x["cost"]
                measured.append(x)
            else:
                pruned.append(x)
        wasted = [x for x in measured if x["true"] < MIN_EFFECT]
        false_rej = [x for x in pruned if x["true"] >= MIN_EFFECT]
        return {"measured": len(measured), "pruned": len(pruned), "wasted_full": len(wasted),
                "false_rejections": len(false_rej), "winners": len(winners),
                "false_rejection_rate": len(false_rej) / len(winners) if winners else None,
                "winners_found": len(winners) - len(false_rej), "gpu_s": gpu,
                "false_rejected": [(x["base"], x["cand"], round(x["true"], 1)) for x in false_rej]}

    pols = ["measure_all", "low_screen", "roofline", "world_model", "world_model_point"]
    res = {p: run(p) for p in pols}
    ok_eff = [x for x in per if not x["ood"]]
    eff_cov = sum(x["pred_lo"] <= x["true"] <= x["pred_hi"] for x in ok_eff)
    return {"n_candidates": len(per), "n_winners": len(winners), "policies": res,
            "effect_MAE_pct": statistics.mean(abs(x["pred"] - x["true"]) for x in per) if per else None,
            "effect_MAE_roofline_pct": statistics.mean(abs(x["roofline"] - x["true"]) for x in per) if per else None,
            "effect_MAE_low_pct": statistics.mean(abs(x["low"] - x["true"]) for x in per if x["low"] is not None),
            "effect_interval_coverage_in_dist": (eff_cov / len(ok_eff)) if ok_eff else None,
            "effect_rank_corr": spearman([x["pred"] for x in per], [x["true"] for x in per]),
            "per_candidate": per}


def _size(shape: tuple) -> float:
    return math.prod(v for v in shape if isinstance(v, (int, float))) or 0.0


def _iv(c: dict[str, Any]) -> tuple:
    k = c["kind"]
    return tuple((a, str(c["base"].workload.get(a)), str(c["cand"].workload.get(a))) for a in INTERVENED[k])


# ----------------------------------------------------------------------------- VRAM / OOM
def vram_eval(rows: list[dict[str, Any]], fails: list[dict[str, Any]], m: HardwareModel) -> dict[str, Any]:
    single = [r for r in rows if r["kind"] != "dual_gpu_mlp" and r["vram_meas"] is not None]
    err = [abs(r["vram_pred"] - r["vram_meas"]) for r in single]
    rel = [abs(r["vram_pred"] - r["vram_meas"]) / max(r["vram_meas"], 1.0) for r in single if r["vram_meas"] > 50]
    under = sum(r["vram_upper"] < r["vram_meas"] for r in single)
    ooms = [f for f in fails if f.get("oom") and f["workload"]["kind"] != "dual_gpu_mlp"]
    caught = 0
    for f in ooms:
        pt = m.point(f["workload"], [f["device"]])
        caught += pt["vram"]["upper_mb"] > (f.get("free_mb") or 0)
    false_alarm = sum(r["vram_upper"] > (r["_free"] or 1e18) for r in single)
    return {"n": len(single), "MAE_mb": statistics.mean(err) if err else None,
            "median_rel_err_over_50mb": statistics.median(rel) if rel else None,
            "upper_bound_violations": under, "oom_cases": len(ooms), "oom_predicted": caught,
            "oom_missed": len(ooms) - caught, "false_oom_alarms": false_alarm}


# ----------------------------------------------------------------------------- diagnosis
def diagnosis_eval(path: Path, m: HardwareModel) -> dict[str, Any] | None:
    from researchloop.hwmodel import diagnosis as D
    from researchloop.hwmodel.schema import ProfileObservation

    if not path.exists():
        return None
    cases = json.loads(path.read_text())
    tools = {"nsys": "nsys", "ncu": "ncu", "counters_admin_only": True, "is_root": False}
    out = {s: {"correct": 0, "n": 0, "cost_s": 0.0} for s in ("none", "active", "timeline", "fixed_full")}
    rows = []
    for c in cases:
        if not c.get("verified"):
            continue
        ob = ProfileObservation.model_validate(c["observation"])
        row = {"label": c["label"], "device": NAMES.get(c["device"], c["device"]), "workload": c["workload"],
               "timeline_outcome": ob.outcome}
        for s in out:
            res = D.plan(m, c["workload"], [c["device"]], tools=tools, strategy=s,
                         costs={"timeline": ob.cost_s or D.DEFAULT_COST_S["timeline"]}, observe=lambda a: ob)
            out[s]["n"] += 1
            out[s]["correct"] += res["diagnosis"] == c["label"]
            out[s]["cost_s"] += res["cost_s"]
            row[s] = res["diagnosis"]
        rows.append(row)
    for s in out:
        n = out[s]["n"]
        out[s]["accuracy"] = out[s]["correct"] / n if n else None
    return {"strategies": out, "cases": rows, "excluded": [c for c in cases if not c.get("verified")]}


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--diagnosis", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    global PROFILES
    PROFILES = a.profiles
    a.out.mkdir(parents=True, exist_ok=True)
    train, _ = load_records(a.train)
    n_ex_train = len(EXCLUDED)
    test, fails = load_records(a.test)
    free = free_mb_of(a.test)
    R: dict[str, Any] = {"n_train": len(train), "n_test": len(test), "n_test_failed": len(fails),
                         "excluded_contention": {"train": n_ex_train, "test": len(EXCLUDED) - n_ex_train,
                                                 "items": EXCLUDED}}

    full = make_model(a.profiles, train)
    R["calibration"] = {"loo_coverage": full.residual.loo_coverage, "inflation": full.residual.inflation,
                        "effect_inflation": full.residual.effect_inflation,
                        "noise_sd": math.sqrt(full.residual.bn / full.residual.an), "coef": dict(
                            zip(full.residual.names, full.residual.mean))}
    rows = evaluate_latency(full, test)
    for r in rows:
        r["_free"] = free.get(next((u for u, n in NAMES.items() if n == r["device"]), ""), None)
    R["latency"] = summarize_latency(rows)
    hetero = [r for r in rows if r["kind"] in ("offload_mlp", "dual_gpu_mlp")]
    held = [r for r in rows if r["family"].startswith("offload_mlp:prefetch")
            or (r["kind"] == "dual_gpu_mlp" and r["workload"].get("microbatches", 1) > 1)]
    R["latency_hetero_offload"] = summarize_latency(hetero)
    R["latency_heldout_families"] = summarize_latency(held)
    R["latency_by_device"] = {d: summarize_latency([r for r in rows if r["device"] == d])
                              for d in sorted({r["device"] for r in rows})}
    R["latency_by_family"] = {f: summarize_latency([r for r in rows if r["family"] == f], ("pred", "roofline"))
                              for f in sorted({r["family"] for r in rows})}
    R["paired_ape_diff"] = {b: {"all": paired_diff(rows, "pred", b), "hetero": paired_diff(hetero, "pred", b)}
                            for b in ("roofline", "dag", "sum", "schedule")}
    R["coverage"] = coverage(rows)
    R["rank_corr_within_family_device"] = {"pred": rank_corr(rows)}
    R["ood_rate"] = sum(r["ood"] for r in rows) / len(rows)

    # ablations
    abl = {}
    for name, opt in (("no_residual", {"residual": False}), ("no_overlap", {"overlap": False}),
                      ("no_launch", {"launch": False}), ("no_topology", {"topology": False}),
                      ("no_uncertainty", {"uncertainty": False})):
        mm = make_model(a.profiles, train, **opt)
        rr = evaluate_latency(mm, test)
        hh = [r for r in rr if r["kind"] in ("offload_mlp", "dual_gpu_mlp")]
        abl[name] = {"MAPE": summarize_latency(rr, ("pred",))["pred"]["MAPE"],
                     "MAPE_hetero": summarize_latency(hh, ("pred",))["pred"]["MAPE"],
                     "coverage_in_dist": coverage(rr)["in_dist"]["coverage"]}
    R["ablations"] = abl

    # H3.3 cross-device
    cross = {}
    for tr, te in ((A, B), (B, A)):
        tr_recs = [r for r in train if r.device_uuid == tr and r.workload["kind"] != "dual_gpu_mlp"]
        same = [r for r in train if r.device_uuid == te and r.workload["kind"] != "dual_gpu_mlp"]
        te_recs = [r for r in test if r.device_uuid == te and r.workload["kind"] != "dual_gpu_mlp"]
        m_x = make_model(a.profiles, tr_recs)
        m_s = make_model(a.profiles, same)
        rx, rs = evaluate_latency(m_x, te_recs), evaluate_latency(m_s, te_recs)
        fs = sorted(te_recs, key=lambda r: (W.family(r.workload), str(r.workload)))[::max(1, len(te_recs) // 5)][:5]
        m_f = make_model(a.profiles, tr_recs + fs)
        rf = evaluate_latency(m_f, [r for r in te_recs if r not in fs])
        cross[f"{NAMES[tr]}->{NAMES[te]}"] = {
            "MAPE_cross": summarize_latency(rx, ("pred",))["pred"]["MAPE"],
            "MAPE_in_device": summarize_latency(rs, ("pred",))["pred"]["MAPE"],
            "MAPE_cross_plus5_target_points": summarize_latency(rf, ("pred",))["pred"]["MAPE"],
            "coverage_cross": coverage(rx)}
    R["cross_device"] = cross

    R["vram"] = vram_eval(rows, fails, full)
    R["decision"] = decision_study(full, test)
    if a.diagnosis:
        R["diagnosis"] = diagnosis_eval(a.diagnosis, full)
    (a.out / "results.json").write_text(json.dumps({**R, "rows": rows}, indent=1, default=str))
    (a.out / "summary.md").write_text(render(R))
    print(render(R))


def pct(v: float | None) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.1f}%"


def render(R: dict[str, Any]) -> str:
    L = ["# Phase 3 evaluation summary (generated by scripts/phase3_eval.py)", "",
         f"Train records: {R['n_train']}; test records: {R['n_test']} (+{R['n_test_failed']} failed/OOM). Excluded "
         f"for contention (sentinel > {CONTENTION_RATIO}x calibration): train {R['excluded_contention']['train']}, "
         f"test {R['excluded_contention']['test']}.", "",
         "## Latency (test)", "", "| predictor | MAPE | MdAPE | hetero/offload MAPE | held-out families MAPE |",
         "|---|---|---|---|---|"]
    for k, nm in (("pred", "world model (schedule + residual)"), ("schedule", "schedule only (no residual)"),
                  ("sum", "sum of nodes (no overlap)"), ("dag", "unconstrained DAG"),
                  ("roofline", "static roofline / Amdahl")):
        L.append(f"| {nm} | {pct(R['latency'][k]['MAPE'])} | {pct(R['latency'][k]['MdAPE'])} | "
                 f"{pct(R['latency_hetero_offload'][k]['MAPE'])} | {pct(R['latency_heldout_families'][k]['MAPE'])} |")
    L += ["", "Paired APE difference, world model minus baseline (mean, 95% bootstrap CI; negative = model better):", ""]
    for b, d in R["paired_ape_diff"].items():
        L.append(f"- vs {b}: all {pct(d['all'][0])} [{pct(d['all'][1])}, {pct(d['all'][2])}]; hetero/offload "
                 f"{pct(d['hetero'][0])} [{pct(d['hetero'][1])}, {pct(d['hetero'][2])}]")
    c = R["coverage"]
    L += ["", f"90% interval coverage: in-distribution {pct(c['in_dist']['coverage'])} (n={c['in_dist']['n']}, "
              f"Wilson {pct(c['in_dist']['wilson'][0])}-{pct(c['in_dist']['wilson'][1])}); OOD-flagged "
              f"{pct(c['ood']['coverage'])} (n={c['ood']['n']}); mean log-width {c['all']['mean_log_width']:.3f}. "
              f"OOD rate {pct(R['ood_rate'])}. Mean within-family rank correlation "
              f"{R['rank_corr_within_family_device']['pred']:.3f}.", "",
          "By device: " + "; ".join(f"{d}: {pct(v['pred']['MAPE'])} (roofline {pct(v['roofline']['MAPE'])})"
                                    for d, v in R["latency_by_device"].items()), "",
          "| family | n | model MAPE | roofline MAPE |", "|---|---|---|---|"]
    for f, v in R["latency_by_family"].items():
        L.append(f"| {f} | {v['pred']['n']} | {pct(v['pred']['MAPE'])} | {pct(v['roofline']['MAPE'])} |")
    L += ["", "## Ablations", "", "| variant | MAPE | hetero MAPE | in-dist coverage |", "|---|---|---|---|"]
    for k, v in R["ablations"].items():
        L.append(f"| {k} | {pct(v['MAPE'])} | {pct(v['MAPE_hetero'])} | {pct(v['coverage_in_dist'])} |")
    L += ["", "## Cross-device (H3.3)", "", "| direction | cross MAPE | in-device MAPE | ratio | cross + 5 target points |"
          " cross coverage (unflagged / flagged) |", "|---|---|---|---|---|---|"]
    for k, v in R["cross_device"].items():
        cc = v["coverage_cross"]
        L.append(f"| {k} | {pct(v['MAPE_cross'])} | {pct(v['MAPE_in_device'])} | "
                 f"{v['MAPE_cross'] / v['MAPE_in_device']:.2f} | {pct(v['MAPE_cross_plus5_target_points'])} | "
                 f"{pct(cc['in_dist']['coverage'])} / {pct(cc['ood']['coverage'])} (n={cc['ood']['n']}) |")
    v = R["vram"]
    L += ["", "## VRAM / OOM", "", f"n={v['n']}, MAE {v['MAE_mb']:.1f} MiB, median relative error (peaks > 50 MiB) "
              f"{pct(v['median_rel_err_over_50mb'])}, upper-bound violations {v['upper_bound_violations']}, "
              f"OOM cases {v['oom_cases']}: predicted {v['oom_predicted']}, missed {v['oom_missed']}; "
              f"false OOM alarms {v['false_oom_alarms']}."]
    d = R["decision"]
    L += ["", "## Decision study (H3.2)", "", f"{d['n_candidates']} candidate interventions at full shapes, "
              f"{d['n_winners']} true winners (>= {MIN_EFFECT}%). Effect MAE: world model {d['effect_MAE_pct']:.1f} pts, "
              f"static roofline {d['effect_MAE_roofline_pct']:.1f} pts, low-fidelity screen {d['effect_MAE_low_pct']:.1f} pts."
              f" Effect interval coverage (in-dist) {pct(d['effect_interval_coverage_in_dist'])}, rank corr "
              f"{d['effect_rank_corr']:.3f}.", "",
          "| policy | full measurements | wasted (true < min) | false rejections | FRR | winners found | GPU s |",
          "|---|---|---|---|---|---|---|"]
    for p, r in d["policies"].items():
        L.append(f"| {p} | {r['measured']} | {r['wasted_full']} | {r['false_rejections']} | "
                 f"{pct(r['false_rejection_rate'])} | {r['winners_found']}/{r['winners']} | {r['gpu_s']:.0f} |")
    if R.get("diagnosis"):
        s = R["diagnosis"]["strategies"]
        L += ["", "## Diagnosis", "", "| strategy | accuracy | cost (s) |", "|---|---|---|"]
        for k, v in s.items():
            L.append(f"| {k} | {pct(v['accuracy'])} ({v['correct']}/{v['n']}) | {v['cost_s']:.0f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
