"""Phase 3 round 2 (hwm-3.1) confirmatory analysis. Pre-registered in docs/phase3/PREREGISTRATION-2.md.

Models (all residuals and VRAM calibrations fitted on the round-2 dev collection only):
  W31  3.1 profiles (round-1 device curves + host suite), host model, cold pageable, extrapolation OOD, residual
  S31  W31 without residual
  W30  round-1 profiles (3.0 dispatch model), residual refitted on the same round-2 dev data
  S30  W30 without residual
  F30  the frozen round-1 world model (round-1 profiles, round-1 dev data), for reference

Usage:
  uv run python scripts/phase3_eval_r2.py --out docs/phase3/results-r2
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
import phase3_eval as E  # noqa: E402  (round-1 helpers: statistics, decision study, VRAM; unchanged)

from researchloop.hwmodel import workloads as W  # noqa: E402
from researchloop.hwmodel.model import HardwareModel, Options, records_from_probe  # noqa: E402
from researchloop.hwmodel.profile import DeviceProfile  # noqa: E402
from researchloop.hwmodel.schema import CalibrationRecord, Intervention  # noqa: E402

A, B, NAMES = E.A, E.B, E.NAMES
CONTENTION_RATIO = 1.25
P30 = Path("docs/phase3/data/profiles-dev")
P31 = Path("docs/phase3/data/r2/profiles")
DEV1 = Path("docs/phase3/data/dev")
DEV2 = Path("docs/phase3/data/r2/dev")
TEST2 = Path("docs/phase3/data/r2/test2")
EXTRAPOLATION_DESIGNED = [  # test2 items built to exceed the measured curves by > 4x (scripts/phase3_workloads.py)
    lambda w: w["kind"] == "gemm" and w["m"] == 8192 and w["k"] == 8192,
    lambda w: w["kind"] == "elementwise" and w["n"] == 3 * 2 ** 28,
    lambda w: w["kind"] == "transformer_block" and w["seq"] == 4096 and w["batch"] in (3, 6),
]
EXCLUDED: list[dict[str, Any]] = []


# ----------------------------------------------------------------------------- data
def ref_sentinels() -> dict[str, float]:
    """Contention reference: the sentinel at the round-2 host calibration of each GPU."""
    out = {}
    for f in sorted(P31.glob("*.host.probe.json")):
        d = json.loads(f.read_text())
        out[f.name.split(".")[0]] = d["sentinel_start"]["gemm_s"]
    return out


def load(d: Path, ref: dict[str, float] | None) -> tuple[list[CalibrationRecord], list[dict[str, Any]]]:
    recs, fails = [], []
    for f in sorted(d.glob("*.json")):
        doc = json.loads(f.read_text())
        if "probe" not in doc:
            continue
        pr = doc["probe"]
        uu = pr.get("gpu_uuids") or []
        free = (pr.get("device") or {}).get("free_memory_mb_at_start")
        for r in records_from_probe(pr, uu[0], source=f.name):
            s, c = (r.sentinel or {}).get("gemm_s"), (ref or {}).get(r.device_uuid)
            if s and c and s / c > CONTENTION_RATIO:
                EXCLUDED.append({"set": d.name, "workload": r.workload, "device": r.device_uuid, "ratio": s / c})
                continue
            recs.append(r)
        for r in pr["records"]:
            if not r.get("ok"):
                fails.append({"workload": r["workload"], "device": uu[0], "devices": uu, "oom": r.get("oom"),
                              "error": r.get("error"), "free_mb": free})
    return recs, fails


def model(profiles: Path, train: list[CalibrationRecord], **opt: Any) -> HardwareModel:
    m = HardwareModel(options=Options(**opt))
    for f in sorted(profiles.glob("*.profile.json")):
        m.add_profile(DeviceProfile.model_validate_json(f.read_text()))
    if train:
        m.calibrate(train)
    return m


def blocking(w: dict[str, Any]) -> bool:
    """Host issue time includes waiting for copies (pageable) or devices (dual GPU)."""
    return (w["kind"] == "offload_mlp" and not w.get("pinned", True) and w.get("mode") != "resident") \
        or w["kind"] == "dual_gpu_mlp"


def rows_for(models: dict[str, HardwareModel], test: list[CalibrationRecord]) -> list[dict[str, Any]]:
    rows = []
    for r in test:
        uu = r.device_uuids or [r.device_uuid]
        row = {"family": W.family(r.workload), "kind": r.workload["kind"], "device": E.key_dev(r),
               "workload": r.workload, "measured": r.measured_s, "measured_host": r.measured_host_s,
               "vram_meas": r.measured_vram_mb, "blocking": blocking(r.workload),
               "designed_ood": any(f(r.workload) for f in EXTRAPOLATION_DESIGNED)}
        for name, m in models.items():
            pt = m.point(r.workload, uu)
            row[name] = pt["T"]
            row[f"{name}_lo"], row[f"{name}_hi"], row[f"{name}_ood"] = pt["lo"], pt["hi"], pt["res"]["ood"]
            row[f"{name}_host"] = pt["sim"].host_end_s
            if name == "W31":
                bl = pt["sim"].baselines
                row.update(sum=bl["sum"], dag=bl["dag"], roofline=bl["roofline"], schedule=pt["sim"].makespan,
                           vram_pred=pt["vram"]["peak_mb"], vram_upper=pt["vram"]["upper_mb"],
                           ood_reasons=pt["res"]["ood_reasons"], bottleneck=pt["sim"].bottleneck())
        rows.append(row)
    return rows


def ape(p: float, m: float) -> float:
    return abs(p / m - 1.0)


def mape(rows: list[dict[str, Any]], k: str, meas: str = "measured") -> float | None:
    e = [ape(r[k], r[meas]) for r in rows if r.get(meas)]
    return statistics.mean(e) if e else None


def mdape(rows: list[dict[str, Any]], k: str) -> float | None:
    e = [ape(r[k], r["measured"]) for r in rows]
    return statistics.median(e) if e else None


def diff(rows: list[dict[str, Any]], a: str, b: str, meas: str = "measured") -> tuple[float, float, float]:
    return E.boot_ci([ape(r[a], r[meas]) - ape(r[b], r[meas]) for r in rows if r.get(meas)])


def cov(rows: list[dict[str, Any]], k: str) -> dict[str, Any]:
    n = len(rows)
    c = sum(r[f"{k}_lo"] <= r["measured"] <= r[f"{k}_hi"] for r in rows)
    return {"n": n, "coverage": c / n if n else None, "wilson": E.wilson(c, n)}


# ----------------------------------------------------------------------------- real-loop replay (offline)
REAL = {"base": {"kind": "linear_cast", "m": 4096, "k": 4096, "n": 4096, "dtype": "float32", "tf32": False},
        "l2": {"m": 1024, "k": 1024, "n": 1024},
        # each candidate against the best at its time (the run accepted TF32, then fp16, then rejected bf16)
        "candidates": {"tf32": ({}, {"tf32": True}, 66.26),
                       "fp16": ({"tf32": True}, {"dtype": "float16"}, 35.30),
                       "bf16": ({"tf32": True, "dtype": "float16"}, {"dtype": "bfloat16"}, -0.44)}}


def real_replay(m: HardwareModel) -> dict[str, Any]:
    """The M3.5 torch-gpu candidates (A2000), measured in round 1; predictions from the round-2 model."""
    out = {}
    for name, (state, chg, measured) in REAL["candidates"].items():
        ref = {**REAL["base"], **state}
        full = m.predict(ref, Intervention(name=name, changes=chg), A)
        l2 = m.predict({**ref, **REAL["l2"]}, Intervention(name=name, changes=chg), A)
        out[name] = {"pred_full": full.effect_pct, "lo": full.effect_interval.low, "hi": full.effect_interval.high,
                     "measured_full": measured, "inside": full.effect_interval.low <= measured <= full.effect_interval.high,
                     "pred_l2": l2.effect_pct}
    return out


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=DEV2)
    ap.add_argument("--test", type=Path, default=TEST2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dev-only", action="store_true", help="in-sample / LOO checks on dev (before registration)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ref = ref_sentinels()
    train, _ = load(a.train, ref)
    dev1, _ = load(DEV1, None)
    n_ex_train = len(EXCLUDED)
    test, fails = (train, []) if a.dev_only else load(a.test, ref)
    R: dict[str, Any] = {"n_train": len(train), "n_test": len(test), "n_test_failed": len(fails),
                         "excluded_contention": {"train": n_ex_train, "test": len(EXCLUDED) - n_ex_train,
                                                 "items": EXCLUDED}}
    M = {"W31": model(P31, train), "S31": model(P31, train, residual=False),
         "W30": model(P30, train), "S30": model(P30, train, residual=False), "F30": model(P30, dev1)}
    for k in ("W31", "W30"):
        rs = M[k].residual
        R[f"calibration_{k}"] = {"loo_coverage": rs.loo_coverage, "inflation": rs.inflation,
                                 "noise_sd": math.sqrt(rs.bn / rs.an), "coef": dict(zip(rs.names, rs.mean))}
    rows = rows_for(M, test)
    free = {}
    for f in sorted(a.test.glob("single-*.json")) if not a.dev_only else []:
        pr = json.loads(f.read_text())["probe"]
        free[NAMES[pr["gpu_uuids"][0]]] = pr["device"]["free_memory_mb_at_start"]
    for r in rows:
        r["_free"] = free.get(r["device"])
    keys = ("W31", "S31", "W30", "S30", "F30", "sum", "dag", "roofline")
    het = [r for r in rows if r["kind"] in ("offload_mlp", "dual_gpu_mlp")]
    pageable = [r for r in rows if r["kind"] == "offload_mlp" and not r["workload"].get("pinned", True)
                and r["workload"].get("mode") != "resident"]
    hostrows = [r for r in rows if not r["blocking"] and r["measured_host"]]
    R["latency"] = {k: {"MAPE": mape(rows, k), "MdAPE": mdape(rows, k), "MAPE_hetero": mape(het, k)} for k in keys}
    R["latency_by_family"] = {f: {k: mape([r for r in rows if r["family"] == f], k) for k in ("W31", "S31", "W30",
                                                                                               "S30", "roofline")}
                              for f in sorted({r["family"] for r in rows})}
    R["latency_by_device"] = {d: {k: mape([r for r in rows if r["device"] == d], k) for k in ("W31", "S31", "W30")}
                              for d in sorted({r["device"] for r in rows})}
    ind = [r for r in rows if not r["W31_ood"]]
    flagged = [r for r in rows if r["W31_ood"]]
    designed = [r for r in rows if r["designed_ood"]]

    # ---- pre-registered tests
    T: dict[str, Any] = {}
    T["P1"] = {"ci": diff(rows, "W31", "W30")}
    T["P1"]["pass"] = T["P1"]["ci"][2] < 0
    T["P2"] = {"ci": diff(rows, "W31", "S31")}
    T["P2"]["pass"] = T["P2"]["ci"][2] < 0.005
    T["P3"] = {"ci": diff(rows, "W31", "S30")}
    T["P3"]["pass"] = T["P3"]["ci"][2] < 0
    T["P4"] = {"vs_dag": diff(het, "W31", "dag"), "vs_roofline": diff(het, "W31", "roofline")}
    T["P4"]["pass"] = T["P4"]["vs_dag"][2] < 0 and T["P4"]["vs_roofline"][2] < 0
    T["P5"] = {"MAPE_host_W31": mape(hostrows, "W31_host", "measured_host"),
               "MAPE_host_W30": mape(hostrows, "W30_host", "measured_host"), "n": len(hostrows),
               "ci_vs_30": diff(hostrows, "W31_host", "W30_host", "measured_host")}
    T["P5"]["pass"] = (T["P5"]["MAPE_host_W31"] or 1) <= 0.15 and T["P5"]["ci_vs_30"][2] < 0
    c = cov(ind, "W31")
    T["P6"] = {**c, "pass": c["coverage"] is not None and 0.80 <= c["coverage"] <= 0.97}
    cf = cov(flagged, "W31")
    T["P7"] = {"designed_measured": len(designed), "designed_flagged": sum(r["W31_ood"] for r in designed),
               "flagged_total": len(flagged), "flagged_not_designed": sum(not r["designed_ood"] for r in flagged),
               "coverage_flagged": cf}
    T["P7"]["pass_flag"] = T["P7"]["designed_flagged"] == len(designed) and len(designed) > 0
    T["P7"]["pass_coverage"] = (cf["coverage"] >= 0.70) if cf["n"] >= 5 else "not testable"
    m_nocold = model(P31, train, cold_pageable=False, residual=False)
    for r, x in zip(rows, test):
        if r in pageable:
            r["S31nc"] = m_nocold.point(x.workload, x.device_uuids or [x.device_uuid])["T"]
    T["P8"] = {"ci": diff(pageable, "S31", "S31nc") if pageable else None, "n": len(pageable),
               "MAPE_S31": mape(pageable, "S31"), "MAPE_no_cold": mape(pageable, "S31nc")}
    T["P8"]["pass"] = bool(pageable) and T["P8"]["ci"][2] < 0
    dec = E.decision_study(M["W31"], test)
    pol = dec["policies"]
    T["P9"] = {"wasted_world": pol["world_model"]["wasted_full"], "wasted_all": pol["measure_all"]["wasted_full"],
               "frr": pol["world_model"]["false_rejection_rate"],
               "fr_world": pol["world_model"]["false_rejections"], "fr_low": pol["low_screen"]["false_rejections"]}
    T["P9"]["pass"] = (T["P9"]["wasted_world"] <= 0.7 * T["P9"]["wasted_all"] and (T["P9"]["frr"] or 0) <= 0.10
                       and T["P9"]["fr_world"] < T["P9"]["fr_low"])
    vr = E.vram_eval(rows, fails, M["W31"]) if not a.dev_only else {}
    T["P10"] = {**vr, "pass": bool(vr) and vr["oom_missed"] == 0 and vr["false_oom_alarms"] <= 2
                and (vr["median_rel_err_over_50mb"] or 1) <= 0.10}
    rl = real_replay(M["W31"])
    T["P11"] = {"candidates": rl, "inside": sum(v["inside"] for v in rl.values()),
                "fp16_full": rl["fp16"]["pred_full"], "fp16_l2": rl["fp16"]["pred_l2"]}
    T["P11"]["pass"] = T["P11"]["inside"] >= 2 and rl["fp16"]["pred_full"] > 20 and rl["fp16"]["pred_l2"] < 10
    R["tests"] = T
    R["decision"] = {k: v for k, v in dec.items() if k != "per_candidate"}

    # ---- ablations of W31 (reported)
    abl = {}
    for name, opt in (("no_host_model", {"host_model": False}), ("no_cold_pageable", {"cold_pageable": False}),
                      ("no_residual", {"residual": False}), ("no_extrapolation_ood", {"ood_extrapolation": False}),
                      ("no_overlap", {"overlap": False}), ("no_launch", {"launch": False}),
                      ("no_topology", {"topology": False})):
        rr = rows_for({"X": model(P31, train, **opt)}, test)
        hh = [r for r in rr if r["kind"] in ("offload_mlp", "dual_gpu_mlp")]
        ii = [r for r in rr if not r["X_ood"]]
        abl[name] = {"MAPE": mape(rr, "X"), "MAPE_hetero": mape(hh, "X"), "coverage_in_dist": cov(ii, "X")["coverage"],
                     "ood_flagged": sum(r["X_ood"] for r in rr)}
    R["ablations"] = abl

    # ---- drift: round-2 dev vs round-1 dev, same workloads and GPU (reported)
    d1 = {(E.key_dev(r), json.dumps(r.workload, sort_keys=True)): r.measured_s for r in dev1}
    ratios: dict[str, list[float]] = {}
    for r in train:
        k = (E.key_dev(r), json.dumps(r.workload, sort_keys=True))
        if k in d1:
            ratios.setdefault(k[0], []).append(r.measured_s / d1[k])
    R["drift_dev2_over_dev1"] = {d: {"median": statistics.median(v), "n": len(v),
                                     "p10": sorted(v)[len(v) // 10], "p90": sorted(v)[(9 * len(v)) // 10]}
                                 for d, v in ratios.items()}
    R["ood_rate_W31"] = len(flagged) / len(rows) if rows else None
    (a.out / "results.json").write_text(json.dumps({**R, "rows": rows}, indent=1, default=str))
    (a.out / "summary.md").write_text(render(R))
    print(render(R))


def pct(v: float | None, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{100 * v:+.1f}" if signed else f"{100 * v:.1f}%"


def ci(t: tuple[float, float, float] | None) -> str:
    return "n/a" if not t else f"{100 * t[0]:+.1f} pts [{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]"


def render(R: dict[str, Any]) -> str:
    T = R["tests"]
    L = ["# Phase 3 round 2 (hwm-3.1): generated summary", "",
         f"train {R['n_train']} records, test {R['n_test']} (+{R['n_test_failed']} failed/OOM), "
         f"excluded for contention: train {R['excluded_contention']['train']}, "
         f"test {R['excluded_contention']['test']}", "",
         "## Tests", "", "| Test | Result | Value |", "|---|---|---|"]

    def pf(b: Any) -> str:
        return b if isinstance(b, str) else ("PASS" if b else "FAIL")
    L.append(f"| P1 W31 vs W30 (APE diff CI < 0) | {pf(T['P1']['pass'])} | {ci(T['P1']['ci'])} |")
    L.append(f"| P2 W31 vs S31 (CI upper < +0.5) | {pf(T['P2']['pass'])} | {ci(T['P2']['ci'])} |")
    L.append(f"| P3 W31 vs S30 (CI < 0) | {pf(T['P3']['pass'])} | {ci(T['P3']['ci'])} |")
    L.append(f"| P4 hetero: vs DAG and vs roofline (CI < 0) | {pf(T['P4']['pass'])} | DAG {ci(T['P4']['vs_dag'])}; "
             f"roofline {ci(T['P4']['vs_roofline'])} |")
    L.append(f"| P5 host issue MAPE <= 15% and better than 3.0 | {pf(T['P5']['pass'])} | 3.1 "
             f"{pct(T['P5']['MAPE_host_W31'])} vs 3.0 {pct(T['P5']['MAPE_host_W30'])} (n={T['P5']['n']}), "
             f"{ci(T['P5']['ci_vs_30'])} |")
    L.append(f"| P6 coverage (not OOD) in [0.80, 0.97] | {pf(T['P6']['pass'])} | {pct(T['P6']['coverage'])} "
             f"(n={T['P6']['n']}) |")
    L.append(f"| P7a designed extrapolation flagged | {pf(T['P7']['pass_flag'])} | {T['P7']['designed_flagged']}/"
             f"{T['P7']['designed_measured']}; flagged total {T['P7']['flagged_total']} "
             f"({T['P7']['flagged_not_designed']} not designed) |")
    L.append(f"| P7b coverage of flagged >= 0.70 | {pf(T['P7']['pass_coverage'])} | "
             f"{pct(T['P7']['coverage_flagged']['coverage'])} (n={T['P7']['coverage_flagged']['n']}) |")
    L.append(f"| P8 pageable: cold curve vs warm (CI < 0) | {pf(T['P8']['pass'])} | {ci(T['P8']['ci'])}; "
             f"MAPE {pct(T['P8']['MAPE_S31'])} vs {pct(T['P8']['MAPE_no_cold'])} (n={T['P8']['n']}) |")
    L.append(f"| P9 decisions | {pf(T['P9']['pass'])} | wasted {T['P9']['wasted_world']} vs {T['P9']['wasted_all']}, "
             f"FRR {pct(T['P9']['frr'])}, false rejections {T['P9']['fr_world']} vs low screen {T['P9']['fr_low']} |")
    v = T["P10"]
    L.append(f"| P10 VRAM | {pf(v['pass'])} | OOM {v.get('oom_predicted')}/{v.get('oom_cases')}, false alarms "
             f"{v.get('false_oom_alarms')}, median rel err {pct(v.get('median_rel_err_over_50mb'))} |")
    rl = T["P11"]["candidates"]
    L.append(f"| P11 real-loop replay | {pf(T['P11']['pass'])} | inside {T['P11']['inside']}/3; fp16 full "
             f"{rl['fp16']['pred_full']:+.1f}% vs L2 {rl['fp16']['pred_l2']:+.1f}% |")
    L += ["", "## Latency (MAPE / MdAPE / hetero MAPE)", "", "| Predictor | MAPE | MdAPE | hetero |", "|---|---|---|---|"]
    for k, x in R["latency"].items():
        L.append(f"| {k} | {pct(x['MAPE'])} | {pct(x['MdAPE'])} | {pct(x['MAPE_hetero'])} |")
    L += ["", "## By family (MAPE)", "", "| Family | W31 | S31 | W30 | S30 | roofline |", "|---|---|---|---|---|---|"]
    for f, x in R["latency_by_family"].items():
        L.append(f"| {f} | " + " | ".join(pct(x[k]) for k in ("W31", "S31", "W30", "S30", "roofline")) + " |")
    L += ["", "## Ablations of W31", "", "| Variant | MAPE | hetero | coverage | OOD flagged |", "|---|---|---|---|---|"]
    for k, x in R["ablations"].items():
        L.append(f"| {k} | {pct(x['MAPE'])} | {pct(x['MAPE_hetero'])} | {pct(x['coverage_in_dist'])} | "
                 f"{x['ood_flagged']} |")
    L += ["", "## Residual coefficients", ""]
    for k in ("W31", "W30"):
        c = R[f"calibration_{k}"]
        L.append(f"- {k}: " + ", ".join(f"{n} {v:+.3f}" for n, v in c["coef"].items())
                 + f"; LOO coverage {pct(c['loo_coverage'])}, inflation {c['inflation']:.2f}, noise sd "
                   f"{c['noise_sd']:.3f}")
    L += ["", "## Real-loop replay (A2000, linear_cast 4096^3)", "", "| Candidate | predicted full (90%) | measured | "
          "predicted L2 |", "|---|---|---|---|"]
    for n, x in rl.items():
        L.append(f"| {n} | {x['pred_full']:+.1f}% [{x['lo']:+.1f}, {x['hi']:+.1f}] | {x['measured_full']:+.2f}% | "
                 f"{x['pred_l2']:+.1f}% |")
    L += ["", "## Drift (round-2 dev / round-1 dev, same workload and GPU)", ""]
    for d, x in R["drift_dev2_over_dev1"].items():
        L.append(f"- {d}: median {x['median']:.3f} (p10 {x['p10']:.3f}, p90 {x['p90']:.3f}, n={x['n']})")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
