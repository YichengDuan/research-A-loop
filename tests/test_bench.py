"""Phase 7 ResearchLoopBench: contracts, conformance, ledger, metrics, statistics, leakage, simulated and real
tasks (a CPU toy task end to end through the real scheduler and runtime). No tokens, no GPU."""

from __future__ import annotations

import copy
import json
import math
import sys
import textwrap
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from researchloop.bench import analysis as A
from researchloop.bench import leakage as L
from researchloop.bench import metrics as M
from researchloop.bench import real as R
from researchloop.bench import sims as S
from researchloop.bench import stats as ST
from researchloop.bench.contract import (TaskContract, baseline_tree, check_project, load_contract, sha256_file,
                                         validate)
from researchloop.bench.ledger import Ledger, from_run_db, from_sim
from researchloop.bench.record import CampaignRecord
from researchloop.cli.main import app
from researchloop.config import Config

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "benchmarks" / "rlbench1"


# ------------------------------------------------------------------------------------------------ contracts
def test_suite_contracts_valid_and_frozen():
    paths = sorted(TASKS.glob("*/contract.yaml"))
    assert len(paths) == 11
    cats = set()
    for p in paths:
        c = load_contract(p)
        assert validate(c) == [], (c.task_id, validate(c))
        cats.add(c.category)
        if c.kind == "real":
            for rel, h in c.environment.frozen_hashes.items():
                assert sha256_file(p.parent / rel) == h, f"{c.task_id}: {rel} changed after the freeze"
            assert baseline_tree(p.parent) == c.baseline.ref, f"{c.task_id}: baseline tree changed"
            assert c.split("dev") and len(c.split("final")) == 2
    assert cats == {"kernel", "compression", "system", "architecture", "diagnosis", "transfer", "meta"}


def _gemm() -> TaskContract:
    return load_contract(TASKS / "kernel-gemm" / "contract.yaml")


@pytest.mark.parametrize("mutate,expect", [
    (lambda d: d["objective"].update(metric="tflops"), "not in expected_metrics"),
    (lambda d: d.update(constraints=[k for k in d["constraints"] if k["kind"] != "correctness"]), "no correctness"),
    (lambda d: d["baseline"].update(protected=["contract.yaml"]), "evaluator file is not protected"),
    (lambda d: d["baseline"]["modifiable"].append("bench/bench.py"), "overlaps protected"),
    (lambda d: d["measurement"].update(sync="wall"), "synchronize CUDA"),
    (lambda d: d["measurement"].update(telemetry=[]), "telemetry must include temperature"),
    (lambda d: d["environment"].update(frozen_hashes={}), "hash-frozen"),
    (lambda d: d["baseline"].update(ref="HEAD"), "40-hex"),
    (lambda d: d["instances"][0]["attrs"].update(shape="4096"), "similar_variant"),
    (lambda d: d["instances"].append(copy.deepcopy(d["instances"][1])), "duplicate instance ids"),
    (lambda d: d["proposals"].append({"dtype": "int8"}), "outside the knob space"),
    (lambda d: d["knobs"].update(dtype=["float32", 16]), "mixes value types"),
])
def test_contract_rules_catch_violations(mutate, expect):
    d = _gemm().model_dump(mode="json")
    mutate(d)
    v = validate(TaskContract.model_validate(d))
    assert any(expect in x for x in v), v


def test_project_conformance_and_tampering(tmp_path):
    c, d = R.load("kernel-gemm")
    repo = tmp_path / "repo"
    assert R.setup_repo(d, repo) == c.baseline.ref
    inst = R.instance(c, "final-3070ti")
    cfgd = R.project_config(c, repo, tmp_path, inst, "GPU-fake", name="t", python=sys.executable,
                            policy="adaptive_v1", overlay={})
    cfg = Config.model_validate(cfgd)
    assert check_project(c, cfg, repo, "final-3070ti") == []
    assert check_project(c, cfg, repo, "dev-3070ti")  # a final config is not the dev instance's

    def bad(edit):
        x = copy.deepcopy(cfgd)
        edit(x)
        return check_project(c, Config.model_validate(x), repo, "final-3070ti")

    assert any("max_rel_error" in v for v in bad(lambda x: x["metrics"].update(constraints=x["metrics"]["constraints"][:1])))
    assert any("bench/" in v for v in bad(lambda x: x["security"].update(protected_paths=["contract.yaml"])))
    assert any("max_gpu_seconds" in v for v in bad(lambda x: x["budget"].update(max_gpu_seconds=1e6)))
    assert any("seed" in v for v in bad(lambda x: x["benchmark"]["params"].update(seed=3)))
    assert any("min_improvement_pct" in v for v in bad(lambda x: x["metrics"]["objective"].update(min_improvement_pct=0.5)))
    assert any("pins devices" in v for v in bad(lambda x: (x["benchmark"]["resources"].pop("gpu_uuids"),
                                                            x["scheduler"].pop("allowed_gpu_uuids"))))
    assert any("fidelity level 2" in v for v in bad(lambda x: x["evidence"]["fidelity"]["levels"][0]["params"].update(m=64)))
    (repo / "bench" / "bench.py").write_text("print('gamed')\n")
    assert any("changed (sha256" in v for v in check_project(c, cfg, repo, "final-3070ti"))


# ------------------------------------------------------------------------------------------------ ledger
def test_ledger_missing_is_never_zero():
    led = Ledger()
    led.add("tokens", 100)
    led.add("tokens", None)
    led.add("vram_peak_mb", 300)
    led.add("vram_peak_mb", 200)
    assert led.value("tokens") is None and led.known("tokens") == 100 and led.missing("tokens") == 1
    assert led.value("vram_peak_mb") == 300
    assert led.value("cpu_s") is None and led.missing("cpu_s") == 1  # never observed
    other = Ledger()
    other.add("tokens", 5)
    other.add("vram_peak_mb", 900)
    m = led.merge(other)
    assert m.known("tokens") == 105 and m.value("tokens") is None and m.value("vram_peak_mb") == 900
    back = Ledger.from_dict(m.to_dict())
    assert back.to_dict() == m.to_dict()
    with pytest.raises(KeyError):
        led.add("gpu_hours", 1)
    s = from_sim(120.0, 3e4)
    assert s.value("gpu_device_s") == 120.0 and s.value("wall_s") is None and s.value("usd") is None


# ------------------------------------------------------------------------------------------------ metrics
def test_curve_metrics_and_censoring():
    curve = [(10.0, 5.0), (30.0, 8.0)]
    assert M.utility_at(curve, 9) == 0.0 and M.utility_at(curve, 10) == 5.0 and M.utility_at(curve, 100) == 8.0
    assert M.auc(curve, 40) == pytest.approx((0 * 10 + 5 * 20 + 8 * 10) / 40)
    assert M.time_to_target(curve, 6.0, 40) == (30.0, True)
    assert M.time_to_target(curve, 9.0, 40) == (40.0, False)
    # KM with one censoring: 4 at risk; event at 1 (S=3/4), censored at 2, event at 3 (S=3/4*1/2)
    km = M.kaplan_meier([1, 2, 3, 4], [True, False, True, False])
    assert km == [(0.0, 1.0), (1, 0.75), (3, 0.375)]
    assert M.rmst([1, 2, 3, 4], [True, False, True, False], 4) == pytest.approx(1 + 0.75 * 2 + 0.375 * 1)
    # dropping censored runs makes a slow policy look fast
    t_slow, e_slow = [0.2] + [1.0] * 9, [True] + [False] * 9
    t_fast, e_fast = [0.5] * 10, [True] * 10
    assert M.naive_mean_reached(t_slow, e_slow) < M.naive_mean_reached(t_fast, e_fast)
    assert M.rmst(t_slow, e_slow, 1.0) > M.rmst(t_fast, e_fast, 1.0)
    assert M.km_quantile(t_slow, e_slow) is None


def test_pareto_and_composite():
    pts = {"a": {"u": 10, "c": 5}, "b": {"u": 8, "c": 2}, "c": {"u": 7, "c": 6}, "d": {"u": None, "c": 1}}
    assert M.pareto_front(pts, {"u": "max", "c": "min"}) == ["a", "b"]
    comp = M.composite({k: v for k, v in pts.items() if k != "d"}, {"u": 1.0, "c": 0.5},
                       {"u": "max", "c": "min"}, "a")
    assert comp["a"] == 0 and comp["b"] == pytest.approx(-20 + 0.5 * 60)
    assert math.isnan(M.composite(pts, {"u": 1.0}, {"u": "max"}, "a")["d"])


# ------------------------------------------------------------------------------------------------ stats
def _rec(pol, inst, u, seed=0):
    return CampaignRecord("t", inst, "final", "kernel", "f", pol, seed, 10.0, "gpu_s", u, [(1.0, u)], 1.0)


def test_paired_clusters_seeds_and_holm():
    a = [_rec("a", f"i{i}", 1.0 + 0.1 * s, s) for i in range(5) for s in range(4)]
    b = [_rec("b", f"i{i}", 0.5, s) for i in range(5) for s in range(4)]
    res = ST.paired(a, b, A.utility)
    assert res["n"] == 5 and res["mean"] == pytest.approx(0.65)  # seeds averaged per instance
    res2 = ST.paired(a, b[:-4], A.utility)
    assert res2["n"] == 4 and res2["unpaired_dropped"] == 1
    h = ST.holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert h["x"]["reject"] and not h["y"]["reject"] and not h["z"]["reject"]
    assert h["x"]["p_holm"] == pytest.approx(0.03) and h["z"]["p_holm"] == pytest.approx(0.06)
    assert ST.sample_size(1.0, 0.5) in (33, 34)
    assert ST.sample_size(1.0, 1.0) < ST.sample_size(1.0, 0.5)
    assert ST.sequential_decide([[5, 6], [5, 7]], 0.05, 0.0)["decision"] == "efficacy"
    assert ST.sequential_decide([[-5, -6], [-5, -7]], 0.05, 0.0)["decision"] == "futility"
    assert ST.noninferior(-0.5, 1.0) is True and ST.noninferior(-1.5, 1.0) is False


# ------------------------------------------------------------------------------------------------ leakage
def test_leakage_checks(tmp_path):
    from researchloop.bench.contract import Instance
    from researchloop.memory.extract import Observation
    from researchloop.memory.schema import Design, EvidenceRef, Scope, Verdict
    from researchloop.memory.store import MemoryStore

    ins = [Instance(instance_id="a", split="dev", attrs={"shape": 1}),
           Instance(instance_id="b", split="final", attrs={"shape": 1}),
           Instance(instance_id="a", split="final", attrs={"shape": 2})]
    kinds = {f["check"] for f in L.check_instances(ins, ["shape"])}
    assert kinds == {"id_overlap", "similar_variant"}
    assert L.check_tuning(["x", "y"], ["y"]) and not L.check_tuning(["x"], ["y"])
    st = MemoryStore(tmp_path / "m.db")
    ev = EvidenceRef(evidence_id="e1", design=Design.PAIRED, verdict=Verdict.SUPPORTED, run_id="final-run-1",
                     experiment_ids=["x"], effect_pct=10.0, scope=Scope(device_arch="8.6"))
    st.ingest("ns", [Observation(evidence=ev, techniques=["tf32"], workload_family="gemm")])
    st.close()
    assert L.check_memory(tmp_path / "m.db", ["final-run-1"])[0]["check"] == "memory_holds_final"
    assert L.check_memory(tmp_path / "m.db", ["other"]) == []
    ok = [{"kind": "generation_done"}, {"kind": "final_opened"}]
    assert L.check_meta_final(ok) == []
    bad = ok + [{"kind": "promote"}, {"kind": "final_opened"}]
    assert {f["check"] for f in L.check_meta_final(bad)} == {"meta_final_reopened", "meta_after_final"}


# ------------------------------------------------------------------------------------------------ sims
def test_sims_deterministic_fresh_and_worker_independent():
    from researchloop.rsi.tasks import task_dict

    ts = S.p2_tasks("final", 3)
    assert all(t.task_id.startswith("rlbench1:final/") for t in ts)
    jobs = [("p2", (task_dict(t), p, 0, 1.0)) for t in ts for p in ("linear_v1", "adaptive_v1")]
    jobs += [("p4c", (S.P4C_SEED0 + i, "graph", 1.0, "final")) for i in range(2)]
    jobs += [("p4a", (S.P4C_SEED0, "active", "final"))]
    jobs += [("p5", (S.P5_SEED0, 2, (1.0, 2.0), ["none", "structured"], "final"))]
    one = [r.to_dict() for r in S.run_jobs(jobs, workers=1)]
    two = [r.to_dict() for r in S.run_jobs(jobs * 2, workers=2)][: len(one)]
    assert one == two
    assert all(r["curve"] == sorted(r["curve"]) for r in one)
    recs = [CampaignRecord.from_dict(r) for r in one]
    summ = A.summarize(recs, reliability=["regressions"])
    assert set(summ) >= {"linear_v1", "adaptive_v1", "graph", "active", "none", "structured"}
    assert S.P4C_SEED0 > 10500 and S.P5_SEED0 > 10500  # disjoint from Phase 4/5 seeds


def test_p6_campaign_charges_meta_cost():
    t = S.p6_tasks(1, 1)
    assert all(x.task_id.startswith("rlbench1-meta:") for x in t) and t[1].family == "offload"
    r = S.p6_campaign(t[0], "iterated", {"stats": {"alpha": 0.1}}, 1.5e6)
    assert r.ledger["values"]["meta_gpu_s"] == 1.5e6 and r.task_id == "sim-meta"


# ------------------------------------------------------------------------------------------------ real (CPU toy)
TOY_KERNEL = '''
"""toy kernel: knobs mode in {loop, builtin}, precision in {exact, rounded}."""
import json, os, time
_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl_candidate.json")
def config():
    return json.load(open(_CFG)) if os.path.exists(_CFG) else {}
def run(xs):
    c = config()
    time.sleep(0.02 if c.get("mode", "loop") == "loop" else 0.01)
    s = sum(x * x for x in xs)
    return float(round(s)) if c.get("precision") == "rounded" else s
'''
TOY_BENCH = '''
"""PROTECTED toy evaluator."""
import json, os, statistics, sys, time
sys.path.insert(0, os.getcwd())
import kernel
p = json.load(open(os.environ["RL_PARAMS_FILE"]))
xs = [i * 0.37 for i in range(int(p["n"]))]
ref = sum(x * x for x in xs)
for _ in range(p["warmup"]):
    kernel.run(xs)
ts = []
for _ in range(p["repeats"]):
    t = time.perf_counter(); y = kernel.run(xs); ts.append(time.perf_counter() - t)
m = {"seconds_per_step": statistics.median(ts), "max_rel_error": abs(y - ref) / abs(ref), "correctness_passed": True}
json.dump(m, open(os.environ["RL_METRICS_FILE"], "w"))
'''


def _toy_task(tmp: Path) -> Path:
    d = tmp / "toy-task"
    (d / "bench").mkdir(parents=True)
    (d / "kernel.py").write_text(textwrap.dedent(TOY_KERNEL))
    (d / "bench" / "bench.py").write_text(textwrap.dedent(TOY_BENCH))
    doc = {
        "task_id": "toy-cpu", "category": "kernel", "kind": "real", "title": "toy",
        "baseline": {"kind": "git_tree", "ref": baseline_tree(d), "modifiable": ["kernel.py"],
                     "protected": ["bench/", "contract.yaml", "researchloop.yaml"]},
        "environment": {"frozen_hashes": {"bench/bench.py": sha256_file(d / "bench" / "bench.py")}},
        "devices": {"gpus": 0}, "budget": {"gpu_s": 100.0, "iterations": 3},
        "objective": {"metric": "seconds_per_step", "direction": "minimize", "min_practical_gain_pct": 3.0,
                      "target_gain_pct": 30.0},
        "constraints": [{"metric": "correctness_passed", "op": "==", "value": True, "kind": "correctness"},
                        {"metric": "max_rel_error", "op": "<=", "value": 1e-12, "kind": "quality"}],
        "expected_metrics": ["seconds_per_step", "max_rel_error", "correctness_passed"],
        "measurement": {"input_rule": "xs = 0.37 i", "seed": 0, "warmup": 1, "repeats": 3, "sync": "wall"},
        "fidelity": [{"name": "small", "level": 2, "params": {"n": 100}}, {"name": "full", "level": 4}],
        "evaluator": {"name": "toy", "version": "1", "path": "bench/bench.py"},
        "instances": [{"instance_id": "final-cpu", "split": "final", "attrs": {"device": "cpu", "shape": "s"}}],
        "similarity_keys": ["shape", "device"], "params": {"n": 2000},
        "knobs": {"mode": ["loop", "builtin"], "precision": ["exact", "rounded"]},
        "proposals": [{"precision": "rounded"}, {"mode": "builtin"}, {"mode": "loop"}],
    }
    c = TaskContract.model_validate(doc)
    assert validate(c) == []
    (d / "contract.yaml").write_text(yaml.safe_dump(c.model_dump(mode="json"), sort_keys=False))
    return d


def test_real_task_oracle_loop_and_scoring_end_to_end(tmp_path):
    d = _toy_task(tmp_path)
    c, _ = R.load(d)
    raw = R.oracle_collect(c, d, "final-cpu", None, tmp_path / "oracle", python=sys.executable, rounds=2,
                           levels=(2, 4), log=lambda *_: None)
    assert len(raw) == 2 * 4 * 2 and all(r["status"] == "succeeded" for r in raw)
    tab = R.oracle_table(c, raw)
    fast = tab["configs"][R.key({"mode": "builtin", "precision": "exact"})]
    assert 35 < fast["utility"] < 65 and fast["valid"]
    assert not tab["configs"][R.key({"mode": "loop", "precision": "rounded"})]["valid"]
    # rerunning the collection is idempotent (same ids, no new measurements)
    again = R.oracle_collect(c, d, "final-cpu", None, tmp_path / "oracle", python=sys.executable, rounds=2,
                             levels=(2, 4), log=lambda *_: None)
    assert [r["start_time"] for r in again] == [r["start_time"] for r in raw]
    recs = []
    for pol, ov in (("linear_v1", None), ("adaptive_v1", {})):
        info = R.run_loop(c, d, "final-cpu", None, tmp_path / f"run-{pol}", python=sys.executable, policy=pol,
                          overlay=ov, rep=0, name=f"toy-{pol}")
        assert info["exit"] == 0, info["stderr_tail"]
        assert info["conformance"] == []
        rec = R.score_run(c, info, raw, pol, tab)
        assert rec.reliability["violations"] == 0 and rec.reliability["accepts"] >= 1
        assert rec.utility == pytest.approx(fast["utility"])
        assert rec.extra["best_config"] == R.key({"mode": "builtin", "precision": "exact"})
        led = rec.ledger
        assert led["values"]["cpu_s"] is None and led["missing"]["cpu_s"] == 1
        assert led["values"]["gpu_device_s"] == 0.0 and led["values"]["experiments"] >= 4
        recs.append(rec)
    led = from_run_db(info["db"], info["run_id"])
    assert led.value("tokens") == 0.0 and led.value("model_calls") > 0
    assert recs[1].ledger["values"]["experiments"] > recs[0].ledger["values"]["experiments"]
    rt = R.retest_agreement(c, tab, R.oracle_table(c, raw))
    assert rt["class_agreement"] == 1.0


def test_spearman():
    assert R.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert R.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert R.spearman([1, 2], [1, 2]) is None


# ------------------------------------------------------------------------------------------------ isolation, CLI
def test_core_does_not_import_bench():
    for p in (ROOT / "src" / "researchloop" / "core").glob("*.py"):
        assert "researchloop.bench" not in p.read_text(), p


def test_cli_list_validate_simulate(tmp_path):
    r = CliRunner()
    res = r.invoke(app, ["bench", "list"])
    assert res.exit_code == 0 and "kernel-gemm" in res.output and "sim-meta" in res.output
    assert r.invoke(app, ["bench", "validate"]).exit_code == 0
    out = tmp_path / "recs.jsonl"
    res = r.invoke(app, ["bench", "simulate", "sim-diagnosis", "--n", "4", "--workers", "1", "-o", str(out)])
    assert res.exit_code == 0, res.output
    res = r.invoke(app, ["bench", "compare", str(out), "active", "random", "--metric", "ttt"])
    assert res.exit_code == 0 and json.loads(res.output)["n"] == 4
