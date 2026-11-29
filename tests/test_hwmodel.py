"""Phase 3 hardware world model: unit tests on a synthetic device profile (no GPU, no torch)."""

from __future__ import annotations

import math

import pytest

from researchloop.evidence.actions import FULL, Observation
from researchloop.evidence.config import EvidenceConfig
from researchloop.evidence.controller import EvidenceController, hardware_calibration
from researchloop.evidence.policy import build_policy
from researchloop.hwmodel import diagnosis
from researchloop.hwmodel import workloads as W
from researchloop.hwmodel.model import FEATURES, HardwareModel, Options
from researchloop.hwmodel.profile import Curve, DeviceProfile
from researchloop.hwmodel.residual import ResidualModel
from researchloop.hwmodel.schema import CalibrationRecord, Intervention
from researchloop.hwmodel.simulate import simulate
from researchloop.hwmodel.vram import VramModel, peak_bytes

UUID = "GPU-test-0"
UUID2 = "GPU-test-1"


def lin(rate: float, floor: float, lo: float = 1e3, hi: float = 1e13) -> Curve:
    """Curve with a fixed floor time and a constant rate above it."""
    ws = [lo * 10 ** i for i in range(int(math.log10(hi / lo)) + 1)]
    return Curve(work=ws, seconds=[max(floor, w / rate) for w in ws])


def profile(uuid: str = UUID, speed: float = 1.0) -> DeviceProfile:
    c = {
        "gemm_float32": lin(4e12 * speed, 8e-6), "gemm_tf32": lin(12e12 * speed, 6e-6),
        "gemm_float16": lin(24e12 * speed, 4e-6), "gemm_bfloat16": lin(24e12 * speed, 4e-6),
        "sdpa_float16": lin(18e12 * speed, 15e-6), "sdpa_float32": lin(1e12 * speed, 20e-6),
        "bmm_float16_qk": lin(5e12 * speed, 3e-6), "bmm_float16_av": lin(5e12 * speed, 3e-6),
        "bmm_float32_qk": lin(1.5e12 * speed, 5e-6), "bmm_float32_av": lin(1e12 * speed, 5e-6),
        "copy": lin(180e9 * speed, 2e-6), "ew": lin(180e9 * speed, 2e-6), "cast": lin(180e9 * speed, 2e-6),
        "gelu": lin(180e9 * speed, 2e-6), "softmax": lin(170e9 * speed, 3e-6),
        "layernorm": lin(150e9 * speed, 3e-6),
        "h2d_pinned": lin(6e9, 2e-6), "h2d_pageable": lin(6e9, 8e-6), "d2h_pinned": lin(6.5e9, 2e-6),
        "d2d_out": lin(4e9, 18e-6), "d2d_in": lin(4e9, 18e-6),
    }
    return DeviceProfile(uuid=uuid, name="synthetic", curves=c,
                         dispatch_s={"add": 7e-6, "matmul": 9e-6, "cast": 6.5e-6, "sdpa": 14e-6, "noop_to": 3e-7,
                                     "h2d": 6e-6, "h2d_pageable": 9e-6, "d2d": 18e-6},
                         kernel_min_s=2e-6, host_blocking={"h2d_pinned": False, "h2d_pageable": True,
                                                           "d2d_out": False},
                         sentinel={"gemm_s": 5e-4, "ew_s": 2e-4})


def model(**opt) -> HardwareModel:
    m = HardwareModel(options=Options(**opt))
    m.add_profile(profile())
    m.add_profile(profile(UUID2, speed=3.0))
    return m


# ----------------------------------------------------------------------------- profile
def test_curve_interpolates_loglog_and_extrapolates_rate():
    c = Curve(work=[1e6, 1e8], seconds=[1e-5, 1e-3])
    assert c.time(1e7) == pytest.approx(1e-4, rel=1e-6)
    assert c.time(1e5) == 1e-5  # floor below the smallest point
    assert c.time(1e9) == pytest.approx(1e-2)  # last rate above the largest point


def test_from_probe_builds_curves_dispatch_and_semantics():
    out = {"device": {"name": "X", "uuid": "abc"}, "records": [
        {"cls": "gemm_float16", "flops": 1e9, "median_s": 1e-4, "bytes": 1},
        {"cls": "gemm_float16", "flops": 1e6, "median_s": 2e-6, "bytes": 1},
        {"cls": "bmm_float16", "family": "qk", "flops": 1e8, "median_s": 2e-5, "bytes": 1},
        {"cls": "ew", "bytes": 1e6, "median_s": 1e-5}, {"cls": "host_dispatch", "op": "add", "median_s": 7e-6},
        {"cls": "transfer_semantics", "kind": "h2d_pageable", "host_blocking": True},
        {"cls": "kernel_min", "median_s": 2e-6}]}
    p = DeviceProfile.from_probe(out)
    assert p.uuid == "GPU-abc" and "bmm_float16_qk" in p.curves and p.curves["gemm_float16"].work == [1e6, 1e9]
    assert p.dispatch("add") == 7e-6 and p.dispatch("unknown") == 7e-6
    assert p.host_blocking["h2d_pageable"] is True
    assert p.curve("bmm_float16_av") is p.curves["bmm_float16_qk"]  # family fallback


def test_kernel_time_is_roofline_of_compute_and_memory():
    p = profile()
    t, b = p.kernel_time("gemm_float16", 2 * 4096 ** 3, 3 * 4096 ** 2 * 2)
    assert b == "compute" and t == pytest.approx(2 * 4096 ** 3 / 24e12, rel=1e-6)
    t2, b2 = p.kernel_time("gemm_float16", 2 * 64 * 4096 * 4096, (64 * 4096 * 2 + 4096 * 4096) * 2.0)
    assert b2 == "memory"  # skinny GEMM: weight read dominates


# ----------------------------------------------------------------------------- graphs + simulation
def test_linear_cast_graph_mirrors_eager_ops():
    g32 = W.build({"kind": "linear_cast", "m": 64, "k": 64, "n": 64, "dtype": "float32"})
    assert [n.kind for n in g32.nodes] == ["host", "host", "kernel", "host"]  # .to(fp32) is a no-op
    g16 = W.build({"kind": "linear_cast", "m": 64, "k": 64, "n": 64, "dtype": "float16"})
    assert [n.op for n in g16.nodes] == ["cast", "cast", "gemm_float16", "cast"]


def test_small_shapes_are_launch_bound_and_large_compute_bound():
    m = model()
    small = m.predict({"kind": "elementwise", "n": 1024, "layers": 100, "dtype": "float32"}, hardware=UUID)
    big = m.predict({"kind": "gemm", "m": 4096, "k": 4096, "n": 4096, "dtype": "float32"}, hardware=UUID)
    assert small.bottleneck == "launch" and big.bottleneck == "compute"


def test_dtype_effect_transfers_differently_with_shape():
    """The Phase 2 GPU run's failure mode: a precision change looks small at 1024^3 (casts and launches
    dominate) and large at 4096^3. The model predicts both before measuring."""
    m = model()
    iv = Intervention(name="fp16", changes={"dtype": "float16", "tf32": None})
    base = {"kind": "linear_cast", "dtype": "float32", "tf32": True}
    lo = m.predict({**base, "m": 256, "k": 256, "n": 256}, iv, UUID)
    hi = m.predict({**base, "m": 4096, "k": 4096, "n": 4096}, iv, UUID)
    assert hi.effect_pct > 30 and lo.effect_pct < hi.effect_pct - 20


def test_pinned_prefetch_overlaps_but_pageable_serializes():
    m = model()
    w = {"kind": "offload_mlp", "tokens": 1024, "d": 1024, "layers": 4, "dtype": "float16"}
    serial = m.point({**w, "mode": "serial", "pinned": True}, [UUID])["sim"].makespan
    pre_pin = m.point({**w, "mode": "prefetch", "pinned": True}, [UUID])["sim"].makespan
    pre_page = m.point({**w, "mode": "prefetch", "pinned": False}, [UUID])["sim"].makespan
    assert pre_pin < serial * 0.95
    # a pageable copy holds the host thread, so the next layer's compute is issued late: less overlap
    assert pre_pin < pre_page < serial


def test_no_overlap_ablation_serializes_and_baselines_order():
    m = model()
    w = {"kind": "offload_mlp", "tokens": 1024, "d": 1024, "layers": 4, "dtype": "float16", "mode": "prefetch",
         "pinned": True}
    g, sr = m.schedule(w, [UUID])
    sr_no = simulate(g, m._profiles([UUID]), overlap=False)
    assert sr_no.makespan > sr.makespan
    assert sr.baselines["dag"] <= sr.makespan + 1e-12 <= sr.baselines["sum"] + 1e-9


def test_dual_gpu_split_balances_heterogeneous_devices():
    m = model()
    base = {"kind": "dual_gpu_mlp", "tokens": 2048, "d": 1024, "layers": 4, "dtype": "float16",
            "microbatches": 4}
    # device 1 is 3x faster: putting more layers on it should be faster than putting them on device 0
    t_more_on_fast = m.point({**base, "split": 1}, [UUID, UUID2])["sim"].makespan
    t_more_on_slow = m.point({**base, "split": 3}, [UUID, UUID2])["sim"].makespan
    assert t_more_on_fast < t_more_on_slow
    g = m.graph({**base, "split": 2}, [UUID, UUID2])
    assert any(n.kind == "d2d" for n in g.nodes) and g.timer == "wall"


# ----------------------------------------------------------------------------- VRAM
def test_vram_peak_follows_lifetimes():
    g = W.build({"kind": "elementwise", "n": 1 << 20, "layers": 5, "dtype": "float32"})
    pk = peak_bytes(g)[0]
    assert pk == pytest.approx(3 * 4 * (1 << 20))  # input + two live outputs at a time
    vm = VramModel().fit([(10.0, 12.0), (100.0, 103.0), (50.0, 52.5)])
    assert vm.calibrated(100.0) == pytest.approx(103.0, abs=1.0)
    assert vm.predict(g, free_mb=1.0)["oom_risk"] is True


# ----------------------------------------------------------------------------- residual
def test_residual_fit_coverage_and_ood():
    import random

    rnd = random.Random(0)
    X, y = [], []
    for _ in range(80):
        x = [1.0, rnd.uniform(-4, -2), rnd.random(), 0.0, rnd.random(), rnd.uniform(0, 2), 0.0, 0.0]
        X.append(x)
        y.append(0.2 * x[2] - 0.1 + rnd.gauss(0, 0.05))
    r = ResidualModel(names=FEATURES).fit(X, y)
    assert r.mean[2] == pytest.approx(0.2, abs=0.05)
    assert r.loo_coverage is not None and r.loo_coverage >= 0.8
    far = [1.0, 2.0, 0.5, 0.0, 0.5, 1.0, 0.0, 0.0]  # T far outside the training range
    pr = r.predict(far)
    assert pr["ood"] and pr["scale"] > r.predict(X[0])["scale"] * 1.5


def test_calibrate_and_predict_contract():
    m = model()
    recs = []
    for n in (256, 512, 1024, 2048):
        for dt in ("float32", "float16"):
            w = {"kind": "gemm", "m": n, "k": n, "n": n, "dtype": dt}
            t = m.point(w, [UUID])["sim"].makespan * 1.1  # the "hardware" is 10% slower than the schedule
            recs.append(CalibrationRecord(hardware="", device_uuid=UUID, workload=w, measured_s=t,
                                          measured_vram_mb=1.0))
    info = m.calibrate(recs)
    assert info["n"] == 8
    p = m.predict({"kind": "gemm", "m": 1536, "k": 1536, "n": 1536, "dtype": "float16"},
                  Intervention(name="bf16", changes={"dtype": "bfloat16"}), UUID, min_effect_pct=3)
    assert p.baseline_interval.low < p.baseline_s < p.baseline_interval.high
    assert p.effect_interval.low <= p.effect_pct <= p.effect_interval.high
    assert p.provenance["model_version"] == m.version and p.recommended
    assert p.components["schedule_s"] * 1.05 < p.baseline_s  # the residual learned the 10%


# ----------------------------------------------------------------------------- diagnosis
def test_diagnosis_posterior_and_active_choice():
    prior = {"pcie": 0.25, "launch": 0.25, "memory": 0.25, "compute": 0.25}
    post = diagnosis.posterior(prior, "timeline", "pcie")
    assert post["pcie"] > 0.8
    assert diagnosis.expected_info_gain(prior, "timeline") > 0.5
    avail = {"timeline": (True, None), "counters": (False, "admin")}
    a, cands = diagnosis.choose(prior, [], avail, {"timeline": 10}, 60)
    assert a == "timeline" and not next(c for c in cands if c["action"] == "counters")["available"]
    confident = {"pcie": 0.95, "launch": 0.02, "memory": 0.02, "compute": 0.01}
    assert diagnosis.choose(confident, [], avail, {"timeline": 10}, 60)[0] is None  # not worth profiling
    assert diagnosis.choose(confident, [], avail, {"timeline": 10}, 60, strategy="fixed_full")[0] == "timeline"


def test_counters_degrade_without_admin():
    av = diagnosis.availability({"nsys": "x", "ncu": "y", "counters_admin_only": True, "is_root": False})
    assert av["timeline"][0] and not av["counters"][0] and "admin" in av["counters"][1]


def test_parse_and_classify_timeline():
    m = model()
    w = {"kind": "offload_mlp", "tokens": 64, "d": 1024, "layers": 2, "dtype": "float16", "mode": "serial",
         "pinned": True}
    g = m.graph(w, [UUID])
    lines = ["Start (ns),Duration (ns),CorrId,GrdX,Name"]
    t = 0
    for n in g.nodes:
        if n.kind == "h2d":
            lines.append(f"{t},1000000,1,None,[CUDA memcpy HtoD]")
            t += 1_000_000
        elif n.kind == "kernel":
            lines.append(f"{t},20000,1,8,ampere_h16816gemm")
            t += 20_000
    rows = diagnosis.parse_gputrace("\n".join(lines))
    ob = diagnosis.classify_timeline(rows, m, w, [UUID])
    assert ob.outcome == "pcie" and ob.profiled_timing and ob.summary["aligned"]


def test_plan_runs_with_replayed_observations():
    m = model()
    w = {"kind": "gemm", "m": 1024, "k": 1024, "n": 1024, "dtype": "float32"}
    from researchloop.hwmodel.schema import ProfileObservation

    res = m.diagnose(w, UUID, tools={"nsys": "x", "ncu": None}, strategy="fixed_full",
                     observe=lambda a: ProfileObservation(action=a, outcome="compute", cost_s=5.0))
    assert res["diagnosis"] == "compute" and res["cost_s"] == 5.0 and res["actions"] == ["timeline"]


# ----------------------------------------------------------------------------- Phase 2 integration
class FakeEnv:
    def __init__(self, hw_full, hw_low=None, low_value=None, checks=None):
        self.hw = {FULL: hw_full, 2: hw_low}
        self.low_value = 0.1 if low_value is None else low_value
        self._checks = checks or []
        self.measured: list[tuple[int, str]] = []
        self.traces = []

    def measure(self, fidelity, arm, pair, experiment_id):
        self.measured.append((fidelity, arm))
        v = 1.0 if arm == "ref" else (1.0 - (self.low_value if fidelity < FULL else 0.3))
        return Observation(experiment_id=experiment_id, fidelity=fidelity, arm=arm, pair=pair, value=v, ok=True,
                           constraints_ok=True, elapsed_s=1.0, gpu_s=1.0)

    def budget_remaining(self):
        return {"gpu_s": 1000.0, "gpu_s_total": 1000.0, "wall_s": None, "wall_s_total": None}

    def cost_estimate(self, fidelity):
        from researchloop.evidence.actions import CostVector
        return CostVector(gpu_s=1.0, wall_s=1.0, tokens=0.0, usd=0.0)

    def fidelity_pairs(self):
        return []

    def record_trace(self, t):
        self.traces.append(t)

    def hardware_prediction(self, fidelity):
        return self.hw.get(fidelity)

    def hardware_checks(self):
        return self._checks


def _cfg(**hw):
    return EvidenceConfig.model_validate({"policy": "adaptive_v1", "fidelity": {"levels": [
        {"level": 2, "name": "micro", "params": {}}], "audit_rate": 0.0},
        "hardware_model": {"enabled": True, "model_path": "x", **hw}})


def _ctl(cfg, env):
    return EvidenceController(cfg, build_policy(cfg), env, direction="minimize", min_effect_pct=3.0,
                              screening_levels=[2])


def test_hardware_prediction_becomes_the_prior_belief():
    env = FakeEnv({"mean": 35.0, "sd": 5.0, "df": 30, "low": 26.0, "high": 44.0, "ood": False})
    out = _ctl(_cfg(), env).acquire("r", "it1", 0, "c")
    first = env.traces[0]
    assert first.state["belief"]["source"] == "hardware_model"
    assert out.hardware_prediction["usable"] and out.terminal.value == "promote"


def test_hardware_model_disabled_or_ood_falls_back_to_prior():
    env = FakeEnv({"mean": 35.0, "sd": 5.0, "df": 30, "low": 26.0, "high": 44.0, "ood": True})
    _ctl(_cfg(), env).acquire("r", "it1", 0, "c")
    assert env.traces[0].state["belief"]["source"] == "prior"
    env2 = FakeEnv({"mean": 35.0, "sd": 5.0, "df": 30, "low": 26.0, "high": 44.0, "ood": False})
    cfg = _cfg()
    cfg.ablate.append("hardware_model")
    _ctl(cfg, env2).acquire("r", "it1", 0, "c")
    assert env2.traces[0].state["belief"]["source"] == "prior" and env2.traces[0].state["hardware_model"] == {}


def test_low_fidelity_conflict_disables_the_model_for_that_candidate():
    env = FakeEnv({"mean": 35.0, "sd": 5.0, "df": 30, "low": 26.0, "high": 44.0, "ood": False},
                  hw_low={"mean": 30.0, "sd": 2.0, "df": 30}, low_value=0.02)  # observed +2% at L2
    ctl = _ctl(_cfg(), env)
    st = ctl._hw_state(env.hardware_prediction, env.hw[FULL], {}, {"L2": 2.0})
    assert st["conflict"] and not st["usable"] and not st["prune_ok"]
    assert ctl._hw_state(env.hardware_prediction, env.hw[FULL], {}, {"L2": 29.0})["usable"]


def test_prune_on_prediction_needs_opt_in_and_in_run_calibration():
    neg = {"mean": -20.0, "sd": 3.0, "df": 30, "low": -25.0, "high": -15.0, "ood": False}
    env = FakeEnv(neg, low_value=-0.2)
    _ctl(_cfg(), env).acquire("r", "it1", 0, "c")  # allow_prune off: must measure
    assert env.measured
    checks = [{"low": 0, "high": 10, "observed": 5}] * 3
    env2 = FakeEnv(neg, low_value=-0.2, checks=checks)
    out = _ctl(_cfg(allow_prune=True), env2).acquire("r", "it1", 0, "c")
    assert out.terminal.value == "prune" and env2.measured == []  # no GPU experiment spent
    bad = [{"low": 0, "high": 1, "observed": 5}] * 3  # in-run coverage 0: never prune on it
    env3 = FakeEnv(neg, low_value=-0.2, checks=bad)
    _ctl(_cfg(allow_prune=True), env3).acquire("r", "it1", 0, "c")
    assert env3.measured
    assert hardware_calibration(bad, _cfg())["coverage"] == 0.0


# ----------------------------------------------------------------------------- inside the real loop
def test_hardware_model_inside_the_loop(tmp_path, repo):
    """adaptive_v1 + hardware model: predictions are persisted, shown in the report, and never ACCEPT on
    their own (decisions match the plain adaptive run)."""
    import json as _json

    from researchloop.report import render_report
    from tests.test_evidence_loop import adaptive, noisy_fn
    from tests.conftest import Harness

    mpath = tmp_path / "hw-model.json"
    model().save(mpath)
    hw = {"enabled": True, "model_path": str(mpath),
          "workload": {"kind": "gemm", "m": "{n}", "k": 256, "n": 256, "dtype": "{dtype}"},
          "defaults": {"dtype": "float32"}}
    cfg = adaptive(tmp_path, repo, evidence={"hardware_model": hw})
    h = Harness(cfg, fn=noisy_fn(0.004))
    rid = h.new_run()
    h.loop().drive(rid)
    its = h.iterations(rid)
    assert [i["decision"] for i in its] == ["ACCEPT", "ACCEPT", "REJECT"]
    preds = h.store.all("SELECT * FROM hw_predictions WHERE run_id=?", rid)
    assert preds and all(p["model_version"] for p in preds)
    ev = _json.loads(its[0]["evidence_json"])
    assert ev["hardware_prediction"] is not None and "usable" in ev["hardware_prediction"]
    assert "Hardware model (Phase 3)" in render_report(h.store, rid)


# ----------------------------------------------------------------------------- hwm-3.1: host model, cold copies, OOD
HOST = {"entry": 3e-6, "timer_end": 5e-6, "kappa": 1.5e-6, "ew": 8e-6, "ew_nd": 10e-6, "matmul": 15e-6, "matmul_nd": 24e-6,
        "bmm": 25e-6, "gelu": 6e-6, "layernorm": 18e-6, "copy_view": 11e-6, "softmax": 7e-6, "mul_scalar": 11e-6,
        "sdpa": 23e-6, "cast": 10e-6, "noop_to": 0.0, "view": 2e-6, "permute": 3e-6, "select": 6e-6,
        "transpose": 4e-6, "h2d": 14e-6, "event_record": 9e-6, "wait_event": 3e-6, "record_stream": 0.5e-6,
        "stream_ctx": 20e-6}


def profile31(uuid: str = UUID, speed: float = 1.0) -> DeviceProfile:
    p = profile(uuid, speed)
    cold = {"h2d_pageable_cold": lin(4.5e9, 10e-6)}
    return p.merged(DeviceProfile(uuid=uuid, name="synthetic", curves=cold, host_s=dict(HOST),
                                  host_fit={"r2": 0.99}))


def test_nnls_and_fit_host_recover_costs():
    import random

    from researchloop.hwmodel.profile import fit_host, nnls
    assert nnls([[1, 0], [0, 1], [1, 1]], [1.0, -1.0, 0.5])[1] == 0.0  # non-negative
    iso = {"ew": 7e-6, "matmul": 12e-6, "view": 1.2e-6}
    rng = random.Random(1)
    seqs = []
    for _ in range(60):
        c = {k: rng.randint(0, 8) for k in iso}
        c = {k: n for k, n in c.items() if n} or {"ew": 1}
        L, D = sum(c.values()), len(c)
        t = 4e-6 + sum(iso[k] * n for k, n in c.items()) + 1.5e-6 * L * math.log(D)
        seqs.append({"counts": c, "median_s": t})
    host, fit = fit_host(seqs, iso, 5e-6)
    assert host["kappa"] == pytest.approx(1.5e-6, rel=1e-3) and host["entry"] == pytest.approx(4e-6, rel=1e-2)
    assert host["matmul"] == 12e-6 and host["timer_end"] == 5e-6 and fit["r2"] > 0.999 and "additive" in fit


def test_from_probe_host_suite_and_merge():
    seq = [{"ew": n, "view": n % 3 + 1} for n in range(11)]
    out = {"device": {"name": "X", "uuid": "t"}, "records": [
        {"cls": "host_iso", "op": "ew", "median_s": 8e-6}, {"cls": "host_iso", "op": "view", "median_s": 2e-6},
        *[{"cls": "host_seq", "counts": c, "median_s": (1 + 8 * c["ew"] + 2 * c["view"]
                                                         + 1.0 * sum(c.values()) * math.log(2 if c["ew"] else 1)) * 1e-6}
          for c in seq],
        {"cls": "timer_end", "median_s": 7e-6}, {"cls": "h2d_pageable_cold", "bytes": 1e6, "median_s": 2e-4},
        {"cls": "h2d_pageable_cold", "bytes": 1e7, "median_s": 2e-3}]}
    for r in out["records"]:
        if r["cls"] == "host_seq":
            r["counts"] = {k: n for k, n in r["counts"].items() if n}
    hp = DeviceProfile.from_probe(out, "GPU-t")
    assert hp.host_s["ew"] == 8e-6 and hp.host_s["kappa"] == pytest.approx(1e-6, rel=1e-3)
    base = DeviceProfile(uuid="GPU-t", name="X", curves={"ew": lin(1e11, 1e-6)}, dispatch_s={"add": 7e-6})
    m = base.merged(hp)
    assert set(m.curves) == {"ew", "h2d_pageable_cold"} and m.host_s == hp.host_s and m.dispatch_s == base.dispatch_s
    assert m.host_cost("view") == 2e-6 and m.host_cost("view", distinct=3) == pytest.approx(2e-6 + 1e-6 * math.log(3))
    assert m.host_cost("h2d_pageable") == 7e-6  # not in the table: the 3.0 dispatch cost
    assert m.host_class("kappa") is None
    with pytest.raises(ValueError):
        base.merged(DeviceProfile(uuid="GPU-other", name="Y"))


def test_host_ops_are_free_under_a_30_profile_and_charged_under_31():
    w = {"kind": "transformer_block", "batch": 1, "seq": 64, "d": 128, "heads": 2, "dtype": "float32", "attn": "math"}
    g = W.build(w)
    hops = [n for n in g.nodes if n.kind == "host" and n.dispatch is None]
    assert {n.host for n in hops} == {"view", "permute", "select", "transpose"}
    sr30 = simulate(g, profile())
    sr31 = simulate(g, profile31())
    # 3.0: only launches cost the host; 3.1: launches at mixed-sequence cost plus the non-kernel ops
    assert sr30.host_issue_s == pytest.approx(sum(profile().dispatch(n.dispatch) for n in g.nodes))
    cls = [n.host or n.dispatch for n in g.nodes]
    want = HOST["entry"] + sum(HOST[c] + HOST["kappa"] * math.log(len(set(cls))) for c in cls)
    assert sr31.host_end_s == pytest.approx(want) and sr31.host_end_s > sr30.host_end_s
    assert simulate(g, profile31(), host_model=False).makespan == pytest.approx(sr30.makespan)
    # host-bound: an event-timed region ends after the host's last issue plus recording the end event
    assert sr31.makespan >= sr31.host_end_s + HOST["timer_end"] - 1e-12


def test_cold_pageable_curve_only_when_selected_and_measured():
    m31, m31_off = HardwareModel(), HardwareModel(options=Options(cold_pageable=False))
    for m in (m31, m31_off):
        m.add_profile(profile31())
    w = {"kind": "offload_mlp", "tokens": 64, "d": 1024, "layers": 2, "dtype": "float16", "mode": "serial",
         "pinned": False}
    t_cold, t_warm = m31.schedule(w, [UUID])[1].makespan, m31_off.schedule(w, [UUID])[1].makespan
    assert t_cold > t_warm * 1.2  # 4.5 GB/s cold vs 6 GB/s warm on the copies that dominate
    m30 = model()  # no cold curve in a 3.0 profile: unchanged
    assert m30.schedule(w, [UUID])[1].makespan == pytest.approx(
        HardwareModel(options=Options(cold_pageable=False, host_model=False), profiles=m30.profiles)
        .schedule(w, [UUID])[1].makespan)


def test_extrapolation_flags_ood_only_with_31_profiles():
    big = {"kind": "gemm", "m": 65536, "k": 65536, "n": 65536, "dtype": "float16"}  # 5.6e14 FLOPs > 4 x 1e13
    small = {"kind": "gemm", "m": 1024, "k": 1024, "n": 1024, "dtype": "float16"}
    m31 = HardwareModel()
    m31.add_profile(profile31())
    assert m31.point(big, [UUID])["res"]["ood"] is True
    assert any("largest measured" in r for r in m31.point(big, [UUID])["res"]["ood_reasons"])
    assert not any("largest measured" in r for r in m31.point(small, [UUID])["res"]["ood_reasons"])
    m30 = HardwareModel()
    m30.add_profile(profile())
    assert not any("largest measured" in r for r in m30.point(big, [UUID])["res"]["ood_reasons"])
    p = m31.predict(small, Intervention(name="grow", changes={"m": 65536, "k": 65536, "n": 65536}), UUID)
    assert p.out_of_distribution and p.recommended.startswith("measure at full fidelity (prediction out of")


def test_fit_cli_writes_residual_off_by_default(tmp_path):
    import json

    from typer.testing import CliRunner

    from researchloop.cli.main import app
    from researchloop.hwmodel.model import NO_RESIDUAL_DF
    prof = tmp_path / "p.profile.json"
    prof.write_text(profile31().model_dump_json())
    for flag, want in (([], False), (["--residual"], True)):
        out = tmp_path / f"m{want}.json"
        r = CliRunner().invoke(app, ["hw", "fit", "--profile", str(prof), "--out", str(out), *flag])
        assert r.exit_code == 0, r.output
        m = HardwareModel.load(out)
        assert m.options.residual is want
        assert m.effect_df() == (2 * m.residual.an if want else NO_RESIDUAL_DF)
        assert json.loads(out.read_text())["version"] == "hwm-3.1"
