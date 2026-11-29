"""Phase 2 evidence layer: statistics, fidelity model, policy and controller (no git, no LLM)."""

from __future__ import annotations

import math
import random

import pytest

from researchloop.evidence.actions import FULL, ActionKind, CostVector, Observation
from researchloop.evidence.config import EvidenceConfig
from researchloop.evidence.controller import EvidenceController
from researchloop.evidence.fidelity import FidelityModel, category_of
from researchloop.evidence.policy import build_policy
from researchloop.evidence.routing import choose_reviewer, triggers
from researchloop.evidence.stats import (
    betainc,
    info_gain_next,
    paired_test,
    t_cdf,
    t_ppf,
    wilson,
)
from researchloop.evidence.thrash import assess, failure_category


# ------------------------------------------------------------------ stats
@pytest.mark.parametrize("df,p,q", [(1, 0.975, 12.7062), (5, 0.975, 2.5706), (10, 0.995, 3.1693),
                                    (30, 0.95, 1.6973), (2, 0.99375, 8.8602)])
def test_t_quantiles_match_tables(df, p, q):
    assert t_ppf(p, df) == pytest.approx(q, abs=2e-3)
    assert t_cdf(t_ppf(p, df), df) == pytest.approx(p, abs=1e-9)


def test_betainc_symmetry():
    assert betainc(2.0, 3.0, 0.4) + betainc(3.0, 2.0, 0.6) == pytest.approx(1.0)


def test_paired_test_verdicts_and_pooling():
    assert paired_test([10.0], 2.0, 0.05)["verdict"] == "continue"  # no variance estimate yet
    assert paired_test([10.1, 9.9, 10.0], 2.0, 0.05)["verdict"] == "accept"
    assert paired_test([-8.0, -7.5, -8.2], 2.0, 0.05)["verdict"] == "futile"
    assert paired_test([3.0, -1.0, 6.0], 2.0, 0.05)["verdict"] == "continue"
    # a single pair can be judged with the run's pooled repeated-measurement variance
    pooled = paired_test([10.0], 2.0, 0.05, pool=(4.0 * 20, 20))
    assert pooled["variance"] == "pooled" and pooled["verdict"] == "accept"
    # a candidate much noisier than the pool does not borrow strength
    noisy = paired_test([30.0, -10.0, 20.0], 2.0, 0.05, pool=(1.0 * 20, 20))
    assert noisy["variance"].startswith("own")
    # the stricter rule demands the whole CI above the minimum
    assert paired_test([2.5, 3.5, 1.6], 2.0, 0.05)["verdict"] == "accept"
    assert paired_test([2.5, 3.5, 1.6], 2.0, 0.05, rule="ci_above_min")["verdict"] == "continue"


def test_sequential_bonferroni_bounds_false_accepts():
    """Repeated looks at a null effect: the family-wise false-accept rate stays below alpha."""
    rng = random.Random(1)
    looks, alpha, n_sim, false = 4, 0.05, 2000, 0
    for _ in range(n_sim):
        diffs: list[float] = []
        for k in range(1, looks + 1):
            diffs.append(rng.gauss(0.0, 3.0))
            if k >= 2 and paired_test(diffs, 0.0, alpha / looks, rule="ci_above_min")["verdict"] == "accept":
                false += 1
                break
    assert false / n_sim <= alpha


def test_info_gain_shrinks_with_evidence():
    a = info_gain_next(2.0, 3.0, 3.0, 1, 2.0)
    b = info_gain_next(2.0, 0.5, 3.0, 30, 2.0)
    assert a > b >= 0
    assert info_gain_next(-30.0, 1.0, 3.0, 5, 2.0) < 1e-6  # nothing left to learn


def test_wilson():
    lo, hi = wilson(1, 10)
    assert 0 < lo < 0.1 < hi < 0.5


# ------------------------------------------------------------------ fidelity model
def _pairs(n, slope=1.0, noise=0.5, cat="tile", seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        low = rng.uniform(-10, 10)
        out.append({"category": cat, "level": 2, "low": low, "full": slope * low + rng.gauss(0, noise)})
    return out


def test_fidelity_model_learns_and_calibrates():
    cfg = EvidenceConfig().fidelity
    few = FidelityModel(cfg, _pairs(2), 2).predict(5.0, "tile")
    assert not few["calibrated"]
    fm = FidelityModel(cfg, _pairs(12), 2)
    pred = fm.predict(5.0, "tile")
    assert pred["calibrated"] and pred["scope"] == "category"
    assert pred["mean"] == pytest.approx(5.0, abs=0.7)
    # weak transfer is learned too: the slope shrinks towards the data, not the prior
    weak = FidelityModel(cfg, _pairs(20, slope=0.2, noise=0.5, cat="prec"), 2).predict(8.0, "prec")
    assert weak["slope"] < 0.5
    # an unseen category falls back to the pooled model
    assert fm.predict(5.0, "other")["scope"] == "pooled"


def test_fidelity_calibration_inflates_after_misses():
    cfg = EvidenceConfig().fidelity
    pairs = _pairs(10, noise=0.2)
    for p in pairs:  # predictions were overconfident by 10x
        p["predicted"] = {"mean": p["low"], "scale": 0.02, "df": 10}
    cal = FidelityModel(cfg, pairs, 2).calibration()
    assert cal["coverage"] < 0.5 and cal["inflation"] > 3
    assert not FidelityModel(cfg, pairs, 2).predict(1.0, "tile")["calibrated"]


def test_category_of():
    assert category_of({"block": 64, "dtype": "fp16"}, None) == "block+dtype"
    assert category_of({"block": 64}, ["block"]) == "block=64"


# ------------------------------------------------------------------ controller with a fake environment
class FakeEnv:
    def __init__(self, cand_effect=10.0, low_effect=None, noise=0.5, fails_low=False, gpu_left=None,
                 pairs=None, pool=None, seed=0):
        self.cand_effect, self.low_effect = cand_effect, cand_effect if low_effect is None else low_effect
        self.noise, self.fails_low, self.gpu_left = noise, fails_low, gpu_left
        self.pairs, self.pool = pairs or [], pool
        self.rng = random.Random(seed)
        self.calls: list[tuple[int, str, int]] = []
        self.traces = []

    def measure(self, fidelity, arm, pair, experiment_id):
        self.calls.append((fidelity, arm, pair))
        eff = 0.0 if arm == "ref" else (self.cand_effect if fidelity == FULL else self.low_effect)
        v = 1.0 * (1 - eff / 100) * math.exp(self.rng.gauss(0, self.noise / 100))
        fail = arm == "cand" and fidelity < FULL and self.fails_low
        if self.gpu_left is not None:
            self.gpu_left -= 10.0 if fidelity == FULL else 1.0
        return Observation(experiment_id=experiment_id, fidelity=fidelity, arm=arm, pair=pair, value=v, ok=True,
                           constraints_ok=not fail, failed_constraints=["correctness_passed"] if fail else [],
                           elapsed_s=1.0, gpu_s=10.0 if fidelity == FULL else 1.0)

    def budget_remaining(self):
        return {"gpu_s": self.gpu_left, "gpu_s_total": 600.0 if self.gpu_left is not None else None,
                "wall_s": None, "wall_s_total": None}

    def cost_estimate(self, fidelity):
        g = 10.0 if fidelity == FULL else 1.0
        return CostVector(gpu_s=g, wall_s=g, tokens=0.0, usd=0.0)

    def fidelity_pairs(self):
        return self.pairs

    def noise_pool(self):
        return self.pool

    def record_trace(self, trace):
        self.traces.append(trace)


def _ctl(env, **cfg):
    ecfg = EvidenceConfig.model_validate({"policy": "adaptive_v1",
                                         "fidelity": {"levels": [{"level": 2, "name": "micro"}]}, **cfg})
    return EvidenceController(ecfg, build_policy(ecfg), env, direction="minimize", min_effect_pct=2.0,
                              screening_levels=[2]), ecfg


def test_good_candidate_fixed_ladder_then_paired_accept():
    env = FakeEnv(cand_effect=10.0, noise=0.5)
    ctl, _ = _ctl(env)
    out = ctl.acquire("r", "r-it1", 0, "tile")
    assert out.terminal == ActionKind.PROMOTE
    assert out.primary_experiment_id == "r-it1-r0"
    assert env.calls[0][0] == 2  # uncalibrated model: fixed ladder, screen first
    assert out.paired["verdict"] == "accept" and out.paired["mean"] == pytest.approx(10, abs=1.5)
    # blocks alternate their order (ABBA)
    full = [c for c in env.calls if c[0] == FULL]
    assert full[0][1] == "ref" and full[2][1] == "cand"
    assert [t.chosen.action for t in env.traces][-1] == ActionKind.PROMOTE


def test_calibrated_model_prunes_and_audits():
    pairs = _pairs(12, noise=0.3)
    env = FakeEnv(cand_effect=-8.0, low_effect=-8.0, pairs=pairs)
    ctl, ecfg = _ctl(env, fidelity={"levels": [{"level": 2, "name": "micro"}], "audit_rate": 0.0})
    out = ctl.acquire("r", "r-it9", 0, "tile")
    assert out.terminal == ActionKind.PRUNE
    assert all(c[0] == 2 for c in env.calls)  # no full-fidelity GPU time spent
    # with audit_rate=1 the same candidate is measured at full fidelity anyway
    env2 = FakeEnv(cand_effect=-8.0, low_effect=-8.0, pairs=pairs)
    ctl2, _ = _ctl(env2, fidelity={"levels": [{"level": 2, "name": "micro"}], "audit_rate": 1.0})
    out2 = ctl2.acquire("r", "r-it9", 0, "tile")
    assert out2.audit and out2.terminal == ActionKind.PROMOTE and out2.predicted_full is not None


def test_low_fidelity_correctness_failure_prunes():
    env = FakeEnv(fails_low=True)
    ctl, _ = _ctl(env)
    out = ctl.acquire("r", "r-it1", 0, "tile")
    assert out.terminal == ActionKind.PRUNE and "correctness" in out.reason
    assert not any(c[0] == FULL for c in env.calls)


def test_replicates_are_bounded_by_max_pairs():
    env = FakeEnv(cand_effect=2.5, noise=6.0)  # marginal and noisy: never decisive
    ctl, ecfg = _ctl(env, stats={"max_pairs": 3, "min_df_accept": 2}, scoring={"continue_threshold": 0.0, "opportunity_cost": False})
    out = ctl.acquire("r", "r-it1", 0, "tile")
    assert out.paired["n"] <= 3
    assert sum(1 for c in env.calls if c[0] == FULL and c[1] == "cand") <= 3


def test_budget_is_a_hard_constraint():
    env = FakeEnv(cand_effect=10.0, gpu_left=15.0)  # cannot afford a paired full block (20 GPU-s)
    ctl, _ = _ctl(env)
    out = ctl.acquire("r", "r-it1", 0, "tile")
    assert out.terminal == ActionKind.PRUNE
    assert not any(c[0] == FULL for c in env.calls)
    assert any("gpu_s" in c for t in env.traces for c in t.constraints)


def test_unknown_cost_is_reported_not_zeroed():
    class UnknownCost(FakeEnv):
        def cost_estimate(self, fidelity):
            return CostVector(gpu_s=None, wall_s=None, tokens=0.0, usd=0.0)
    env = UnknownCost()
    ctl, _ = _ctl(env)
    ctl.acquire("r", "r-it1", 0, "tile")
    reasons = [a.reason for t in env.traces for a in t.candidates]
    assert any("cost unknown" in r for r in reasons)


def test_stats_ablation_is_unpaired_single_measurement():
    env = FakeEnv()
    ctl, _ = _ctl(env, ablate=["stats", "fidelity"])
    out = ctl.acquire("r", "r-it1", 0, "tile")
    assert env.calls == [(FULL, "cand", 0)] and out.terminal == ActionKind.PROMOTE


def test_linear_policy_is_one_full_measurement():
    env = FakeEnv()
    ecfg = EvidenceConfig()
    ctl = EvidenceController(ecfg, build_policy(ecfg), env, direction="minimize", min_effect_pct=2.0,
                             screening_levels=[])
    out = ctl.acquire("r", "r-it1", 0, "x")
    assert env.calls == [(FULL, "cand", 0)] and out.policy == "linear_v1"


def test_controller_is_deterministic():
    a, b = FakeEnv(seed=3), FakeEnv(seed=3)
    oa = _ctl(a)[0].acquire("r", "r-it1", 0, "tile")
    ob = _ctl(b)[0].acquire("r", "r-it1", 0, "tile")
    assert oa.model_dump() == ob.model_dump() and a.calls == b.calls


# ------------------------------------------------------------------ anti-thrash and routing
def test_failure_categories_and_streaks():
    assert failure_category("REJECT", "runtime: engineer task failed: boom", None) == "engineer_failed"
    assert failure_category("REJECT", "validation failed: import: failed", None) == "validation:import"
    assert failure_category("ACCEPT", "x", None) is None
    ev = {"valid": True, "constraints": [{"metric": "max_abs_error", "passed": False}]}
    assert failure_category("REJECT", "follow evaluator", ev) == "constraint:max_abs_error"
    assert failure_category("REJECT", "not significant", {"valid": True, "constraints": []}) is None
    cfg = EvidenceConfig().anti_thrash
    assert assess(cfg, ["a", "a"])["action"] == "switch"
    assert assess(cfg, ["a", "a", "a", "a"])["action"] == "stop"
    assert assess(cfg, ["a", "b", "a"])["action"] == "none"
    assert assess(cfg, ["a", "a", None])["action"] == "none"


def test_review_triggers_and_independence():
    ecfg = EvidenceConfig(policy="adaptive_v1")
    ev = {"valid": True, "acceptable": True, "anomaly": False}
    assert triggers(ecfg, ev, {}, None, [], "k") == ["promotion"]
    assert triggers(ecfg, {"valid": True, "acceptable": False}, {}, None, [], "k") == []
    out = {"predicted_full": {"mean": 10.0, "scale": 1.0}, "paired": {"mean": -5.0}}
    assert "conflict" in triggers(ecfg, {"valid": True}, out, None, [], "k")
    assert "high_risk" in triggers(ecfg, {"valid": True}, {}, {"lines": 10_000}, [], "k")
    pool = [{"harness": "same", "identity": "agentA|m1"}, {"harness": "other", "identity": "agentB|m2"}]
    choice, cands = choose_reviewer(ecfg, pool, "agentA|m1", {}, "k")
    assert choice["harness"] == "other" and choice["independent"]
    assert not next(c for c in cands if c.harness == "same").feasible
    # only a non-independent reviewer: allowed (flagged) unless independence is required
    choice, _ = choose_reviewer(ecfg, pool[:1], "agentA|m1", {}, "k")
    assert choice["harness"] == "same" and not choice["independent"]
    strict = EvidenceConfig.model_validate({"policy": "adaptive_v1", "routing": {"require_independent": True}})
    assert choose_reviewer(strict, pool[:1], "agentA|m1", {}, "k")[0] is None


def test_simulator_runs_every_policy_deterministically():
    from researchloop.evidence.sim import run_campaign, run_study, study_configs

    for name, (pol, ecfg) in study_configs().items():
        a = run_campaign(pol, 7, None, ecfg)
        assert a == run_campaign(pol, 7, None, ecfg), name
        assert a["gpu_s"] <= 600 + 1e-9 or pol == "successive_halving"
    s = run_study(2, which=["linear_v1", "adaptive_v1"])
    assert set(s["results"]) == {"linear_v1", "adaptive_v1"}


def test_min_df_blocks_premature_accept():
    t = paired_test([10.0], 2.0, 0.05, pool=(4.0, 2), min_df_accept=3)
    assert t["verdict"] == "continue" and "min_df_accept" in t["blocked_accept"]
    assert paired_test([-20.0], 2.0, 0.05, pool=(4.0, 2), min_df_accept=3)["verdict"] == "futile"
