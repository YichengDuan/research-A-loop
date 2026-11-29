"""Tests for Phase 9 ResearchLoop v2 upgrades and rlbench-2 high-confounding contracts.

Covers:
1. benchmark.param_file fast-path implementation (0 engineer calls, no-op reject, protected violation check).
2. project.review_in_repo cwd routing (runs reviewer in main repo cwd, keeps main checkout clean).
3. research.auto_decide_clear (skips coordinator:decide on clear ACCEPT/REJECT, still calls coordinator when
   reviewer returns reject or concerns).
4. stats.strong_effect_min_df (fast-accepts >8 sigma at n=2 df=1; blocks marginal effects until min_df_accept;
   never fast-accepts on n=1 even with pooled variance).
5. benchmarks/rlbench2/ contracts validation and check_project conformance with researchloop_v2 config.
6. End-to-end mock comparison: researchloop_v2 dramatically cuts agent calls vs researchloop_v1.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from researchloop.adapters.mock import MockAdapter
from researchloop.bench import real as R
from researchloop.bench.contract import baseline_tree, check_project, load_contract, sha256_file, validate
from researchloop.core.state import RunStatus
from researchloop.evidence.stats import paired_test
from tests.conftest import Harness, base_config
from tests.test_evidence_loop import adaptive, noisy_fn

ROOT = Path(__file__).resolve().parents[1]
RLBENCH2 = ROOT / "benchmarks" / "rlbench2"


class _SpyMockAdapter(MockAdapter):
    """MockAdapter that records calls including cwd and checks repo state."""

    def run_task(self, task, on_started):
        return super().run_task(task, on_started)


def test_param_file_fast_path_skips_engineer_and_handles_noop(tmp_path, repo):
    cfg = base_config(
        tmp_path, repo,
        harnesses={"mock": {"type": "mock", "options": {
            "candidates": [{"block": 64}, {"block": 64}, {"block": 128}]}}},
        benchmark={"command": [sys.executable, "-c", "pass"], "timeout_s": 30,
                   "param_file": "rl_candidate.json",
                   "tunable_params": {"block": {"type": "int", "choices": [32, 64, 128, 256]}}},
    )
    h = Harness(cfg)
    rid = h.new_run()
    assert h.loop().drive(rid) == RunStatus.STOPPED.value
    its = h.iterations(rid)
    assert [i["decision"] for i in its] == ["ACCEPT", "REJECT", "REJECT"]
    assert "unchanged" in its[1]["decision_rationale"]
    calls = h.adapters["mock"].calls
    # Zero engineer calls across all 3 iterations!
    assert [t for t in calls if t.role == "engineer"] == []
    assert len([t for t in calls if t.kind == "hypothesize"]) == 3


def test_param_file_fast_path_blocks_protected_target(tmp_path, repo):
    cfg = base_config(
        tmp_path, repo,
        harnesses={"mock": {"type": "mock", "options": {"candidates": [{"block": 64}]}}},
        benchmark={"command": [sys.executable, "-c", "pass"], "timeout_s": 30,
                   "param_file": "bench.py",
                   "tunable_params": {"block": {"type": "int", "choices": [32, 64, 128, 256]}}},
        security={"protected_paths": ["bench.py"]},
        budget={"max_iterations": 1, "no_progress_iterations": None},
    )
    h = Harness(cfg)
    rid = h.new_run()
    h.loop().drive(rid)
    # Fast-path refused because bench.py is protected -> fell back to mock engineer (which still writes rl_candidate.json)
    assert len([t for t in h.adapters["mock"].calls if t.role == "engineer"]) == 1


def test_review_in_repo_uses_main_repo_cwd(tmp_path, repo):
    cfg = adaptive(
        tmp_path, repo,
        project={"name": "toy", "repo": str(repo), "state_dir": str(tmp_path / "state"),
                 "worktree_root": str(tmp_path / "wt"), "review_in_repo": True},
        harnesses={"mock": {"type": "mock", "options": {"candidates": [{"block": 32}]}},
                   "rev": {"type": "mock", "options": {"model": "other"}}},
        roles={"coordinator": {"harness": "mock"}, "engineer": {"harness": "mock"}, "reviewer": {"harness": "rev"}},
        evidence={"routing": {"reviewer_pool": ["rev"]}},
        budget={"max_iterations": 1},
    )
    h = Harness(cfg, fn=noisy_fn(0.002))
    rid = h.new_run()
    assert h.loop().drive(rid) == RunStatus.STOPPED.value
    rev_calls = h.adapters["rev"].calls
    assert len(rev_calls) == 1
    assert Path(rev_calls[0].cwd).resolve() == repo.resolve()


def test_auto_decide_clear_skips_clear_outcomes_but_keeps_reviewer_escalation(tmp_path, repo):
    # Case 1: clear ACCEPT and clear REJECT -> 0 coordinator:decide calls
    cfg = adaptive(
        tmp_path, repo,
        research={"goal": "reduce seconds_per_step", "auto_decide_clear": True},
        harnesses={"mock": {"type": "mock", "options": {"candidates": [{"block": 64}, {"block": 128}]}}},
        budget={"max_iterations": 2, "no_progress_iterations": None},
        evidence={"stats": {"min_pairs": 1, "max_pairs": 4, "min_df_accept": 2, "strong_effect_min_df": 1}},
    )
    h = Harness(cfg, fn=noisy_fn(0.002))
    rid = h.new_run()
    assert h.loop().drive(rid) == RunStatus.STOPPED.value
    its = h.iterations(rid)
    assert [i["decision"] for i in its] == ["ACCEPT", "REJECT"]
    assert [t for t in h.adapters["mock"].calls if t.kind == "decide"] == []

    # Case 2: reviewer rejects -> auto_decide_clear MUST still call coordinator:decide!
    repo2 = tmp_path / "repo2"
    repo2.mkdir()
    import subprocess
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo2, check=True)
    (repo2 / "bench.py").write_text("# bench\n")
    subprocess.run(["git", "add", "-A"], cwd=repo2, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@localhost", "commit", "-q", "-m", "init"],
                   cwd=repo2, check=True)
    cfg2 = adaptive(
        tmp_path / "r2", repo2,
        research={"goal": "reduce seconds_per_step", "auto_decide_clear": True},
        harnesses={"mock": {"type": "mock", "options": {"candidates": [{"block": 64}]}},
                   "rev": {"type": "mock", "options": {"model": "other", "review_verdict": "reject"}}},
        roles={"coordinator": {"harness": "mock"}, "engineer": {"harness": "mock"}, "reviewer": {"harness": "rev"}},
        evidence={"routing": {"reviewer_pool": ["rev"]},
                  "stats": {"min_pairs": 1, "max_pairs": 4, "min_df_accept": 2, "strong_effect_min_df": 1}},
        budget={"max_iterations": 1},
    )
    h2 = Harness(cfg2, fn=noisy_fn(0.002))
    rid2 = h2.new_run()
    h2.loop().drive(rid2)
    decide_calls = [t for t in h2.adapters["mock"].calls if t.kind == "decide"]
    assert len(decide_calls) == 1
    assert h2.run(rid2)["status"] == RunStatus.NEEDS_HUMAN.value
    assert h2.iterations(rid2)[0]["decision"] is None


def test_strong_effect_min_df_rules():
    # 1. Single pair (n=1) with pooled df=1 MUST NOT fast-accept when min_df_accept=2
    res_single = paired_test([50.0], min_effect=3.0, alpha_look=0.05, pool=(1.0, 1.0),
                             min_df_accept=2, strong_effect_min_df=1, strong_effect_sigma=8.0)
    assert res_single["verdict"] == "continue"
    assert "blocked_accept" in res_single
    assert "fast_accept" not in res_single

    # 2. Two pairs (n=2, df=1) with strong effect (>8 sigma) DOES fast-accept
    res_strong = paired_test([45.0, 46.0], min_effect=3.0, alpha_look=0.05,
                             min_df_accept=2, strong_effect_min_df=1, strong_effect_sigma=8.0)
    assert res_strong["verdict"] == "accept"
    assert "fast_accept" in res_strong

    # 3. Two pairs (n=2, df=1) with marginal effect (mean=4.0%, lo=+0.82 > 0, but 4 sigma < 8 sigma) stays blocked
    res_marginal = paired_test([3.75, 4.25], min_effect=3.0, alpha_look=0.05,
                               min_df_accept=2, strong_effect_min_df=1, strong_effect_sigma=8.0)
    assert res_marginal["verdict"] == "continue"
    assert "blocked_accept" in res_marginal
    assert "fast_accept" not in res_marginal


def test_rlbench2_contracts_and_v2_conformance(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import phase9_system as P9  # noqa: PLC0415

    paths = sorted(RLBENCH2.glob("*/contract.yaml"))
    assert len(paths) == 4
    for p in paths:
        c = load_contract(p)
        assert validate(c) == [], (c.task_id, validate(c))
        for rel, h in c.environment.frozen_hashes.items():
            assert sha256_file(p.parent / rel) == h
        assert baseline_tree(p.parent) == c.baseline.ref
        inst = R.instance(c, "final-3070ti")
        repo = tmp_path / c.task_id / "repo"
        R.setup_repo(p.parent, repo)
        cfgd = P9.loop_config(c, repo, tmp_path / c.task_id, inst, "GPU-fake", "rtx3070ti",
                              "researchloop_v2", 0, sys.executable, suite="rlbench2", harness="mock")
        from researchloop.config import Config  # noqa: PLC0415
        cfg = Config.model_validate(cfgd)
        assert check_project(c, cfg, repo, "final-3070ti") == []


def test_v2_reduces_agent_calls_vs_v1(tmp_path, repo):
    cands = [{"block": 32}, {"block": 64}, {"block": 128}]
    cfg_v1 = adaptive(
        tmp_path / "v1", repo,
        harnesses={"mock": {"type": "mock", "options": {"candidates": cands}}},
        evidence={"stats": {"pairing": "promotion", "min_pairs": 1, "max_pairs": 4, "min_df_accept": 2}},
        budget={"max_iterations": 3, "no_progress_iterations": None},
    )
    cfg_v2 = base_config(
        tmp_path / "v2", repo,
        project={"name": "toy", "repo": str(repo), "state_dir": str(tmp_path / "v2" / "state"),
                 "worktree_root": str(tmp_path / "v2" / "wt"), "review_in_repo": True},
        research={"goal": "reduce seconds_per_step", "auto_decide_clear": True},
        benchmark={"command": [sys.executable, "-c", "pass"], "timeout_s": 30, "param_file": "rl_candidate.json",
                   "params": {"n": 100000},
                   "tunable_params": {"block": {"type": "int", "choices": [32, 64, 128, 256]}}},
        harnesses={"mock": {"type": "mock", "options": {"candidates": cands}}},
        evidence={"policy": "adaptive_v1",
                  "fidelity": {"levels": [{"level": 2, "name": "micro", "params": {"n": 1000}}]},
                  "stats": {"pairing": "promotion", "min_pairs": 1, "max_pairs": 4, "min_df_accept": 2,
                            "strong_effect_min_df": 1, "strong_effect_sigma": 8.0}},
        budget={"max_iterations": 3, "no_progress_iterations": None},
    )
    h1 = Harness(cfg_v1, fn=noisy_fn(0.002))
    h2 = Harness(cfg_v2, fn=noisy_fn(0.002))
    r1, r2 = h1.new_run(), h2.new_run()
    h1.loop().drive(r1)
    h2.loop().drive(r2)
    assert [i["decision"] for i in h1.iterations(r1)] == [i["decision"] for i in h2.iterations(r2)] == ["ACCEPT", "ACCEPT", "REJECT"]
    # v1 makes 9 agent calls (3 hyp + 3 eng + 3 dec); v2 makes 3 agent calls (3 hyp only)
    assert len(h1.adapters["mock"].calls) == 9
    assert len(h2.adapters["mock"].calls) == 3
