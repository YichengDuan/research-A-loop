"""Protocol checks without a dataset download, paid calls or a GPU."""
import importlib.util
import math
from pathlib import Path

import pytest

from researchloop.config import load_config

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/mini-gpt"


def test_phase11_protocol():
    cfg = load_config(EXAMPLE / "researchloop.yaml")
    assert cfg.benchmark.params["seconds"] == 300
    assert cfg.evidence.fidelity.levels[0].params["seconds"] == 60
    assert not cfg.evidence.anti_thrash.reuse_identical
    assert cfg.evidence.routing.require_independent
    assert cfg.benchmark.param_file is None


def runner():
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("fixed_runner", EXAMPLE / "bench/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_paired_seeds():
    seed = runner().seed_for
    assert seed("trial-it1-r0") == seed("trial-it1-r0-L4-p0-ref")
    assert seed("trial-it1-r0-L2-p0-cand") == seed("trial-it1-r0-L2-p0-ref")
    assert len({seed(s) for s in ["trial-baseline", "trial-it1-r0", "trial-it1-r0-L2-p0-ref",
                                   "trial-it1-r0-L4-p1-ref", "trial-it2-r0", "trial-it1-r1"]}) == 6


def test_bpb_includes_tail_and_checks_leakage():
    run = runner()
    import torch

    def logits(x):
        z = torch.zeros(*x.shape, 256)
        z[:, :, 1] = math.log(255)
        return z

    data = torch.zeros(8194, dtype=torch.long)
    data[-1] = 1
    expected = (8192 * math.log2(510) + 1) / 8193
    assert run.score(logits, data) == pytest.approx(expected)
    run.check(logits, "cpu")

    def leaky(x):
        return logits(x) + x.sum().float()

    with pytest.raises(AssertionError):
        run.check(leaky, "cpu")
