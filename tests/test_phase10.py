"""Opt-in runtime changes, exercised with real git and an offline executor."""
import json

import pytest

from tests.conftest import Harness
from tests.test_evidence_loop import adaptive, noisy_fn


@pytest.mark.parametrize("grace,hint,cap,count", [
    (True, "try a different tile", 5, 3),
    (False, "try a different tile", 5, 2),
    (True, "", 5, 2),
    (True, "try a different tile", 2, 2),
])
def test_directed_grace_is_bounded(tmp_path, repo, grace, hint, cap, count):
    cfg = adaptive(tmp_path, repo, budget=dict(max_iterations=cap, no_progress_iterations=2, directed_grace=grace),
                   evidence={"ablate": ["anti_thrash"]})
    h = Harness(cfg)
    h.adapters["mock"].behaviors["decide"] = lambda t: dict(
        decision="BRANCH", rationale="explore", next_direction="old" if t.context["iteration_index"] == 1 else hint)
    rid = h.new_run()
    assert h.loop().drive(rid) == "stopped"
    assert len(h.iterations(rid)) == count
    assert ("max_iterations" if cap == 2 else "no significant progress") in h.run(rid)["stop_reason"]


def test_full_first_keeps_checks_and_restores_ladder(tmp_path, repo):
    cfg = adaptive(tmp_path, repo, budget={"max_iterations": 2})
    cfg.evidence.fidelity.full_first = True
    cfg.harnesses["mock"].options["candidates"] = [{"block": 256}, {"block": 32}]
    h = Harness(cfg, fn=noisy_fn())
    rid = h.new_run()
    assert h.loop().drive(rid) == "stopped"
    a, b = h.iterations(rid)
    assert a["decision"] == "REJECT" and b["decision"] == "ACCEPT"
    assert {o["fidelity"] for o in json.loads(a["evidence_json"])["observations"]} == {4}
    assert "L2" in json.loads(b["evidence_json"])["low_diffs"]
