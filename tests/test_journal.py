import json

import pytest

from researchloop.journal import render, snapshot, training_progress
from tests.conftest import Harness, base_config


def test_read_only_journal_and_human_history(tmp_path, repo):
    cfg = base_config(tmp_path, repo, budget={"max_iterations": 1},
                      security={"human_approval_for": ["accept"]})
    h = Harness(cfg)
    rid = h.new_run()
    assert h.loop().drive(rid) == "needs_human"
    db = cfg.state_dir / "state.db"
    before = h.store.conn.total_changes
    records = snapshot(db)
    md = render(records)
    assert records["RUN"]["run_id"] == rid
    assert "Human review required" in md and "NEEDS_HUMAN" in md
    assert records["I1"]["hypothesis"]["proposed_change"] in md
    assert records["E1"]["metrics"]["seconds_per_step"] == 1.2
    assert "request_json" not in json.dumps(records)
    assert before == h.store.conn.total_changes
    from researchloop.core.state import Decision
    h.loop().human_decide(rid, Decision.REJECT, "Keep baseline")
    h.loop().drive(rid)
    md = render(snapshot(db, rid))
    assert "Human review required" not in md and "NEEDS_HUMAN" in md and "Keep baseline" in md
    with pytest.raises(ValueError, match="no matching"):
        snapshot(db, "absent")


def test_progress_ignores_partial_log_and_is_never_a_score(tmp_path):
    db = tmp_path / "state.db"
    path = tmp_path / "artifacts/e1/stdout.log"
    path.parent.mkdir(parents=True)
    path.write_bytes(b'noise\n{"seconds": 15, "steps": 40, "loss": 2.3}\n{"loss":')
    assert "40" in training_progress(db, "e1")
    assert training_progress(db, "../e1") is None
    assert training_progress(db, "absent") is None


def test_language_update_and_translation_preserve_original_evidence(tmp_path, repo):
    cfg = base_config(tmp_path, repo, budget={"max_iterations": 1})
    h = Harness(cfg)
    rid = h.new_run()
    h.loop().drive(rid)
    db = cfg.state_dir / "state.db"
    before = snapshot(db)
    old = before["I1"]["hypothesis"]["problem"]
    h.store.event("reporting_language", rid, language="English")
    h.store.event("journal_translation", rid, record="I1", path=["hypothesis", "problem"],
                  original=old, translation="English rendering")
    h.store.event("journal_translation", rid, record="E1", path=["status"],
                  original="succeeded", translation="failed")
    after = snapshot(db)
    assert "English rendering" in render(after)
    assert after["E1"] == before["E1"]
    assert "English" in h.loop()._base_context(rid, "coordinator")["research_context"]
    assert json.loads(h.store.one("SELECT body_json FROM hypotheses")["body_json"])["problem"] == old
