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


def test_acp_last_message_tracks_chunks():
    from researchloop.adapters.acp import AcpClientHandler, json_from_message

    handler = AcpClientHandler(".", ".", {}, [])
    for mid, text in [("progress", "Checking…"), ("answer", '{"verdict":'), ("answer", '"approve"}')]:
        handler.on_notification("session/update", {"update": {
            "sessionUpdate": "agent_message_chunk", "messageId": mid, "content": {"type": "text", "text": text}}})
    assert json_from_message(handler.final_message()) == {"verdict": "approve"}


@pytest.mark.parametrize("reuse", [False, True])
def test_acp_continuation_scoped_to_coordinator_and_run(tmp_path, repo, reuse):
    from tests.test_adapters import ACP_CMD

    cfg = adaptive(tmp_path, repo, agents={"reuse_coordinator_session": reuse},
                   harnesses={"acp": {"type": "acp", "options": {"command": ACP_CMD,
                               "env": {"FAKE_ACP_MODE": "message_json"}}}},
                   roles={"coordinator": {"harness": "acp"}, "reviewer": {"harness": "acp"}},
                   budget={"max_iterations": 1}, evidence={"routing": {"mode": "always"}})
    from researchloop.adapters.registry import build_adapters
    h = Harness(cfg, adapters=build_adapters(cfg))
    ids = []
    for _ in range(2):
        rid = h.new_run()
        assert h.loop().drive(rid) == "stopped"
        calls = h.store.all("SELECT kind,request_json,external_json FROM agent_tasks WHERE run_id=? AND harness='acp' "
                            "ORDER BY created_at", rid)
        assert [c["kind"] for c in calls] == ["hypothesize", "review", "decide"]
        hyp, review, decision = [json.loads(c["external_json"]) for c in calls]
        assert not json.loads(calls[0]["request_json"])["resume_session"]
        assert not json.loads(calls[1]["request_json"])["resume_session"]
        assert review["session_id"] != hyp["session_id"]
        assert (decision.get("resumed_via") == "session/resume") == reuse
        assert (decision["session_id"] == hyp["session_id"]) == reuse
        ids.append(hyp["session_id"])
    assert ids[0] != ids[1]
