import json
from pathlib import Path

import pytest

from researchloop.adapters.base import AgentResult, AgentStatus
from researchloop.manuscript import AcpAdapter, Draft, write_paper
from tests.conftest import Harness, base_config


@pytest.fixture
def finished(tmp_path, repo):
    h = Harness(base_config(tmp_path, repo, budget={"max_iterations": 1}))
    rid = h.new_run()
    assert h.loop().drive(rid) == "stopped"
    return h.cfg.state_dir / "state.db", rid


def response(ref="E1"):
    return {"title": "Pilot", **{key: [dict(text="One observation.", sources=[ref])]
                                for key in Draft.model_fields if key != "title"}}


def test_prepare_does_not_call_acp_or_overwrite(tmp_path, finished, monkeypatch):
    monkeypatch.setattr(AcpAdapter, "run_task", lambda *a: pytest.fail("unexpected ACP call"))
    folder = tmp_path / "snapshot"
    path = write_paper(*finished, folder, prepare_only=True)
    assert json.loads(path.read_text())["RUN"]["run_id"] == finished[1]
    assert not json.loads((folder / "provenance.json").read_text())["dispatched"]
    with pytest.raises(FileExistsError):
        write_paper(*finished, folder, prepare_only=True)


def test_writer_gets_skill_and_measured_table(tmp_path, finished, monkeypatch):
    skill = tmp_path / "SKILL.md"
    skill.write_text("Test writing instructions")
    study = tmp_path / "study.json"
    study.write_text(json.dumps(dict(methods="Recorded protocol", references=["Verified reference"])))

    def fake(self, task, on_started):
        assert self.command == ["agy", "acp"]
        assert task.extra["permissions"]["mode"] == "deny_all"
        assert skill.read_text() in task.prompt and "Recorded protocol" in task.prompt
        assert "request_json" not in task.prompt
        assert Path(task.cwd).parent == tmp_path / "draft"
        result = response()
        result["introduction"][0]["sources"] = ["B1", "METHODS"]
        return AgentResult(status=AgentStatus.SUCCEEDED, output=result)

    monkeypatch.setattr(AcpAdapter, "run_task", fake)
    article = write_paper(*finished, tmp_path / "draft", skill=tmp_path, study=study)
    text = article.read_text()
    assert "Verified reference" in text and "1.2" in text
    assert "[E1](#source-e1)" in text and 'id="source-e1"' in text
    assert finished[1] in text


@pytest.mark.parametrize("ref", ["E999", "RUN"])
def test_unknown_sources_and_results_without_measurements_block_draft(tmp_path, finished, monkeypatch, ref):
    monkeypatch.setattr(AcpAdapter, "run_task", lambda *a: AgentResult(
        status=AgentStatus.SUCCEEDED, output=response(ref)))
    with pytest.raises(ValueError, match="unknown evidence|successful measurement"):
        write_paper(*finished, tmp_path / "draft")
    assert (tmp_path / "draft/response.json").exists()
    assert not (tmp_path / "draft/manuscript.md").exists()


def test_sci_skills_loads_companions_and_exports_provisional_contract(tmp_path, finished, monkeypatch):
    import yaml
    from researchloop.sci_writing import NAME, RESOURCES
    skill = tmp_path / NAME
    skill.mkdir()
    (skill / "SKILL.md").write_text(f"---\nname: {NAME}\n---\nUse the contract")
    with pytest.raises(FileNotFoundError):
        write_paper(*finished, tmp_path / "missing", skill=skill, prepare_only=True)
    for name in RESOURCES:
        p = skill / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"Contents of {name}")

    def fake(self, task, on_started):
        assert all(f"Contents of {name}" in task.prompt for name in RESOURCES)
        reply = response()
        reply["audit"] = "Evidence ledger"
        reply["expert_result"] = dict(contract_version="1.0", expert_skill=NAME, project_id=None, paper_family=None,
            stage_id=None, task_id=None, task_status="PROVISIONAL", inputs_reviewed=[], outputs=[], evidence_status=[],
            assumptions=[], author_input_needed=[], manual_actions=[], quality_checks=[], conflicts=[],
            conflict_resolution_status="NOT_REQUIRED", merge_permission="orchestrator_only",
            recommended_next_action="Verify interpretation.", stage_acceptance_recommendation="NOT_ASSESSED")
        return AgentResult(status=AgentStatus.SUCCEEDED, output=reply)

    monkeypatch.setattr(AcpAdapter, "run_task", fake)
    directory = tmp_path / "expert"
    write_paper(*finished, directory, skill=skill)
    assert "Verify interpretation." in (directory / "audit.md").read_text()
    assert yaml.safe_load((directory / "expert-result.yaml").read_text())["task_status"] == "PROVISIONAL"


def test_external_analysis_has_its_own_evidence_record(tmp_path, finished, monkeypatch):
    study = tmp_path / "study.json"
    study.write_text(json.dumps(dict(methods="Blocked comparison", analysis={"mae_days": 4.5})))

    def fake(self, task, on_started):
        assert "Blocked comparison" in task.prompt
        reply = response()
        reply["results"].append(dict(text="External evaluation.", sources=["ANALYSIS"]))
        return AgentResult(status=AgentStatus.SUCCEEDED, output=reply)

    monkeypatch.setattr(AcpAdapter, "run_task", fake)
    article = write_paper(*finished, tmp_path / "paper", study=study)
    assert 'id="source-analysis"' in article.read_text()
    evidence = json.loads(article.with_name("evidence.json").read_text())
    assert evidence["ANALYSIS"] == {"mae_days": 4.5}
