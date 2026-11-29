"""Tests for the non-system trace viewer (docs/roadmap/N1_trace_viewer.md).

Run with `uv run pytest tools/traceview`. They are outside `tests/` on purpose: the runtime's own
suite is unchanged. A real loop over the fake ACP agent (no tokens, no GPU) produces the trace.
"""

from __future__ import annotations

import ast
import hashlib
import json
import sqlite3
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import traceview as tv  # noqa: E402
from researchloop.adapters.registry import build_adapters  # noqa: E402
from tests.conftest import Harness, base_config, repo  # noqa: E402,F401  (repo is a fixture)

ACP_CMD = [sys.executable, str(ROOT / "tests" / "fakes" / "fake_acp_agent.py")]


def _digest(db: Path) -> str:
    h = hashlib.sha256()
    for p in (db, db.with_name(db.name + "-wal")):
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


@pytest.fixture
def acp_run(tmp_path, repo):  # noqa: F811
    """Two ACP agent processes (coordinator, engineer) drive two real iterations."""
    cfg = base_config(tmp_path, repo, harnesses={
        "coord": {"type": "acp", "options": {"command": ACP_CMD, "env": {"FAKE_ACP_MODE": "good"}}},
        "eng": {"type": "acp", "options": {"command": ACP_CMD, "env": {"FAKE_ACP_MODE": "good"}}}},
        roles={"coordinator": {"harness": "coord"},
               "engineer": {"harness": "eng", "permissions": {"write_scope": "worktree", "allow_execute": True}}},
        budget={"max_iterations": 2, "no_progress_iterations": None})
    h = Harness(cfg, adapters=build_adapters(cfg))
    rid = h.new_run()
    assert h.loop().drive(rid) == "stopped"
    db = cfg.state_dir / "state.db"
    h.store.close()
    return db, rid


@pytest.fixture
def mock_run(tmp_path, repo):  # noqa: F811
    h = Harness(base_config(tmp_path, repo))
    rid = h.new_run()
    h.loop().drive(rid)
    h.store.close()
    return h.cfg.state_dir / "state.db", rid


# ---------------------------------------------------------------- payload
def test_payload_matches_the_db(acp_run):
    db, rid = acp_run
    d = tv.load_run(db, rid)
    con = sqlite3.connect(db)
    n = lambda sql: con.execute(sql, (rid,)).fetchone()[0]  # noqa: E731
    assert len(d["tasks"]) == n("SELECT COUNT(*) FROM agent_tasks WHERE run_id=?") == d["run"]["agent_calls"]
    assert len(d["experiments"]) == n("SELECT COUNT(*) FROM experiments WHERE run_id=?")
    assert len(d["events"]) == n("SELECT COUNT(*) FROM events WHERE run_id=?")
    assert [i["decision"] for i in d["iterations"]] == ["ACCEPT", "ACCEPT"]
    assert d["run"]["baseline_value"] == 1.20 and d["run"]["best_value"] == 0.80
    hs = {h["name"]: h for h in d["harnesses"]}
    assert set(hs) == {"coord", "eng"}
    assert hs["coord"]["roles"] == ["coordinator"] and hs["eng"]["roles"] == ["engineer"]
    assert {t["kind"] for t in d["tasks"] if t["harness"] == "coord"} == {"hypothesize", "decide"}
    assert hs["coord"]["perm_denied"] > 0 and hs["eng"]["perm_ok"] > 0   # the runtime's policy shows
    assert all(t["has_transcript"] for t in d["tasks"])
    assert all(t["prompt_chars"] > 0 and "prompt" not in t for t in d["tasks"])  # prompts are not shipped
    json.dumps(d)  # JSON-able as is


def test_mock_run_without_transcripts(mock_run):
    db, rid = mock_run
    d = tv.load_run(db)  # newest run by default
    assert d["run"]["run_id"] == rid
    assert [i["decision"] for i in d["iterations"]] == ["ACCEPT", "ACCEPT", "REJECT"]
    assert not any(t["has_transcript"] for t in d["tasks"])
    # the harness flow routes each try from the commit it built on (the best): it1 ← baseline, it2 ← it1, it3 ← it2
    its = d["iterations"]
    assert its[0]["parent"] == d["run"]["baseline_commit"]
    assert [i["parent"] for i in its[1:]] == [its[0]["commit"], its[1]["commit"]]
    assert all(len(i["decisions"]) == 1 and i["decisions"][0]["final"] == i["decision"] for i in its)
    with pytest.raises(KeyError):
        tv.task_transcript(db, d["tasks"][0]["id"])
    with pytest.raises(KeyError):
        tv.load_run(db, "no-such-run")


def test_transcript_is_condensed(acp_run):
    db, rid = acp_run
    d = tv.load_run(db, rid)
    t = next(t for t in d["tasks"] if t["kind"] == "hypothesize")
    tr = tv.task_transcript(db, t["id"])
    kinds = [s["k"] for s in tr["steps"]]
    assert kinds[0] == "rpc" and kinds.index("prompt") < kinds.index("end")
    perms = [s for s in tr["steps"] if s["k"] == "perm"]
    assert {s["status"] for s in perms} >= {"allowed", "denied"}   # read allowed, out-of-scope edit denied
    asked = [p for p in t["permissions"] if not p["kind"].startswith("fs/")]
    assert len(perms) == len(asked)
    fs_denied = [p for p in t["permissions"] if p["kind"] == "fs/write_text_file"]   # direct ACP file write
    assert fs_denied and fs_denied[0]["title"].endswith("rl-should-fail") and not fs_denied[0]["ok"]
    assert any(s["k"] == "fs" and s["status"] == "error" for s in tr["steps"])
    assert all(s["t"] >= 0 for s in tr["steps"])


def test_condense_handles_garbage_and_caps(tmp_path):
    p = tmp_path / "t.jsonl"
    upd = lambda i: {"t": 1 + i, "dir": "in", "msg": {"jsonrpc": "2.0", "method": "session/update", "params": {  # noqa: E731
        "update": {"sessionUpdate": "tool_call", "toolCallId": str(i), "title": f"tool {i}", "status": "pending"}}}}
    lines = ["not json", json.dumps({"t": 0, "dir": "in"})] + [json.dumps(upd(i)) for i in range(50)]
    lines.append(json.dumps({"t": 99, "dir": "in", "msg": {"method": "session/update", "params": {"update": {
        "sessionUpdate": "tool_call_update", "toolCallId": "3", "status": "completed"}}}}))
    p.write_text("\n".join(lines))
    tr = tv.condense_transcript(p, max_steps=10)
    assert len(tr["steps"]) == 10 and tr["truncated"]
    assert tr["steps"][3]["status"] == "completed"


# ---------------------------------------------------------------- isolation guarantees
def test_viewer_never_writes_the_db(acp_run):
    db, rid = acp_run
    before = _digest(db)
    d = tv.load_run(db, rid)
    for t in d["tasks"]:
        tv.task_transcript(db, t["id"])
    for e in d["experiments"]:
        for s in e["logs"]:
            tv.experiment_log(db, e["id"], s)
    tv.export_html(db, rid, db.parent.parent / "out.html")
    assert _digest(db) == before
    con = tv.connect_ro(db)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM events")
    con.close()


def test_files_are_confined_to_the_state_dir(acp_run):
    db, rid = acp_run
    task = tv.load_run(db, rid)["tasks"][0]["id"]
    con = sqlite3.connect(db)  # the test (not the viewer) plants paths outside the state dir
    con.execute("UPDATE agent_tasks SET external_json=? WHERE task_id=?", (json.dumps({"transcript": "/etc/passwd"}), task))
    con.execute("UPDATE experiments SET spec_json=json_set(spec_json, '$.artifact_dir', '/etc') WHERE run_id=?", (rid,))
    con.commit()
    con.close()
    with pytest.raises(KeyError):
        tv.task_transcript(db, task)
    exp = tv.load_run(db, rid)["experiments"][0]
    assert exp["logs"] == []
    with pytest.raises(KeyError):
        tv.experiment_log(db, exp["id"], "stdout")
    with pytest.raises(KeyError):
        tv.experiment_log(db, exp["id"], "../../etc/passwd")


def test_stdlib_only_and_not_imported_by_the_runtime():
    tree = ast.parse((Path(tv.__file__)).read_text())
    mods = {(n.module if isinstance(n, ast.ImportFrom) else a.name).split(".")[0]
            for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
            for a in (n.names if isinstance(n, ast.Import) else [n])}
    assert mods <= set(sys.stdlib_module_names) | {"__future__"}, mods
    src = ROOT / "src" / "researchloop"
    assert not [p for p in src.rglob("*.py") if "traceview" in p.read_text()]
    html = (Path(tv.__file__).parent / "index.html").read_text()
    assert "http://" not in html and "https://" not in html  # no CDN, fonts or trackers


# ---------------------------------------------------------------- HTTP server
@pytest.fixture
def server(acp_run):
    db, rid = acp_run
    srv = tv.make_server([db], port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", db, rid
    srv.shutdown()
    srv.server_close()


def _get(url: str):
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, r.headers.get("Content-Type"), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type"), e.read()


def test_http_api(server):
    base, db, rid = server
    code, ctype, body = _get(base + "/")
    assert code == 200 and ctype.startswith("text/html") and b"ResearchLoop trace" in body
    assert json.loads(_get(base + "/api/dbs")[2])[0]["path"] == str(db)
    assert [r["run_id"] for r in json.loads(_get(base + "/api/runs?db=0")[2])] == [rid]
    run = json.loads(_get(f"{base}/api/run?db=0&id={rid}")[2])
    assert run["run"]["run_id"] == rid
    tid = run["tasks"][0]["id"]
    tr = json.loads(_get(f"{base}/api/transcript?db=0&task={urllib.request.quote(tid)}")[2])
    assert tr["steps"]
    for bad in ("/api/run?db=0&id=nope", "/api/transcript?db=0&task=nope", "/api/runs?db=7", "/api/log?db=0&exp=x",
                "/nope"):
        code, _, body = _get(base + bad)
        assert code == 404 and "error" in json.loads(body)


# ---------------------------------------------------------------- static export ("build")
def test_export_is_self_contained_and_escaped(acp_run, tmp_path):
    db, rid = acp_run
    con = sqlite3.connect(db)  # agent text is untrusted: it must not be able to end the data <script>
    con.execute("UPDATE agent_tasks SET error=? WHERE run_id=?", ("</script><img src=x onerror=alert(1)>", rid))
    con.commit()
    con.close()
    out = tv.export_html(db, rid, tmp_path / "trace.html")
    html = out.read_text()
    assert "</script><img" not in html
    start = html.index('<script id="rl-data" type="application/json">') + len('<script id="rl-data" type="application/json">')
    data = json.loads(html[start:html.index("</script>", start)])
    assert data["run"]["run_id"] == rid and data["schema"] == tv.SCHEMA
    assert set(data["transcripts"]) == {t["id"] for t in data["tasks"]}
    assert data["tasks"][0]["error"].startswith("</script>")


def test_cli(acp_run, tmp_path, capsys):
    db, rid = acp_run
    assert tv.main(["runs", "--db", str(db.parent)]) == 0
    assert rid in capsys.readouterr().out
    assert tv.main(["export", "--db", str(db), "-o", str(tmp_path / "x.html")]) == 0
    assert (tmp_path / "x.html").stat().st_size > 10_000
    assert tv.main(["runs", "--db", str(tmp_path / "missing.db")]) == 2


# ---------------------------------------------------------------- memory and RSI pins
def test_rsi_tuned_reports_only_knobs_off_the_phase2_default():
    assert tv.rsi_tuned(None) is None and tv.rsi_tuned({}) is None          # no evidence layer: n/a
    defaults = {"policy": "adaptive_v1", "stats": {"alpha": 0.05, "pairing": "always"}, "ablate": []}
    assert tv.rsi_tuned(defaults) == {}                                     # evidence on, nothing tuned
    tuned = {"policy": "linear_v1", "stats": {"alpha": 0.075, "min_df_accept": 3.0}, "ablate": ["routing"],
             "fidelity": {"levels": [{"name": "L2"}]}}                     # policy and non-knob fields ignored
    assert tv.rsi_tuned(tuned) == {"stats.alpha": {"value": 0.075, "default": 0.05},
                                   "ablate": {"value": ["routing"], "default": []}}


def test_phase1_run_states_memory_and_rsi_absent(mock_run):
    db, rid = mock_run
    run = tv.load_run(db, rid)["run"]
    assert run["memory"] == {} and not run["rsi"] and run["evidence_policy"] in (None, "linear_v1")


def test_memory_and_rsi_from_the_config_snapshot(mock_run):
    db, rid = mock_run
    con = sqlite3.connect(db)  # the test plants what a Phase 5/6 run records: config blocks + memory_context
    cfg = json.loads(con.execute("SELECT config_json FROM runs WHERE run_id=?", (rid,)).fetchone()[0])
    cfg["memory"] = {"enabled": True, "namespace": "ns", "method": "structured", "top_k": 6, "path": "/x"}
    cfg["evidence"] = {"policy": "adaptive_v1", "stats": {"alpha": 0.075}}
    con.execute("UPDATE runs SET config_json=? WHERE run_id=?", (json.dumps(cfg), rid))
    it1 = con.execute("SELECT iteration_id FROM iterations WHERE run_id=? AND idx=1", (rid,)).fetchone()[0]
    con.execute("INSERT INTO events(ts, run_id, iteration_id, type, payload_json) VALUES (0,?,?,?,?)",
                (rid, it1, "memory_context", json.dumps({"retrieved": [["exp-a", 0.7]], "excluded": []})))
    con.commit()
    con.close()
    d = tv.load_run(db, rid)
    assert d["run"]["memory"] == {"enabled": True, "namespace": "ns", "method": "structured", "top_k": 6}
    assert d["run"]["rsi"] == {"stats.alpha": {"value": 0.075, "default": 0.05}}
    mem = [e for e in d["events"] if e["type"] == "memory_context"]
    assert mem and mem[0]["it"] == 1 and mem[0]["p"]["retrieved"] == [["exp-a", 0.7]]
