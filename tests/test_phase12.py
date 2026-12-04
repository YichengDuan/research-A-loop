import importlib
from pathlib import Path
import sys

import pytest

BENCH = Path(__file__).parents[1] / "examples/phenology/bench"


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    for name in ("prepare", "run", "final"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield importlib.import_module
    for name in ("prepare", "run", "final"):
        sys.modules.pop(name, None)


def test_transition_filter_and_duplicates(bench):
    p = bench("prepare")
    header = "direction,gcc_value,transition_25,transition_25_lower_ci,transition_25_upper_ci"
    valid = "rising,gcc_mean,2020-03-01,2020-02-28,2020-03-05"
    lines = ["# metadata", header, valid, valid.replace("mean", "90"),
             valid.replace("rising", "falling"), valid.replace("03-05", "04-05")]
    assert p.transitions(lines) == {2020: 61}
    assert p.transitions(lines + [valid]) == {}
    assert p.split(True, 2021) == "joint"
    assert p.split(False, 2021) == "time"
    assert p.split(True, 2020) == "space"
    assert p.split(False, 2020) == "dev"
    assert p.group(42.1, -73.9) == p.group(43.9, -72.1)


def test_weather_units_and_missing_values(bench):
    p = bench("prepare")
    lines = ["metadata", "year,yday,dayl (s),prcp (mm/day),tmax (deg c),tmin (deg c)",
             "2020,365,36000,4,10,-2", "2021,1,36000,-9999,10,-2"]
    assert p.weather(lines) == {(2020, 365): [4, 10, 4]}


def test_paired_seeds_and_folds(bench):
    pytest.importorskip("torch")
    run = bench("run")
    assert run.seed_for("x-it1-r0") == run.seed_for("x-it1-r0-L4-p0-ref")
    assert run.seed_for("x-it1-r0-L4-p1-cand") != run.seed_for("x-it1-r0")
    rows = [dict(fold=f, block=f, year=y) for f in range(5) for y in (2016, 2019)]
    for train, valid in run.folds(rows):
        assert {r["year"] for r in train} == {2016}
        assert len(valid) == 1 and valid[0]["year"] == 2019
        assert all(r["block"] != valid[0]["block"] for r in train)


def test_first_crossing_censoring_and_future_leak(bench):
    t = pytest.importorskip("torch")
    run = bench("run")
    for file in ("gdd.py", "chill.py"):
        model = run.load(BENCH / file)
        run.check(model)
        x = t.zeros(2, 272, 3)
        x[0, 91:, 0] = 5
        x[1, 91:, 0] = -10
        assert run.predict(model, x, t.zeros(1, 6)).tolist() == [[1, 182]]
    with pytest.raises(AssertionError):
        run.check(lambda x, u: x[None, :, -1:, 0].expand(len(u), -1, 181))


def test_paired_cell_bootstrap_uses_equal_site_weights(bench):
    pytest.importorskip("torch")
    final = bench("final")
    rows = [dict(site=s, block=b, day=d, pred=dict(heat=10, chill=12), warm=dict(heat=10, chill=13))
            for s,b,d in (("a", 0, 10), ("a", 0, 10), ("b", 1, 14))]
    result = final.summarize(rows)
    assert result["models"]["heat"]["mae"]["days"] == 2
    gain = result["models"]["chill"]["gain_over_heat"]
    assert gain["days"] == 0 and gain["interval95"] == [-2, 2]
    assert result["models"]["chill"]["prior_warming_shift"]["days"] == 1


def test_gate_ablation_preserves_inputs_and_other_columns(bench):
    t = pytest.importorskip("torch")
    final = bench("final")
    u = t.ones(2, 6)
    disabled = final.disable(lambda x, v: v, 3)(None, u)
    assert t.all(u == 1)
    assert disabled[0].tolist() == [1, 1, 1, 0, 1, 1]


def test_search_rejects_transfer_rows(bench):
    pytest.importorskip("torch")
    run = bench("run")
    with pytest.raises(ValueError, match="development"):
        run.evaluate(None, [dict(split="joint", year=2023)], 1, "cpu")


def test_locked_transfer_roundtrip_and_no_overwrite(bench, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import json
    import shutil
    final, prep = bench("final"), bench("prepare")
    original_fit = final.fit
    monkeypatch.setattr(final, "fit", lambda *a: original_fit(*a, draws=8))
    for name in ("data", "holdout", "lock"):
        (tmp_path/name).mkdir()
    coords = {}
    for lon in range(-100, -65):
        block, spatial, fold = prep.group(42, lon)
        coords[spatial] = (lon, block, fold)
    def row(spatial, year):
        lon, block, fold = coords[spatial]
        return dict(site=str(lon), lat=42, lon=lon, block=block, fold=fold, year=year,
                    split=prep.split(spatial, year), x=[[7., 11., 0.]]*272, day=80)
    dev = tmp_path/"data/dev.json"
    test = tmp_path/"holdout/test.json"
    dev.write_text(json.dumps([row(False, 2010)]))
    test.write_text(json.dumps([row(True, 2010), row(False, 2021), row(True, 2021)]))
    data = {str(p.relative_to(tmp_path)): prep.digest(p) for p in (dev, test)}
    (tmp_path/"manifest.json").write_text(json.dumps(dict(hashes=data)))
    lock = tmp_path/"lock"
    shutil.copyfile(BENCH/"gdd.py", lock/"model.py")
    models = dict(heat=prep.digest(BENCH/"gdd.py"), chill=prep.digest(BENCH/"chill.py"),
                  selected=prep.digest(lock/"model.py"))
    (lock/"lock.json").write_text(json.dumps(dict(data=data, models=models)))
    out = tmp_path/"transfer"
    final.score(tmp_path, lock, out, "cpu")
    result = json.loads((out/"summary.json").read_text())
    assert set(result) == {"space", "time", "joint"}
    assert result["joint"]["models"]["selected"]["gain_over_heat"]["days"] == 0
    with pytest.raises(FileExistsError):
        final.score(tmp_path, lock, out, "cpu")
    (lock/"model.py").write_text("changed")
    with pytest.raises(ValueError, match="selection lock"):
        final.score(tmp_path, lock, tmp_path/"another", "cpu")


def test_archived_cell_errors_match_the_locked_study():
    import hashlib
    import json
    directory = BENCH.parents[2] / "docs/phase12"
    read = lambda name: json.loads((directory/name).read_text())
    lock = read("lock/lock.json")
    study = read("study.json")["analysis"]
    assert study["fit"]["lock"] == lock
    for key, path in {"heat": BENCH/"gdd.py", "chill": BENCH/"chill.py",
                      "selected": directory/"lock/model.py", "first": directory/"lock/first.py"}.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == lock["models"][key]
    for split, report in study["transfer"].items():
        cells = [c for c in read("cells.json") if c["split"] == split]
        assert len(cells) == report["blocks"]
        assert sum(c["sites"] for c in cells) == report["sites"]
        assert sum(c["rows"] for c in cells) == report["rows"]
        for name in cells[0]["mae"]:
            mae = sum(c["sites"] * c["mae"][name] for c in cells) / report["sites"]
            assert mae == pytest.approx(report["models"][name]["mae"]["days"])
