"""Record the final selection before opening transfer outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from researchloop.journal import snapshot


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(root, out, first_gates=False):
    records = snapshot(root/"state/state.db", None)
    run = records["RUN"]
    if run["status"] != "stopped" or not run["best_commit"]:
        raise ValueError("Finish the search and resolve pauses before locking a model")
    bench = Path(__file__).resolve().parents[1]/"examples/phenology/bench"
    manifest = json.loads((root/"manifest.json").read_text())
    data = {k: manifest["hashes"][k] for k in ("data/dev.json", "holdout/test.json")}
    frozen = records["PROTOCOL"]["frozen"]
    if frozen.get("dev.json") != data["data/dev.json"] or frozen.get("run.py") != sha(bench/"run.py"):
        raise ValueError("Development inputs differ from the recorded search")
    out.mkdir(parents=True, exist_ok=False)
    paths = {"heat": bench/"gdd.py", "chill": bench/"chill.py"}
    commits = {"selected": run["best_commit"]}
    if first_gates:
        commits["first"] = records["I1"]["commit"]
    for name, commit in commits.items():
        path = out/("model.py" if name == "selected" else "first.py")
        path.write_bytes(subprocess.check_output(["git", "show", f"{commit}:model.py"], cwd=root/"repo"))
        paths[name] = path
    lock = dict(run_id=run["run_id"], commits=commits, data=data,
                models={k: sha(v) for k,v in paths.items()})
    (out/"lock.json").write_text(json.dumps(lock, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--first-gates", action="store_true",
                    help="Only for the archived first model with chilling and light gates in columns 3 and 4")
    args = ap.parse_args()
    freeze(args.root, args.out, args.first_gates)
