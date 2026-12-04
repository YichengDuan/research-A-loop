"""Create a separate, pinned training repository next to the prepared data."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import yaml

from researchloop.config import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--python", required=True, type=Path, help="CUDA PyTorch interpreter")
    ap.add_argument("--gpu", required=True, help="GPU UUID")
    args = ap.parse_args()
    root = args.root.resolve()
    src = Path(__file__).resolve().parents[1] / "examples/mini-gpt"
    expected = json.loads((src / "bench/manifest.json").read_text())
    if not args.python.is_file() or not args.gpu.startswith("GPU-"):
        ap.error("provide a Python executable and GPU UUID")
    for name in ("train.bin", "validation.bin"):
        with (root / "data" / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected["files"][name]:
                ap.error(f"unexpected data digest for {name}")
    if (root / "state/state.db").exists() or (root / "worktrees").exists():
        ap.error("use a fresh experiment root")
    repo = shutil.copytree(src, root / "repo", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    path = repo / "researchloop.yaml"
    d = yaml.safe_load(path.read_text())
    d["vars"]["python"] = str(args.python.absolute())
    d["research"]["context"] += " The torch Python executable is " + d["vars"]["python"] + "."
    d["benchmark"]["resources"]["gpu_uuids"] = [args.gpu]
    path.write_text(yaml.safe_dump(d, sort_keys=False))
    load_config(path)
    for cmd in (["init", "-q", "-b", "main"], ["add", "-A"],
                ["-c", "user.name=ResearchLoop", "-c", "user.email=rl@localhost", "commit", "-qm", "Freeze Phase 11 task"]):
        subprocess.run(["git", *cmd], cwd=repo, check=True)
    print(path)


if __name__ == "__main__":
    main()
