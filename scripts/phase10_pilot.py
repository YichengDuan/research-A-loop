"""Run one isolated, paid ACP/GPU pilot cell. Never overwrite a prior cell."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

import phase9_system as p9
from researchloop.adapters.registry import build_adapters
from researchloop.bench import real
from researchloop.bench.contract import check_project
from researchloop.config import load_config
from researchloop.core.loop import ResearchLoop
from researchloop.scheduler.queue import Scheduler
from researchloop.storage.sqlite import Store


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=p9.RLBENCH2_TASKS)
    ap.add_argument("arm", choices=["baseline", "optimized"])
    ap.add_argument("--root", type=Path, default=Path.home() / "rlbench10")
    ap.add_argument("--device", choices=["rtx3070ti", "a2000"], default="rtx3070ti")
    args = ap.parse_args()
    root = args.root.resolve() / args.device
    rd = root / args.task / args.arm
    c, td = real.load(p9.suite_dir("rlbench2") / args.task)
    inst = real.instance(c, p9.iid(args.device))
    gpu = real.resolve_gpu(args.device)
    repo = rd / "repo"
    rd.mkdir(parents=True, exist_ok=False)
    if real.setup_repo(td, repo) != c.baseline.ref:
        raise RuntimeError("baseline tree differs from contract")
    d = p9.loop_config(c, repo, rd, inst, gpu, args.device, "researchloop_v2", 0, real.python_for_tasks())
    d.pop("memory", None)
    d["project"].update(name=f"pilot-{args.task}-{args.arm}", state_dir=str(root / "state"))
    d["budget"]["max_iterations"] = 4
    d["harnesses"] = {"codex": {"type": "acp", "options": {
        "command": ["codex-acp"], "session_config": {"mode": "read-only"}, "harness_sandbox": "read-only",
        "prompt_suffix": "Return the requested JSON as your entire final message. The bridge collects it directly. "
                         "Do not write any files. Use the current task context and inspect files only as needed.",
    }}}
    d["roles"] = {role: {"harness": "codex", "timeout_s": 300}
                  for role in ("coordinator", "engineer", "reviewer")}
    if args.arm == "optimized":
        d["budget"].update(no_progress_iterations=2, directed_grace=True)
        d["agents"]["reuse_coordinator_session"] = True
        d["evidence"]["routing"]["confirm_statistical_concerns"] = True
        d["evidence"]["fidelity"]["full_first"] = True
        d["evidence"]["stats"]["min_own_pairs_accept"] = 2
    path = repo / "researchloop.yaml"
    path.write_text(yaml.safe_dump(d, sort_keys=False))
    p9._git(repo, "add", path.name)
    p9._git(repo, "commit", "-qm", "Freeze pilot settings")
    cfg = load_config(path)
    check_project(c, cfg, repo, p9.iid(args.device))
    store = Store(cfg.state_dir / "state.db")
    rid = ResearchLoop.create_run(cfg, store)
    print(rid, flush=True)
    start = time.monotonic()
    loop = ResearchLoop(cfg, store, build_adapters(cfg), Scheduler(store, cfg))
    status = loop.drive(rid)
    run = loop.run(rid)
    result = dict(run_id=rid, status=status, wall_s=time.monotonic()-start, gpu_s=run["gpu_seconds"],
                  best_iteration=run["best_iteration"], calls=run["agent_calls"], stop_reason=run["stop_reason"])
    (rd / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    if status != "stopped":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
