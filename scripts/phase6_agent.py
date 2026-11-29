"""Phase 6: a meta run whose proposer is a real LLM agent over ACP (the coordinator role, time-shared).

    uv run python scripts/phase6_agent.py --cmd "/opt/OpenCode/resources/opencode-cli acp" \
        --model opencode/nemotron-3.5-super-vl-free --generations 3 --out docs/phase6/agent

The agent sees the allow-list, the incumbent's measured diagnostics and the kernel's earlier verdicts, and
answers with JSON candidates. Its text is data; every diff is validated by the kernel, and refusals are logged
as `proposal_refused` events. The rest of the meta loop (screen, gate, canary, ledger) is unchanged. Proposer
tokens are charged to the ledger when the harness reports them (otherwise recorded as unknown).
"""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

from researchloop.adapters.acp import AcpAdapter
from researchloop.rsi import final_tasks, final_test
from researchloop.rsi.gate import compare
from researchloop.rsi.meta import MetaConfig, MetaLoop, lineage
from researchloop.rsi.propose import AgentProposer
from researchloop.rsi.registry import Registry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", default="agent0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=18)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    reg = Registry(a.out / "agent.db")
    adapter = AcpAdapter("proposer", {"command": shlex.split(a.cmd)})
    prop = AgentProposer(adapter, a.model, timeout_s=900)
    rid = f"agent-{a.seed}"
    cfg = MetaConfig(seed=a.seed, generations=a.generations, candidates_per_generation=a.k, proposer="agent",
                     screen="fixed")
    s = MetaLoop(reg, rid, cfg, workers=a.workers, proposer=prop, log=print).run()
    tasks = final_tasks(200, 100)
    fin = final_test(reg, rid, {f"v{v['version']}": v["overlay"] for v in reg.versions(rid)}, tasks, a.workers)
    meta = [(t.task_id, t.family) for t in tasks]
    finals = {k: compare(r, fin["v0"], meta, 0.05, True) for k, r in fin.items()}
    out = {"run_id": rid, "summary": s, "lineage": lineage(reg, rid), "usage": prop.usage,
           "candidates": reg.candidates(rid), "refused": reg.events(rid, "proposal_refused"),
           "final_vs_v0": {k: {"gain": c["gain"], "regr": c["regr"], "bugs": c["bugs"]} for k, c in finals.items()}}
    (a.out / "agent.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"usage": prop.usage, "refused": len(out["refused"]),
                      "candidates": [(c["diff"], c["status"]) for c in out["candidates"]],
                      "final_vs_v0": {k: v["gain"]["mean"] for k, v in out["final_vs_v0"].items()}}, indent=1, default=str))


if __name__ == "__main__":
    main()
