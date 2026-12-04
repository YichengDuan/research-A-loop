# ResearchLoop

[English](README.md) | [简体中文](README_ZH.md)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Protocol: ACP & Orca](https://img.shields.io/badge/agents-ACP%20%7C%20Orca-0A7EA4.svg)](docs/compatibility.md)
[![Benchmarks: rlbench-1 & rlbench-2](https://img.shields.io/badge/benchmarks-rlbench--1%20%7C%20rlbench--2-2EA44F.svg)](benchmarks/rlbench2/README.md)
[![Trace Viewer: Read-Only](https://img.shields.io/badge/UI-Trace%20Viewer-6E40C9.svg)](docs/roadmap/N1_trace_viewer.md)

**ResearchLoop runs resumable experiments with AI agents.** Agents propose changes, edit code and review each other’s work. The runtime manages GPUs, enforces budgets, runs a fixed evaluator and records the measurements behind each decision.

[v0.2.0 release](https://github.com/YichengDuan/research-A-loop/releases/tag/v0.2.0) · [English use cases](docs/use-cases/README.md) · [中文使用案例](docs/use-cases/README_ZH.md)

## Use cases

These demonstrations show how to run ResearchLoop and check its decisions. The numbers describe the example runs and cannot support general performance or scientific claims. Both guides use the same English logs, evidence and sample manuscripts.

| Exercise | What you can check | Guide |
|---|---|---|
| Replay early stopping | Count the accepted changes an earlier stop would miss. | [English](docs/use-cases/README.md#stop-a-search) · [简体中文](docs/use-cases/README_ZH.md#什么时候该停止搜索) |
| Compare training edits | Recompute paired results with matched seeds and time budgets. | [English](docs/use-cases/README.md#compare-training-code) · [简体中文](docs/use-cases/README_ZH.md#训练代码改完后要不要保留) |
| Check a sample manuscript | Trace a sentence to its measurements and verify the comparison. | [English](docs/use-cases/README.md#draft-a-paper) · [简体中文](docs/use-cases/README_ZH.md#怎样从实验记录写出可核查的英文初稿) |
| Explore plant phenology | Compare held-out errors and examine the limits of a biological interpretation. | [English](docs/use-cases/README.md#predict-spring-green-up) · [简体中文](docs/use-cases/README_ZH.md#冷量能解释森林返青吗) |

---

## Table of Contents

- [Why ResearchLoop?](#why-researchloop)
- [Architecture](#architecture)
- [Trace Viewer UI (Phase N1)](#trace-viewer-ui-phase-n1)
- [Iterative Evolution Path (Phase 1 → Phase 12)](#iterative-evolution-path-phase-1--phase-12)
- [Design Boundaries, Applicability & Engineering Details](#design-boundaries-applicability--engineering-details)
- [Quick Start](#quick-start)
- [Real Harnesses (ACP & Orca)](#real-harnesses-acp--orca)
- [Benchmarks (`rlbench-1` & `rlbench-2`)](#benchmarks-rlbench-1--rlbench-2)
- [CLI Reference](#cli-reference)
- [Testing](#testing)
- [Repository Structure](#repository-structure)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)
- [License](#license)

---

## Why ResearchLoop?

Autonomous optimization agents edit code quickly, but without a trusted execution boundary they frequently:
- **Game the metric** or quietly relax evaluators / constraints;
- **Accept noise as progress** (single-shot "strictly better" keeps accumulate false positives under variance);
- **Lose state or leak GPU processes** across timeouts, OOMs, or crashes;
- **Commit subtle correctness bugs** (async CUDA timing errors, cross-call stream races) that a fast benchmark check misses.

ResearchLoop separates **proposal** (LLM roles) from **execution & verification** (the runtime + scheduler + statistical evidence controller), and provides opt-in layers for hardware modeling, causal hypothesis graphs, falsifiable research memory, gated self-improvement, and a standalone read-only Trace Viewer UI.

---

## Architecture

```mermaid
flowchart LR
  B[Baseline Frozen] --> H[Coordinator: Hypothesize]
  H --> I{Implement}
  I -->|param_file fast-path| V[Validate Diff & Hashes]
  I -->|code edit: Engineer| V
  V --> E[GPU Scheduler + Evidence Controller]
  E -->|L2 screen / L4 paired test| EV[Deterministic Evaluator]
  EV -->|anomaly / conflict / promotion / high-risk| R[Independent Reviewer]
  EV -->|clear & auto_decide_clear| AP[Policy Gate & SQLite WAL]
  R --> D[Coordinator: Decide]
  D --> AP
  AP -->|ACCEPT / REJECT / BRANCH / STOP| H

  P3[Phase 3: Hardware World Model] -. prior & OOD .-> E
  P4[Phase 4: Causal Hypothesis Graph] -. dedup & mechanism .-> H
  P5[Phase 5: Research Memory] -. scoped experiences .-> H
  P6[Phase 6: Gated RSI Meta-Loop] -. promoted policy .-> E
```

---

## Trace Viewer UI (`Phase N1`)

ResearchLoop includes a zero-dependency, strictly read-only web UI ([`tools/traceview/`](tools/traceview/)) that inspects any SQLite `state.db` (`mode=ro` + `PRAGMA query_only=ON`) and exports self-contained offline HTML traces.

### Run Overview & Multi-Harness Attribution
![Trace Viewer Overview](docs/assets/traceview-overview.png)
*Open-code GPU run (`attn-adaptive-4`) mixing 3 independent ACP harnesses: Antigravity (Coordinator), Claude Agent (Engineer), and Codex (Reviewer).*

### Metro-Map Harness Flow, Human Gate & Compressed Timeline
![Trace Viewer Harness Flow and Timeline](docs/assets/traceview-flow.png)

### Phase 9 (`researchloop_v2`) with Memory Recall, RSI Pins & `param_file` Fast-Path
![Trace Viewer Phase 9 Flow](docs/assets/traceview-phase9.png)

> **Why does the Phase 9 screenshot show only one `orca` lane (and no `engineer`)?**  
> Multi-harness per-role routing is completely intact (as shown in the first two screenshots). In Phase 8 & 9 benchmarks, we intentionally pinned every active role to a single `orca (Codex)` harness so the comparison against solo `Orca` and `autoresearch` isolates **system/runtime differences rather than model differences**. Additionally, enabling `benchmark.param_file` handles pure `tunable_params` JSON commits deterministically (`0` Engineer calls); any task requiring code edits automatically dispatches `roles.engineer`.

```bash
# Python stdlib only (no uv/runtime deps needed); auto-discovers ~/.local/state/researchloop or accepts repeatable --db PATH
python3 tools/traceview/traceview.py runs
python3 tools/traceview/traceview.py serve --port 8765
python3 tools/traceview/traceview.py export --db ~/.local/state/researchloop/<project> --run <RUN_ID> -o trace.html
```

---

## Iterative Evolution Path (Phase 1 → Phase 12)

Every phase lives behind opt-in config flags, keeps its own Architecture Decision Record (ADR), and publishes **both positive and negative experimental results**.

| Phase | Focus | Key Additions | Verification & Honest Takeaways | Docs |
|---|---|---|---|---|
| **Phase 1** (M0–M3) | **Reliable Runtime** | SQLite WAL state machine, detached GPU supervisor (`nvidia-ml-py` UUID locks, process-group cleanup), protected paths, ACP v1 & Stably Orca adapters | Real GPU execution + verified cross-harness runs (`Antigravity → OpenCode/Codex/Claude`, `Orca → Codex`) | [ADR-0001](docs/ADR-0001-architecture.md) |
| **Phase 2** | **Evidence Loop** | `adaptive_v1`: fidelity ladder, ABBA paired sequential tests, `(E[ΔU]+λI)/(ε+C)` scoring, Thompson-sampled review routing, anti-thrash | Cuts regressions & metric bugs, 4–9× fewer reviews; **negative:** costs ~2.4× GPU/candidate vs `linear_v1` on simple tasks | [ADR-0002](docs/ADR-0002-evidence-loop.md) · [Results](docs/phase2/RESULTS.md) |
| **Phase 3** | **Hardware World Model** | Empirical device profiles, structural host-launch model (`hwm-3.1`), residual intervals, OOD flags | 7.1% test MAPE vs 22.8% static roofline; catches 12/12 OOD extrapolations | [ADR-0003](docs/ADR-0003-hardware-world-model.md) · [Results](docs/phase3/RESULTS.md) |
| **Phase 4** | **Causal Hypothesis Graph** | Typed claims (`proposed` → `supported`/`refuted`), 2×2 factorials, active discrimination | Graph search beats MCTS (+7.65 pts at tight budget); **limit:** at 2× budget MCTS catches up (−1.6 pts) | [ADR-0004](docs/ADR-0004-causal-hypothesis-graph.md) · [Results](docs/phase4/RESULTS.md) |
| **Phase 5** | **Research Memory** | Scoped, falsifiable experiences with counterexamples & declarative transfer probes | +7.76 pts over no memory; warns on 5/6 refuted targets; probes rarely pay on same GPU | [ADR-0005](docs/ADR-0005-research-memory.md) · [Results](docs/phase5/RESULTS.md) |
| **Phase 6** | **Gated RSI** | `researchloop rsi`: external meta-loop tuning Phase 2 policy params under a sealed promotion & canary gate | +0.97 pts (+1.52 unseen family) with 0 false promotions; **limit:** saturates in 1–4 steps, break-even ~1.2×10⁵ tasks | [ADR-0006](docs/ADR-0006-recursive-self-improvement.md) · [Results](docs/phase6/RESULTS.md) |
| **Phase 7** | **ResearchLoopBench (`rlbench-1`)** | Frozen `rlbench-contract-1` contracts, missing-safe ledger, KM/RMST censoring, oracle scoring across 6 real GPU + 5 sim tasks | 43/47 pre-registered tests pass; exposes small-fidelity traps & budget reversals | [ADR-0007](docs/ADR-0007-researchloopbench.md) · [Results](docs/phase7/RESULTS.md) |
| **Phase 8** | **Whole-System Benchmark (`rlbench-1`)** | Head-to-head vs **Orca alone** and **autoresearch** using same Codex workers on RTX 3070 Ti (`n=5–6`) | **Did not outperform:** `autoresearch` won on AUC (+14.0, Holm `p=0.006`) with 3–4× fewer tokens and 5–8× faster wall time. Yet ResearchLoop's Reviewer caught a real cross-call CUDA race in `system-offload` (192–199/200 wrong calls) missed by both references and the oracle | [ADR-0008](docs/ADR-0008-whole-system-benchmark.md) · [Results](docs/phase8/RESULTS.md) |
| **Phase 9** | **`researchloop_v2` + `rlbench-2`** | Adaptive multi-knob coordinator prompt, `param_file` fast-path (0 Engineer calls), `review_in_repo`, `auto_decide_clear`. The strong-effect shortcut was off in the 4 high-confounding GPU tasks (`rlbench-2`) | On RTX 3070 Ti (`n=4`, all 3 arms pinned to `Orca + Codex` for controlled comparison; RTX A2000 not dispatched at 9% weekly Codex quota): beats `orca` (utility **+10.55**, AUC **+33.37**, GPU-s **−64.3 s**); matches `autoresearch` GPU-s (`60.7` vs `60.1`), cuts AUC deficit in half (`−6.73`, Holm `p=0.425` n.s.), holds **0.00** false accepts vs `0.75/run`. **Remaining gap:** cold multi-session wall/token cost and Reviewer `concerns` pausing `stochastic-gpu-train` | [Results](docs/phase9/RESULTS.md) · [rlbench-2](benchmarks/rlbench2/README.md) |
| **Phase 10** (demo) | Evidence and budgets | Bounded patience, full first measurement, statistical confirmation and ACP coordinator continuation | Across two tasks, one run per setting, final scores held while combined wall time fell 37% and GPU time fell 18%. A separate exploration hint improved training utility from 77.74 to 83.87 at a cost of 85 extra seconds. All changes are opt-in. | [Configuration](docs/ADR-0009-evidence-efficiency.md) · [Results](docs/phase10/RESULTS.md) |
| **Phase 11** (demo) | Open language model training | Agents edit a small decoder trained from scratch on WikiText-103. Follow decisions with `researchloop journal` and draft from a snapshot with `researchloop paper`. | Two full pairs favored the first edit by 8.80% on validation BPB. The second edit was inconclusive. | [Run guide](docs/phase11/README.md) · [Results](docs/phase11/RESULTS.md) · [Writing sample](docs/phase11/paper/manuscript.md) |
| **Phase 12** (demo) | Plant phenology | Codex proposes, Claude implements and Antigravity reviews. CUDA fits response models before transfer evaluation. | On 42 site-years in new cells and later years, error fell from 11.31 to 6.46 days. Only one prediction changed when chilling was removed in this example. | [Protocol](docs/phase12/README.md) · [Results](docs/phase12/RESULTS.md) · [Writing sample](docs/phase12/paper/manuscript.md) |
| **Phase N1** *(non-system)* | **Trace Viewer UI** | Stdlib-only read-only web UI + standalone HTML export + metro-map harness flow | 13 isolation/API tests pass; verified on real multi-harness & Phase 9 runs | [N1 Spec](docs/roadmap/N1_trace_viewer.md) |

---

## Design Boundaries, Applicability & Engineering Details

### 1. When to Use ResearchLoop vs. a Single Greedy Agent (`autoresearch` / `Orca`)

| Workload Regime | Recommended Approach | Why (Measured Evidence) |
|---|---|---|
| **Small knob space (≤ 15 configs), high SNR, low risk** | Single strong coding agent (`autoresearch`) | 1 warm session (95% cache hit), ~80–160 s wall time, reaches same final config at 3–4× lower token cost (Phase 8). |
| **Noisy measurements (CV ≥ 2%), many near-tied decoys** | **ResearchLoop (`researchloop_v2`)** | Paired sequential testing held **0.00** false accepts on `noisy-dynamic-mlp` while `autoresearch` committed **3 false accepts** (Phase 9). |
| **Open-code edits, async CUDA / concurrency / metric-gaming risk** | **ResearchLoop (`researchloop_v2`)** | `protected_paths`, `frozen_files`, and independent cross-model `Reviewer` catch bugs fast evaluators miss (Phase 8 `system-offload` race). |
| **Unattended long runs on noisy ML training** | `researchloop_v2` *(caveat below)* | `validate_decision()` currently pauses `ACCEPT + concerns` as `NEEDS_HUMAN` by default. Phase 10 can request bounded remeasurement and fresh review for explicitly statistical concerns. |

### 2. Security, Permission & Isolation Boundaries

- **Git worktrees provide version isolation, not an OS security sandbox.** ACP permission policies (`PermissionPolicy`) mediate tool calls routed through `session/request_permission`, and `AcpAdapter` confines `fs/*` requests to declared roots. Internal agent tools that bypass ACP are not OS-jailed.
- **Orca approval isolation:** Orca workers run under their underlying CLI's approval settings rather than ResearchLoop's ACP policy; ResearchLoop's **post-task main-checkout guard** (`repo_modified_by_agent`), `protected_paths` diff check, and `frozen_files` SHA-256 verification still enforce measurement integrity.
- **Process cleanup boundary:** Experiments run in their own session/process group under `supervisor.py`. Timeout/cancel sends `SIGTERM` → `SIGKILL` to the process group and all observed descendants. A child calling `setsid()` outside the observed process tree can escape cleanup; full cgroup containment (`systemd-run --user --scope`) is future work.
- **Fast-path vs. code edits:** `benchmark.param_file` only handles pure `tunable_params` JSON commits (never `revise` mode, never paths matching `protected_paths`, never `..`/absolute paths). Any code edit automatically falls back to the `Engineer` harness.
- **Trace Viewer isolation:** `tools/traceview/` has zero imports from `researchloop`, uses Python stdlib only, opens SQLite with `mode=ro` + `PRAGMA query_only=ON`, confines file reads to the DB's state directory, HTML-escapes untrusted agent strings, and binds `127.0.0.1` by default (no authentication; never expose publicly).

### 3. Statistical, Cost-Accounting & Session Boundaries

- **Missing ≠ Zero (`Ledger`):** Token and USD budgets are enforced only when harnesses report usage. Unreported metrics stay `missing` (`None`), never coerced to zero (`src/researchloop/bench/ledger.py`).
- **Pair counts.** The strong-effect shortcut requires two own pairs. The ordinary test can accept a single pair using pooled variance. Set `evidence.stats.min_own_pairs_accept: 2` to enforce the floor on both paths.
- **Session overhead.** Phase 9 averaged 574 seconds per run on Orca + Codex. Phase 10 adds optional ACP coordinator continuation via `agents.reuse_coordinator_session`. Orca dispatch is unchanged.
- **Single-node scheduler:** Whole-GPU exclusivity via NVML UUIDs in SQLite `BEGIN IMMEDIATE` transactions; no multi-node scheduling, preemption, or MIG/time-slicing.

### 4. Environment & Reproducibility Details

- **External GPU Python:** Benchmark contracts decouple the runtime (`uv`, Python ≥ 3.11) from PyTorch+CUDA via `RL_BENCH_PYTHON` (override when running on another machine; defaults to the workstation env in `src/researchloop/bench/real.py`).
- **Frozen Phase 8 integrity:** `docs/phase8/prereg-hashes.txt` locks 38 in-repo files (`rlbench-1`, `src/researchloop/bench/`, `adapters/orca.py`, Phase 8 scripts/docs) plus 2 local `~/rlbench8/` artifacts (40 entries total) via SHA-256 and is verified in CI.

---

## Quick Start

### Install

```bash
git clone https://github.com/YichengDuan/research-A-loop.git
cd research-A-loop
uv sync                      # Python >= 3.11; deps: pydantic, typer, pyyaml, psutil, nvidia-ml-py
uv run researchloop --help
```

### Zero-LLM / Zero-GPU Smoke Run

```bash
examples/setup_example.sh toy-cpu /tmp/toy-cpu
uv run researchloop doctor -c /tmp/toy-cpu/researchloop.yaml
uv run researchloop run    -c /tmp/toy-cpu/researchloop.yaml
uv run researchloop report -c /tmp/toy-cpu/researchloop.yaml
```

### Try Phase 10 on CPU (uses ACP quota)

With Codex ACP installed and signed in, run the [complete example](examples/toy-cpu/researchloop-acp.yaml). The default mock example stays offline.

```bash
demo=$(mktemp -d)
examples/setup_example.sh toy-cpu "$demo/repo"
uv run researchloop run -c "$demo/repo/researchloop-acp.yaml"
uv run researchloop report -c "$demo/repo/researchloop-acp.yaml"
```

### Opt-in `researchloop_v2` Fast Config Snippet

```yaml
# Opt-in overlay merged into a full researchloop.yaml (which also requires harnesses, roles, metrics).
# All v2 fields default to false / null so Phase 1–8 behavior stays unchanged when omitted.
project:
  name: my-gpu-opt
  review_in_repo: true             # avoid per-worktree discovery delay for read-only review

research:
  goal: Minimize seconds_per_step subject to accuracy constraints
  auto_decide_clear: true          # skip LLM decide call on unambiguous outcomes

benchmark:
  command: ["{python}", "{repo}/bench/bench.py"]
  param_file: rl_candidate.json    # deterministic commit fast-path for pure knob changes

evidence:
  policy: adaptive_v1
  stats:
    pairing: promotion
    alpha: 0.075
    min_df_accept: 2
    strong_effect_min_df: 1        # optional shortcut, off in the published Phase 9 runs
    strong_effect_sigma: 8.0
```

---

## Real Harnesses (ACP & Orca)

Roles (`coordinator`, `engineer`, `reviewer`) bind independently to any named harness in `harnesses:`, so you can mix ACP and Orca agents freely per role (or pin all roles to a single harness such as `orca-codex` for controlled benchmarks).

```yaml
harnesses:
  antigravity:
    type: acp
    options: {command: [agy, acp], session_config: {mode: default}}
  claude:
    type: acp
    options: {command: [claude-agent-acp], session_config: {mode: default}}
  opencode:
    type: acp
    options:
      command: [/opt/OpenCode/resources/opencode-cli, acp]
      inject_files: {opencode.json: {permission: {bash: ask, edit: ask, webfetch: ask}}}
  codex:
    type: acp
    options: {command: [codex-acp], session_config: {mode: read-only}, harness_sandbox: read-only}
  deepseek:    {type: acp, options: {command: [dsh, --profile, acp]}}
  orca-codex:  {type: orca, options: {agent: codex}}

roles:
  coordinator: {harness: antigravity}
  engineer:    {harness: claude}
  reviewer:    {harness: codex}   # optional: evidence.routing.reviewer_pool enables Thompson-sampled multi-reviewer routing
```

See [docs/compatibility.md](docs/compatibility.md) for verified harness/OS combinations and permission mediation details.

---

## Benchmarks (`rlbench-1` & `rlbench-2`)

- **`benchmarks/rlbench1/`** (Phase 7–8, frozen): 6 real GPU tasks + 5 simulated suites (small knob spaces, large SNR).
- **`benchmarks/rlbench2/`** (Phase 9): 4 high-confounding real GPU tasks (24–36 configs): `noisy-dynamic-mlp` (36), `epistatic-tiled-attn` (32), `stochastic-gpu-train` (36), and `system-offload-v2` (24).

`--check`, `smoke`, and `oracle` cost **0 LLM tokens**. Live agent benchmark `run` comparisons require a running `orca-ide serve` daemon and pin all arms to the same `Codex` backend for controlled comparison (see [docs/phase9/RESULTS.md](docs/phase9/RESULTS.md)).

```bash
export RL_BENCH_PYTHON=/path/to/torch-cuda/bin/python
uv run python scripts/phase9_contracts.py --check
uv run python scripts/phase9_system.py smoke --device rtx3070ti
uv run python scripts/phase9_system.py oracle --suite rlbench2 --device rtx3070ti --rounds 3 --levels 4
```

---

## CLI Reference

| Command | Purpose |
|---|---|
| `researchloop init` / `doctor` | Generate starter config; check git, SQLite, NVML/GPUs, Orca & ACP handshakes |
| `researchloop run` / `status` / `report` | Drive run, inspect budgets/iterations, render Markdown report |
| `researchloop journal -c CONFIG --watch -o JOURNAL.md` | Follow measurements, reviews, pauses and operator decisions in Markdown |
| `researchloop paper -c CONFIG --prepare-only -o preview` | Export evidence to a fresh directory offline. Omit `--prepare-only` to send selected records to Antigravity and use agent quota. Optionally supply `--study` and `--skill`. Verify the draft before reuse. Writing cannot change experiment decisions. |
| `researchloop pause` / `resume` / `stop` | Lifecycle control and `NEEDS_HUMAN` resolution |
| `researchloop experiment` / `scheduler` | Standalone GPU queue management & crash recovery |
| `researchloop evidence traces/replay/simulate` | Inspect decision traces, replay policies offline, run simulated studies |
| `researchloop hw discover/calibrate/collect/fit/predict/diagnose` | Phase 3 hardware profiling, residual fitting & bottleneck diagnosis |
| `researchloop graph` / `memory` / `rsi` / `bench` | Phase 4–7 causal graph, research memory, gated RSI & benchmark protocol |
| `python3 tools/traceview/traceview.py serve/export` | Phase N1 read-only web Trace Viewer & standalone HTML exporter |

---

## Testing

```bash
uv run pytest -q -m "not gpu and not harness"                      # offline tests, no live agents or GPU
uv run pytest -q                                                   # also runs 1 real-GPU e2e test if an idle NVIDIA GPU + PyTorch env exist, else skips
uv run pytest tools/traceview -q                                   # 13 pass (Trace Viewer isolation & API)
RL_BENCH_PYTHON=/path/to/torch-cuda/bin/python uv run pytest -m gpu # Real GPU scheduler tests
RL_REAL_HARNESS=1 uv run pytest -m harness -s                      # Real ACP harnesses (spends tokens)
RL_REAL_ORCA=1 uv run pytest -m harness -s tests/test_real_orca.py # Real Orca worker (spends tokens)
```

---

## Repository Structure

```text
├── .github/workflows/      # Offline tests, contract and hash checks, tagged releases
├── benchmarks/
│   ├── rlbench1/           # Phase 7-8 benchmark contracts, kernels, evaluators (frozen)
│   └── rlbench2/           # Phase 9 high-confounding GPU benchmark suite
├── docs/                   # ADRs (0001-0009), compatibility matrix, assets, Phase 2–12 results
├── examples/               # Runnable toy-cpu, torch-gpu, attn-gpu, bottleneck-gpu, hw-probe, mini-gpt and phenology examples
├── scripts/                # Phase 2–12 study drivers, contract generators & analyzers
├── src/researchloop/       # Core runtime, adapters (ACP/Orca/Mock), evidence, hwmodel, hypgraph, memory, rsi, bench
├── tests/                  # Runtime, scheduler, e2e, benchmark & v2 improvement tests
└── tools/traceview/        # Phase N1 standalone read-only Trace Viewer UI & tests
```

---

## Citation

GitHub automatically exposes one-click **APA** and **BibTeX** export in the right-hand **"Cite this repository"** sidebar via [`CITATION.cff`](CITATION.cff). If you use ResearchLoop, `rlbench-1` / `rlbench-2`, or the Trace Viewer in academic or engineering work, please cite:

```bibtex
@software{duan2026researchloop,
  author       = {Duan, Yicheng},
  title        = {{ResearchLoop}: A Lightweight, Recoverable, Harness-Agnostic Runtime for Autonomous Research Experiment Loops},
  year         = {2026},
  version      = {0.2.0},
  license      = {MIT},
  url          = {https://github.com/YichengDuan/research-A-loop}
}
```

> Plain text: Duan, Y. (2026). *ResearchLoop: A Lightweight, Recoverable, Harness-Agnostic Runtime for Autonomous Research Experiment Loops* (Version 0.2.0) [Software]. `https://github.com/YichengDuan/research-A-loop`

---

## Acknowledgments

ResearchLoop is an independent open-source project that builds upon open protocols and tooling while drawing architectural inspiration from — or evaluating directly against — prior work across autonomous experimentation, GPU kernel optimization, and agent self-improvement. Full phase-by-phase reading notes and prior-art matrices are maintained in [`docs/roadmap/08_references_en.md`](docs/roadmap/08_references_en.md).

- **Autonomous Research Loops & Trusted Experiment Kernels (Phases 1–2, 8–9):**
  - [autoresearch](https://github.com/karpathy/autoresearch) (Andrej Karpathy) — minimalist `program.md` keep-or-revert loop and fixed experiment budgets, reproduced at protocol level as a head-to-head benchmark arm in Phases 8–9.
  - [pi-autoresearch](https://github.com/davebcn87/pi-autoresearch) — lightweight experiment-loop ergonomics, backpressure, anti-thrash controls, and verification-gated keep rules informing Phase 2 and Phase 8 comparisons.
  - [Outerloop](https://github.com/outerloop-science/outerloop) — trusted research kernel separation, independent evaluation boundaries, and budget governance motivating ResearchLoop's runtime-vs-proposal split.
  - *Recovering Wasted Compute in Autoresearch Agents* ([arXiv:2608.10424](https://arxiv.org/abs/2608.10424), [code](https://github.com/tingtang2/autoresearch-compute-recovery)) — analysis of repeated failures and wasted search budget informing Phases 2, 4, and 5.
- **Agent Interoperability Protocols & Harnesses (Phases 1, 8–9):**
  - [Agent Client Protocol (ACP)](https://agentclientprotocol.com) ([GitHub](https://github.com/agentclientprotocol)) — open JSON-RPC stdio protocol enabling ResearchLoop's harness-agnostic `AcpAdapter` and per-role permission mediation across Antigravity (`agy acp`), Claude Code (`@agentclientprotocol/claude-agent-acp`), Codex (`@agentclientprotocol/codex-acp`), OpenCode (`opencode-cli acp`), and DeepSeek Harness (`dsh --profile acp`).
  - [Stably Orca](https://github.com/stablyai/orca) — headless worker supervision and worktree orchestration integrated via `OrcaAdapter` and evaluated as a solo reference arm in Phases 8–9.
- **Hardware-Guided Optimization, Hypothesis Search & Gated Self-Improvement (Phases 3–6):**
  - [KernelAgent](https://github.com/meta-pytorch/KernelAgent) & [AutoKernel](https://github.com/RightNow-AI/autokernel) ([arXiv:2603.21331](https://arxiv.org/abs/2603.21331)) — hardware-feedback-guided GPU kernel optimization and profiling-driven bottleneck analysis (Phase 3).
  - [Arbor](https://arxiv.org/abs/2606.11926), [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) ([arXiv:2509.19349](https://arxiv.org/abs/2509.19349)), & [AlphaEvolve](https://docs.cloud.google.com/gemini/enterprise/docs/alphaevolve/developer-guide/architecture-and-workflows) — hypothesis-tree refinement, parent sampling, and multi-stage candidate evaluation (Phases 2, 4, 6).
  - *Recursive Self-Improvement of AI Research Agents* ([AIDE²](https://arxiv.org/abs/2609.26457)), [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954), & Anthropic's [*When AI Builds Itself*](https://www.anthropic.com/institute/recursive-self-improvement) — held-out promotion verification and safeguards against self-referential overfitting (Phase 6; see [ADR-0006](docs/ADR-0006-recursive-self-improvement.md)).
- **Core Open-Source & Systems Infrastructure:**
  - Built on [uv](https://github.com/astral-sh/uv), [Pydantic](https://github.com/pydantic/pydantic), [Typer](https://github.com/fastapi/typer), [PyYAML](https://github.com/yaml/pyyaml), [psutil](https://github.com/giampaolo/psutil), [SQLite](https://www.sqlite.org/), [PyTorch](https://pytorch.org/), and [NVIDIA NVML](https://docs.nvidia.com/deploy/nvml-api/) (`nvidia-ml-py`).

> **Disclaimer:** External projects, protocols, and publications listed above are cited solely as technical references, interoperability targets, or benchmark baselines. ResearchLoop is developed independently and is not affiliated with or endorsed by their respective authors or organizations.

---

## License

Released under the [MIT License](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.
