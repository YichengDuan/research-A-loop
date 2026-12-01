# References — Related Work & Source-Reading Roadmap

[English](08_references_en.md) | [简体中文](08_references.md)

> **Scope note:** Links and external systems listed below originate from literature scoping and public documentation review; **not every URL, latest version, benchmark claim, or license was re-verified online at packaging time**. Before starting any phase, re-check the upstream papers, official repositories, pinned commits/versions, licenses, and exact reproduction conditions. Prior works are cited solely as technical references, interoperability targets, or benchmark baselines, and unverified public results are never used to claim superiority for ResearchLoop.

| Reference | URL | Reading Focus | Phase |
|---|---|---|---|
| Agent Client Protocol (ACP) | https://agentclientprotocol.com | JSON-RPC stdio protocol, session modes, tool permission mediation | 1 |
| Orca | https://github.com/stablyai/orca | Harness integration, headless workers, worktrees, orchestration | 1, 8–9 |
| Orca orchestration | https://orca.dev/docs/cli/orchestration | CLI capabilities, worker task lifecycle | 1 |
| Outerloop | https://github.com/outerloop-science/outerloop | Trusted research kernel, independent evaluation, budgets, syscalls | 1–2 |
| Outerloop site | https://outerloop.science/ | System architecture and research positioning | 1–2 |
| pi-autoresearch | https://github.com/davebcn87/pi-autoresearch | Hooks, backpressure, anti-thrash controls, context rotation | 2, 8 |
| autoresearch | https://github.com/karpathy/autoresearch | Minimalist Keep-or-Revert loop and fixed experiment budgets | 2, 8–9 |
| KernelAgent | https://github.com/meta-pytorch/KernelAgent | Hardware-guided feedback, multi-agent kernel optimization & correctness | 3 |
| KernelAgent blog | https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/ | Hardware performance feedback architecture | 3 |
| AutoKernel | https://github.com/RightNow-AI/autokernel | Model-level profiling and operator optimization | 3 |
| AutoKernel paper | https://arxiv.org/abs/2603.21331 | System design and evaluation | 3 |
| Arbor | https://arxiv.org/abs/2606.11926 | Hypothesis Tree Refinement, Coordinator / Executor separation | 4 |
| ShinkaEvolve | https://github.com/SakanaAI/ShinkaEvolve | Parent sampling, novelty pressure, model selection | 2, 4, 6 |
| ShinkaEvolve paper | https://arxiv.org/abs/2509.19349 | Program evolution and sample efficiency | 4 |
| AlphaEvolve | https://docs.cloud.google.com/gemini/enterprise/docs/alphaevolve/developer-guide/architecture-and-workflows | Candidate database, multi-stage evaluation, asynchronous search | 4 |
| Recovering Wasted Compute in Autoresearch Agents | https://arxiv.org/abs/2608.10424 | Repeated failures, search budgets, wasted-compute analysis | 2, 4, 5 |
| Compute recovery code | https://github.com/tingtang2/autoresearch-compute-recovery | Reproducible mechanisms and ablations | 2, 4 |
| Recursive Self-Improvement of AI Research Agents (AIDE²) | https://arxiv.org/abs/2609.26457 | Self-improvement under held-out task evaluation | 6 |
| Darwin Gödel Machine | https://arxiv.org/abs/2505.22954 | Archive of self-modified agents, empirical validation | 6 |
| When AI Builds Itself (Anthropic) | https://www.anthropic.com/institute/recursive-self-improvement | Safeguards and risk framing for recursive self-improvement | 6 |
| NVIDIA NVML | https://docs.nvidia.com/deploy/nvml-api/ | GPU discovery and device telemetry | 1, 3 |
| Nsight Systems | https://docs.nvidia.com/nsight-systems/ | Timeline tracing, compute/communication overlap | 3 |
| Nsight Compute | https://docs.nvidia.com/nsight-compute/ | Kernel metrics and hardware performance counters | 3 |

## Further Literature Topics (Not Yet an Exhaustive Survey)

- **P2 (Evidence Loop):** multi-fidelity Bayesian optimization, value of information, sequential experimental design, best-arm identification, cost-aware model routing, confidence calibration; check KernelBrain, AutoProfiler, and related recent systems.
- **P3 (Hardware World Model):** Roofline modeling, resource-constrained DAG scheduling, GPU performance modeling, learned cost models, cross-device calibration, active profiling, KernelPro.
- **P4 (Causal Hypothesis Graph):** causal discovery, interventional experiment design, factorial design, interaction-aware combinatorial search, hypothesis tree refinement, MCTS, evolutionary search.
- **P5 (Research Memory):** agent memory, case-based reasoning, provenance tracking, scientific knowledge graphs, continual learning, cross-model latent/KV-cache transfer, applicability-aware retrieval.
- **P6 (Gated RSI):** automated algorithm design, meta-learning, self-improving agents, held-out evaluation, adaptive overfitting, reward hacking, safe policy promotion.

## Source-Reading Order

Outerloop → pi-autoresearch → KernelAgent → AutoKernel → Arbor → ShinkaEvolve → AIDE². Read for specific mechanisms rather than wholesale copying; for each system, record concrete files, commits, inputs/outputs, algorithms, resource complexity, licenses, reproducibility, and concrete differentiation opportunities.

## Novelty & Prior-Art Checks

Before starting each research phase, complete an independent prior-art matrix covering: existing methods, overlaps, genuinely new mechanisms, falsifiable predictions, required controls, and limitations. If an existing method already fully covers a novelty claim, revise the subsequent research question rather than altering a frozen prior phase.
