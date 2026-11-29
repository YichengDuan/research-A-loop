# Phase 4 pre-registration: causal hypothesis graph (M4.0–M4.3, M4.4 partial)

Written 2026-11-27 and committed **before** any confirmatory simulation seed or confirmatory real GPU
measurement existed. Roadmap: [../roadmap/04_phase4_causal_hypothesis_graph.md](../roadmap/04_phase4_causal_hypothesis_graph.md).
Design: [../ADR-0004-causal-hypothesis-graph.md](../ADR-0004-causal-hypothesis-graph.md) (written with the results).

## 1. What was used for development

- Simulation seeds **0–199** (dev). The strategies, belief weights and world generators were changed while
  looking at these seeds: the dominant-mechanism belief was switched to a Dirichlet Monte Carlo and the
  hardware-prior concentration lowered from 6 to 2 (it made 22% of campaigns claim a wrong dominant mechanism);
  the combination strategy got pooled main effects; a "sequential confirm" variant was tried and dropped
  (dominated). Dev results: [dev/summary.md](dev/summary.md).
- Real GPU: one pilot sweep on GPU 0 (A2000) of the three bottleneck cases × four candidates, single runs,
  to choose case parameters. It showed run-to-run noise of up to ~10%, so the confirmatory protocol uses
  warmup 10 / repeats 30 and paired, order-alternated replicates. No pilot of the factorials was run.

## 2. Confirmatory simulation

Seeds **10000–10499** (500 worlds per study), code at the commit that adds this file, evaluated by
`scripts/phase4_study.py --seeds 10000:10500 --out docs/phase4/results`. All differences are paired over
worlds (common random numbers); CIs are 95% percentile bootstrap (4000 resamples, seed 7).

| Test | Hypothesis | Rule | Predicted (dev) |
|---|---|---|---|
| A1 | H4.2 | cost to correct support, active − predicted-gain choice: CI < 0 | pass (−0.97) |
| A2a/b | H4.2 | same vs round robin / random: CI < 0 | pass |
| A3 | rules | wrong-conclusion rate of active ≤ 0.05 | uncertain (0.035) |
| A4 | rules | unforeseen-cause worlds: wrong rate active − active without catch-all: CI < 0 | pass |
| B1 | H4.3 | final utility, interaction-aware − blind merge: CI > 0 | pass (+0.026) |
| B2 | H4.3 | degradation rate, interaction-aware − blind merge: CI < 0 | **fail** (0.000) |
| B3 | H4.3 | final utility, interaction-aware − same without interaction estimates: CI > 0 | uncertain (+0.004) |
| B4 | — | final utility, interaction-aware − greedy sequential merge: CI > 0 | **fail** (−0.032) |
| C1a/b | H4.1 | final gain, graph − linear / equal-budget hypothesis tree: CI > 0 | pass |
| C2a–d | H4.1 | final gain, graph − random / greedy / MCTS / evolution: CI > 0 | pass |
| C3 | H4.1 | repeat ratio graph < linear | pass (by construction: dedup) |
| C4a/b | ablation | graph − no mechanism relations / no hardware prior: CI > 0 | pass |
| C4c–f | ablation | graph − no info gain / no interaction / no conditions / no dedup: CI > 0 | uncertain |
| C5 | false pruning | graph prunes 0 feasible candidates; ban-on-shared-failure prunes > 0 | pass |
| C6 | rules | campaigns with a wrong dominant-mechanism claim (p ≥ 0.9) ≤ 0.15 | uncertain (0.09) |
| C7 | budget curve | gain after 25% of the budget, graph − MCTS: CI > 0 | pass |

## 3. Known limits of the simulation (stated in advance)

The worlds are built by us around the mechanisms the graph policy models (time shares, Amdahl, shared
preconditions, rephrased duplicates). A win in C is therefore evidence that the implementation exploits that
structure correctly, not that real research problems have it. The hardware prior in C is a noisy copy of the
true shares (log-sd 0.5); its large effect (C4b) is an assumption about Phase 3's usefulness, not a measurement.

## 4. Confirmatory real checks (M4.1 / M4.2 on this workstation)

Protocol: `scripts/phase4_real.py --work <dir> --out docs/phase4/real/results.json`, both GPUs (A2000 Laptop,
RTX 3070 Ti), every measurement through the Phase 1 scheduler behind the Phase 3 idle gate, every design
cell a git commit. Cases, interventions and per-hypothesis predictions: [real/cases.json](real/cases.json).
Evaluated by `scripts/phase4_study.py --real ...`.

| Test | Rule | Predicted |
|---|---|---|
| M | manipulation check per case × GPU: designed intervention ≥ 25%, the other two within ±10% (median paired effect); failing cases are excluded from D1/D2 and reported | uncertain |
| D1 | active discrimination supports the designed cause in every verified case; no wrong support in any case | pass |
| D2 | active needs ≤ 2 measured interventions per verified case on average | pass |
| F1 | fp16 × TF32 (examples/torch-gpu), each GPU: log-utility verdict antagonism; proposal keep_best_single with fp16 (cell 10); blind additive prediction ≥ 5 points above the measured 11 cell | pass |
| F2 | pinned copy × fused chain (examples/bottleneck-gpu, xfer 64 MB, 300 ops), each GPU: raw-latency interaction CI contains 0 (additive in time) while the log-utility verdict is synergy; proposal merge_and_retest | uncertain |
| G | every supported/refuted claim recorded from the real runs cites experiment ids | pass |

F2 is included to show the roadmap's warning that the sign of an interaction depends on the utility scale:
two independent time savings are additive in seconds and therefore super-additive in −ln(latency).

## 5. Not covered (M4.4)

No H3 video-generation task and no LLM-agent campaign with the graph enabled are run in this round; the graph
is exercised inside the loop only with mock agents (tests). Those remain unverified.
