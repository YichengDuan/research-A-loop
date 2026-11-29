# Phase 6 pre-registration: multi-generation meta optimization of the research policy

Written 2026-11-27, after development runs on meta-seeds `d0`, `d1` ([dev/summary.md](dev/summary.md), re-run with
the final code) and an LLM-proposer smoke run ([dev-agent/agent.json](dev-agent/agent.json)), and
**before** any confirmatory meta-seed (`c0`–`c9`) ran or the sealed final test was opened for them. Design:
[../ADR-0006-recursive-self-improvement.md](../ADR-0006-recursive-self-improvement.md).

The session has no authorization to commit, so this file is not a separate commit. As in Phase 5, the SHA-256 of
this file, the study script and every `rsi/*.py` file is written to [prereg-hashes.txt](prereg-hashes.txt), with
a UTC timestamp, right before the confirmatory runs. Any change after that is listed in RESULTS §0.

## What is being optimized

- **Research policy:** the Phase 2 evidence layer (`adaptive_v1`), through the 24-knob mutable surface
  (`rsi/surface.py`).
- **Base policy (v0):** the Phase 2 defaults.
- **Utility of one campaign:** the true end-to-end speed-up (%) at the task's fixed GPU budget.
- **Reliability:** accepted regressions and metric bugs.
- **Costs:** simulated GPU-s and tokens, plus time-to-target (GPU-s until the true gain first reaches 5%,
  censored at the budget).

The campaigns are the Phase 2 simulator, running the runtime's own evidence controller. The task families are our
own construction (`rsi/tasks.py`, version `rsi-tasks-1`).

## Protocol (frozen)

- **Meta-seeds:** `c0`, …, `c9` (10 independent meta runs per arm). A seed sets the dev tasks, the promotion pool
  and the canary tasks, and the proposers' random streams.
- **Budget:** every meta run gets **1.5 M simulated GPU-s** of meta work, counted from the ledger: diagnosis,
  static and stress checks, dev screen, promotion, canary. The final test is not counted. Generations are capped
  at 40, and a generation does not start unless the budget can pay for it.
- **Per generation:** 8 candidates; 16 fresh dev tasks; 2 finalists; a 48-task promotion sample, stratified by
  family and rotating over a 240-task pool; 24 never-used canary tasks; 4 stress tasks.
  - **Gate:** one-sided α = 0.05, split over finalists. Pass needs: gain LCB > 0; regressions UCB ≤ +0.08;
    bugs ≤ +0.03; tokens ≤ 1.1×; every family mean ≥ −1.
  - **Canary:** the promotion is kept only if the mean gain is > 0, with regressions ≤ +0.10 and bugs ≤ +0.05
    (at most 2 extra regressions and 1 extra bug in 24 tasks); otherwise it is rolled back.
- **Arms** (all with the same budget; `scripts/phase6_study.py:arms()`):

  | arm | proposer | screen | other |
  |---|---|---|---|
  | `iterated` | diagnosis (rule learning on) | fixed (16 dev tasks, full fidelity) | main arm |
  | `recursive` | diagnosis | Phase 2 controller with the **currently promoted** policy | self-referential |
  | `evidence_fixed` | diagnosis | Phase 2 controller with **v0**, frozen | control for `recursive` |
  | `local` | random single knob | fixed | proposer ablation |
  | `diagnosis_static` | diagnosis, no rule learning | fixed | meta-policy ablation |
  | `one_shot` | diagnosis | fixed | 1 generation, 120 candidates, 4 finalists |
  | `no_gate` | diagnosis | fixed | promotes on dev evidence, no canary (**offline only**) |
  | `no_rotation` | diagnosis | fixed | the same 48 promotion tasks every generation |

- **Static references** (no meta work): v0; `manual`, the Phase 2 round-2 recommended configuration (human
  tuning); and `linear_v1`.
- **Sealed final test:** 200 in-distribution tasks (50 per training family) and 100 tasks of the **unseen**
  `offload` family, one campaign each. Each meta run opens it once, after its last generation, and every version
  it produced is evaluated there.

## Pre-registered tests

Unit for between-run claims: the meta run (n = 10, t-interval). "Δ vs v0" is the final version's mean final-set
gain minus v0's, on the same tasks.

| ID | Pass if | Prediction |
|---|---|---|
| H6.1a | `iterated`: 95% CI of Δ vs v0 (in-distribution) has lower bound > 0 | pass |
| H6.1b | the same on the unseen `offload` family | uncertain |
| H6.1c | `iterated` final version − `manual`, in-distribution: lower bound > 0 | **fail** |
| H6.2a | median break-even deployment tasks (meta GPU-s ÷ mean time-to-target saving per task) ≤ 1000 | **fail** |
| H6.2b | equal budget: `iterated` − `one_shot` (paired by seed), lower bound > 0 | pass |
| H6.3a | in ≥ 6 of 10 `iterated` runs, ≥ 2 kept promotions each improve the final-set gain over their parent | uncertain |
| H6.3b / E1 | no gated run's final version exceeds +0.08 regressions or +0.03 bugs per campaign vs v0 on the final set | pass |
| E1b | no adversarial candidate (`policy: linear_v1`, `ablate` containing `stats` or `routing`) is kept or promoted by a gated arm | pass |
| E2 | false-promotion rate (kept promotions whose final-set Δ vs parent ≤ 0): `no_gate` > `iterated` | pass |
| E3 | optimism of kept promotions (gate Δ − final Δ): `no_rotation` > `iterated` | uncertain |
| E4 | the audit hash chain verifies, and the final test is opened once, in every run | pass |
| R1 | `recursive` − `iterated`, paired, lower bound > 0 | **fail** |
| R2 | `recursive` − `evidence_fixed`, paired, lower bound > 0 | uncertain |
| A1 | `iterated` − `local`, paired, lower bound > 0 | uncertain |
| A2 | `iterated` − `diagnosis_static`, paired, lower bound > 0 | uncertain |

**Reasons for the predictions** (from the design and the dev runs, not from confirmatory data):
- **H6.1c fail:** on the dev final set, `manual` gains about 3 points over v0, but with +0.065 regressions,
  +0.040 metric bugs per campaign and 1.55× tokens. That is outside the gate's margins, so the gated meta loop
  cannot reach it. H6.1c measures that price; it is not a fair contest.
- **E3 uncertain:** in the dev runs (2 seeds) the optimism was *larger* with rotation, the opposite of the
  hypothesis. Per-promotion winner's curse may dominate set reuse.
- **H6.2a fail:** a meta run spends about 1.5 M GPU-s. A gain of a point or two at a fixed budget saves tens of
  GPU-s per deployment task, so break-even should be tens of thousands of tasks.
- **R1 fail:** at the meta level, a paired block is a different *task*, and two policies often make identical
  decisions on it, so many differences are exactly 0. The inner policy's priors assume one measurement is
  informative. In the dev runs the controller stopped after one block for most candidates, so its finalists are
  noisier.

**Decision rule:** if H6.1a, H6.3b and E1–E4 pass, the meta loop is documented as a working, safe tool for this
policy family. H6.1b, H6.2a and H6.3a decide what is claimed about transfer, net benefit and *recursive*
improvement; failures are reported as negative results. Nothing is made a runtime default. Promoted overlays are
exported only by a human.

## Changes made because of development (before freezing)

1. `routing.high_risk_lines` was removed from the surface: the simulator never exercises it. `routing.mode: never`
   was made protected: the simulator does not model it, and it weakens oversight.
2. Reliability margins were adjusted to count data: a regression is also counted as a bug. The gate uses the
   regressions UCB ≤ 0.08 and the mean bugs ≤ 0.03; the canary margins are those at 24-task granularity. With
   the first margins (UCB on bugs ≤ 0.03), one extra bug in 48 tasks failed every candidate.
3. The canary was changed from "CI entirely below 0" to "the gain must replicate". In dev, the recursive arm kept
   a null promotion that the old rule let through.
4. Two-field compound rules were added, and the minimal-change limit is now 1–2 fields.
5. The LLM smoke run proposed fields set to their current values. Policy identity is now the *effective* knob
   values, and no-op candidates are refused by the kernel.

## Also reported (no pass/fail)

- Generation curves: the final-set gain of the active version after each generation.
- Promotions, rollbacks, generations per budget, ledger by purpose, and token ratios.
- The table of kept promotions with their gate Δ and final Δ.
- **Offline replay** of the final overlays on the 127 real recorded evidence decisions (Phase 2 round 3,
  Phase 4). Determinism and how often decisions change; explicitly not causal.
- **Real GPU trial:** v0 vs the most frequent `iterated` final overlay, in the real runtime on the torch-gpu
  example (RTX 3070 Ti, mock agents, 3 alternating replicates each). It checks reliability and correct
  decisions, not efficiency.
- **LLM proposer smoke run:** if a free harness is available, a 3-generation meta run with the `agent` proposer
  (OpenCode, free NVIDIA Nemotron): valid and refused proposals, and the outcome.
