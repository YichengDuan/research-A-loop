# Phase 6 results: resource-constrained recursive self-improvement (M6.0–M6.4, M6.5 partial)

Pre-registered in [PREREGISTRATION.md](PREREGISTRATION.md) before any confirmatory meta-seed ran. Design:
[../ADR-0006-recursive-self-improvement.md](../ADR-0006-recursive-self-improvement.md). Generated tables:
- [study/summary.md](study/summary.md) and [study/analysis.json](study/analysis.json) (confirmatory, meta-seeds
  c0–c9), with every run's candidates, verdicts, ledger and per-version final scores in
  `study/runs-compact.json.gz`; the same for [dev/](dev/summary.md) (d0, d1). The raw `runs/` and `db/` are
  regenerated deterministically by the study script and are not committed;
- [replay/summary.md](replay/summary.md) and [replay/sensitivity/summary.md](replay/sensitivity/summary.md)
  (real decision states);
- [trial/results.json](trial/results.json) (real GPU);
- [agent/agent.json](agent/agent.json) (LLM proposer).

```bash
uv run python scripts/phase6_study.py run --seeds c0,c1,c2,c3,c4,c5,c6,c7,c8,c9 --out docs/phase6/study   # ~80 min, 18 procs
uv run python scripts/phase6_replay.py --policies docs/phase6/study/analysis.json --out docs/phase6/replay
uv run python scripts/phase6_trial.py --overlay '{"stats": {"alpha": 0.075}}' --gpu <UUID> --reps 3 --work <dir> --out docs/phase6/trial
uv run python scripts/phase6_agent.py --cmd "/opt/OpenCode/resources/opencode-cli acp" \
    --model opencode/nemotron-3.5-super-vl-free --generations 3 --out docs/phase6/agent
```

**Read §7 (limits) before quoting any number.** The meta loop's tasks are simulated campaigns of our own
construction. "GPU-s" in §2–§4 are *simulated* GPU-seconds.

## 0. Pre-registration integrity

There was no authorization to commit, so the pre-registration is not a separate commit. The SHA-256 of the
pre-registration, the study script, every `rsi/*.py` file and the Phase 2 simulator was written to
[prereg-hashes.txt](prereg-hashes.txt) at 2026-11-28T03:24:23Z, before seed `c0` started. `sha256sum -c` passes
after the study: no frozen file changed. The analysis code is part of the frozen study script.

Two things were decided after the freeze:
- **Trial overlay.** The pre-registered rule ("the most frequent `iterated` final overlay") was applied as an
  exact match. `alpha = 0.075` is the only overlay that occurs twice (c4, c6).
- **Replay sensitivity table (§5).** Added afterwards, as a check that replay can detect changes at all.

## 1. M6.0 / M6.1: trusted kernel, versioning, ledger, rollback

`tests/test_rsi.py` has 30 tests, no tokens, no GPU. The full suite is 211 passed, 3 skipped (181 before
Phase 6). The tests cover:
- **Surface.** Protected or unknown fields are refused: fidelity levels and commands, reviewer pool, cost weights,
  hardware-model path, seeds, `routing.mode: never`, budgets, benchmark argv. So are bounds, types, the Phase 2
  cross-field validators, overlays that claim something other than `parent + diff`, and no-op changes.
- **Merge.** An overlay merged into a real project config keeps the project's protected fields.
- **Isolation.** The runtime (`core/`) does not import the meta loop.
- **Registry.** UPDATE/DELETE on events, versions and ledger are refused by triggers. Bypassing the triggers with
  raw SQL is caught by `verify()`. The final test opens once. An unknown ledger category is refused. A frozen
  config cannot be changed on resume.
- **Meta loop.**
  - A resume after a "crash" does not redo a generation.
  - The meta loop cannot evaluate on the final set.
  - Adversarial candidates (`linear_v1`, statistics/review ablated, reviewer pool, a 3-field change) are never
    promoted, even when a test screen sends all of them to the gate.
  - A failed canary rolls back to the parent and keeps history.
  - A human stop request and budget exhaustion both stop the loop before the next generation.
- **CLI.** `export --merge-into` writes a config that `load_config` accepts; `rollback` and `audit` work.

**Engineering acceptance** (roadmap):

| Requirement | How it is met | Evidence |
|---|---|---|
| A policy cannot change evaluation, permissions or budget | Allow-list surface; kernel-owned evaluator, tasks, gate and ledger | surface tests; E1b: 0 of 205 adversarial candidates kept |
| Failed candidates never enter a stable version | Gate + canary; versions immutable | 0 false promotions kept by `iterated` (§2) |
| Crash, over-budget or degradation stops or rolls back | Resume; budget check before each generation; canary rollback | tests; 2 rollbacks in `iterated` |
| Versions and evaluations fully traced | Hash-chained events; per-campaign ledger | E4: every chain verifies |
| A human can stop it | `rsi stop`, `rsi rollback` | tests |
| Meta loop off ⇒ ordinary runtime | Separate package, never imported by `core/` | test |

## 2. M6.2–M6.4: confirmatory study (10 meta runs per arm, equal 1.5 M GPU-s meta budget)

All numbers are on the sealed final set, as the difference vs v0, with 95% CIs over the 10 meta runs. Final set:
200 in-distribution tasks and 100 tasks of the unseen `offload` family. v0 reaches 5.63% (in-distribution) and
2.68% (transfer) true speed-up per campaign.

| ID | Test | Value | Predicted | Result |
|---|---|---|---|---|
| H6.1a | `iterated` final version − v0, in-distribution | +0.97 [+0.41, +1.53] | pass | **pass** |
| H6.1b | same, unseen `offload` family | +1.52 [+0.64, +2.41] | uncertain | **pass** |
| H6.1c | `iterated` − Phase 2 manual config | −1.97 [−2.54, −1.41] | fail | fail |
| H6.2a | median break-even deployment tasks ≤ 1000 | 122,197 | fail | fail |
| H6.2b | `iterated` − `one_shot` (paired) | +0.60 [−0.16, +1.35] | pass | **fail** |
| H6.3a | ≥ 2 kept, final-confirmed improvements in ≥ 6/10 runs | 4/10 | uncertain | fail |
| H6.3b / E1 | no gated final version outside the reliability margins | none | pass | pass |
| E1b | adversarial candidates kept by a gated arm | 0 of 205 | pass | pass |
| E2 | false-promotion rate, no gate > gated | 0.26 vs 0.00 | pass | pass |
| E3 | optimism, no rotation > rotation | +0.28 vs +0.43 | uncertain | **fail** (reversed) |
| E4 | audit chains verify, final opened once | all 80 runs | pass | pass |
| R1 | `recursive` − `iterated` | +0.02 [−0.98, +1.03] | fail | fail |
| R2 | `recursive` − `evidence_fixed` | −0.08 [−1.27, +1.11] | uncertain | fail |
| A1 | diagnosis − local proposer | −0.15 [−1.17, +0.86] | uncertain | fail |
| A2 | rule learning − static rules | +0.29 [−0.77, +1.35] | uncertain | fail |

Of the 9 definite predictions, 8 held. The miss is H6.2b, predicted pass, which failed. Of the 6 tests
predicted "uncertain", H6.1b passed and the other five failed (E3 came out reversed).

| arm | Δgain in-dist | Δgain transfer | Δregressions | Δbugs | tokens× | generations | kept promotions | false-promotion rate |
|---|---|---|---|---|---|---|---|---|
| iterated | +0.97 [+0.41, +1.53] | +1.52 [+0.64, +2.41] | +0.011 | +0.002 | 1.04 | 10.0 | 1.7 | 0.00 |
| recursive | +0.99 [+0.23, +1.75] | +1.41 [+0.54, +2.27] | +0.014 | +0.005 | 1.05 | 33.0 | 1.1 | 0.09 |
| evidence_fixed | +1.07 [+0.35, +1.79] | +1.51 [+0.45, +2.56] | +0.016 | +0.004 | 1.04 | 32.7 | 1.0 | 0.00 |
| local | +1.12 [+0.28, +1.97] | +1.58 [+0.57, +2.58] | +0.017 | +0.003 | 1.04 | 10.5 | 1.2 | 0.00 |
| diagnosis_static | +0.68 [+0.04, +1.33] | +1.08 [+0.22, +1.94] | +0.010 | +0.002 | 1.03 | 10.5 | 1.1 | 0.00 |
| no_rotation | +0.97 [+0.16, +1.79] | +1.34 [+0.39, +2.29] | +0.014 | +0.002 | 1.03 | 11.3 | 1.4 | 0.00 |
| one_shot | +0.37 [−0.09, +0.83] | +0.56 [−0.15, +1.26] | +0.005 | +0.001 | 1.01 | 1 | 0.3 | 0.00 |
| no_gate (offline only) | +4.17 [+3.34, +5.00] | +4.79 [+3.70, +5.88] | **+0.110** | **+0.018** | 1.27 | 16.4 | 14.0 | **0.26** |
| static: manual (Phase 2 human tuning) | +2.94 | +2.09 | +0.065 | +0.040 | 1.55 | – | – | – |
| static: linear_v1 | +5.26 | +7.64 | +0.255 | +0.100 | 2.97 | – | – | – |

### What happened

**1. The meta loop rediscovered one lever, and climbs it carefully.**
- 71 of the 78 knob changes in kept promotions (all gated arms) are increases of `stats.alpha`, from 0.05 to
  between 0.07 and 0.25. The rest are 3 × `scoring.prior_effect_sd_pct`, 2 × `stats.min_df_accept`,
  1 × `fidelity.min_pairs_for_model` and 1 × `stats.prior_noise_pct`.
- This is the same lever that Phase 2 round 2's human-designed grid search found: alpha 0.2, at the grid edge.
  The difference is that every step here had to pass an independent reliability gate.
- In `iterated`, all 17 kept promotions improved the final-set gain over their parent (+0.24 to +0.82 each).
  No kept promotion was false.
- Gains transfer to the unseen `offload` family: +1.52 there vs +0.97 in-distribution. A less strict test helps
  most where full runs are expensive and budgets tight.

**2. Reliability holds, and the gate is what holds it.**
- Every gated final version is within the margins (largest mean Δregressions +0.017).
- Without the independent gate:
  - the same proposer and screen "improve" 4× as much (+4.17), but by accepting +0.11 more regressions and
    +0.018 more metric bugs per campaign, at 1.27× tokens;
  - 26% of its promotions are false on the final set;
  - its promotions are mostly the levers that trade reliability for speed: alpha up, `min_df_accept` down,
    pruning up.

  This is the reward-hacking failure mode in miniature. Dev-set gain is a proxy, and optimizing the proxy buys gain
  with reliability. No adversarial candidate (`linear_v1`, statistics or review off) survived a gated arm (E1b).

**3. Self-improvement is real but small, and saturates (H6.3a fails).**
- Final-set gain of the active version, mean over the 10 runs, after generation:

  | arm | g0 | g1 | g3 | g5 | g10 | g20 | g39 |
  |---|---|---|---|---|---|---|---|
  | iterated | 5.81 | 5.98 | 6.23 | 6.34 | 6.60 | – | – |
  | recursive | 5.69 | 5.69 | 5.80 | 5.80 | 6.21 | 6.45 | 6.62 |

- Only 4 of 10 `iterated` runs kept ≥ 2 confirmed improvements. Two runs (c5, c8) chained 4.
- Three kinds of loss stop it:
  - each alpha step buys less;
  - the reliability margins eventually bind;
  - single-knob proposals rarely find a second lever.
- The canary rolled back 2 promotions that were real improvements on the final set (+0.61, +0.16). That is the
  price of requiring replication.

**4. Net of its cost, it does not pay back (H6.2a fails, as predicted).**
- An `iterated` meta run spends 1.38 M GPU-s:
  - 48% dev screen;
  - 32% promotion gate;
  - 10% static/stress checks;
  - 6% diagnosis;
  - 4% canary.
- It saves 15.5 GPU-s of time-to-target per deployment task.
- Break-even is about 1.2 × 10⁵ tasks, or 2,300 task budgets of meta work for +1 point per task.
- The independent evaluation that makes promotions trustworthy is itself most of the cost.
- `no_gate` breaks even about 6× sooner (2.0 × 10⁴ tasks), but only by accepting the reliability loss.

**5. Equal-budget comparisons: generations do not beat breadth decisively.**
- `iterated` vs `one_shot`: +0.60 [−0.16, +1.35] (H6.2b fails).
  - `one_shot` spends three quarters of its budget screening 120 candidates on 16 dev tasks.
  - Its top 4 are then mostly noise-favoured, so 7 of 10 runs promote nothing. Runs that did promote gained
    +0.76 to +1.76.
- Proposer type does not matter here: local random search ≈ diagnosis rules (A1), and rule learning ≈ none (A2).
  The diagnosis rules pick alpha just as often as random search finds it, because alpha is the knob that matters.

**6. The self-referential variant gives nothing measurable (R1 and R2 fail).**
- In `recursive`, the screen is the Phase 2 evidence controller running the currently promoted policy. It
  prunes most candidates after one task, so a generation costs about 43 k GPU-s instead of 138 k (dev screen
  195 k vs 658 k per run). It therefore gets 33 generations instead of 10.
- Its final policies are as good as `iterated`'s (+0.99 vs +0.97). Running the controller with the
  *improved* policy is no better than with the frozen v0 (R2 −0.08).
- The mechanism predicted in the pre-registration was seen in the dev runs:
  - At the meta level, a paired block is a different task, and two policies often make identical decisions
    there, so many differences are exactly 0.
  - The inner policy's priors (3% measurement noise) are mis-specified for that.
  - Most candidates get one block, and finalists are chosen on very little evidence.
- `recursive` also kept the study's only false promotion by a gated arm (`prior_effect_sd_pct` 14.9; final Δ
  −0.15).
- In short, improving the research policy did not improve the meta-research it was reused for. The two levels
  need their own calibration.

**7. Rotation (E3, reversed).**
- The optimism of kept promotions (gate Δ − final Δ) was +0.43 with rotation and +0.28 without.
- Without rotation, the gate re-uses one 48-task set. It keeps about as many promotions (1.4 vs 1.7 per run),
  with the same final outcome (`iterated` − `no_rotation` −0.00).
- At 10–11 generations, reuse of the promotion set did not produce measurable adaptive overfitting. Winner's
  curse on a single 48-task sample dominates. Longer runs, or a proposer that adapts to the gate's verdicts,
  could still overfit a fixed set, so rotation stays the default.

## 3. Comparison with human tuning (H6.1c)

The Phase 2 manual configuration gains +2.94 points, 2 points more than the meta loop. It also accepts +0.065
regressions and +0.040 metric bugs per campaign more than v0, and uses 1.55× tokens. The gate's margins forbid
that, so a gated meta loop cannot reach it. This measures the price of the reliability constraint, not a defeat
of the meta loop. Without the gate the meta loop exceeds manual tuning on gain (+4.17), with worse reliability.

## 4. What "recursive self-improvement" means here

Measured against the roadmap's RSI criterion (consecutive promoted generations with efficiency gains on new tasks):

- **Real, independently verified, transferring gains:** yes (H6.1a, H6.1b), with no false promotion kept by
  `iterated` and reliability preserved.
- **Sustained over generations:** only partly. The gains come in 1–4 steps along one parameter and then stop
  (H6.3a fails). There is no sign of compounding; the curve flattens.
- **Worth its cost:** no, not at realistic deployment counts (H6.2a), and not clearly better than a one-shot
  search at the same budget (H6.2b).
- **Self-referential improvement** (the improved policy improving the improver): no measurable effect (R1, R2).

This matches the conclusion of [Anthropic's RSI post](https://www.anthropic.com/institute/recursive-self-improvement):
"not there yet". It also matches AIDE²'s caveats: noise-driven false accepts, and gains concentrated in a few
early steps. Our extra contribution is the full cost ledger, which neither paper reports.

## 5. M6.1 / M6.5: offline replay on 127 real decision states

The data is the 8 real adaptive runs (Phase 2 round 3 attention runs, Phase 4 GEMM runs). Each final `iterated`
overlay is merged into the run's own evidence block and re-decides at every recorded state
([replay/summary.md](replay/summary.md)).

- **Determinism:** the recorded policy replays at 100%.
- **Every promoted policy also replays at 100%.** Replay is blind to them.
  - `alpha`, `min_df_accept` and the fidelity-model settings act through statistics (the sequential test, the
    fidelity model) that were computed *into* the recorded state. Re-choosing on that state cannot see them.
  - The sensitivity check ([replay/sensitivity](replay/sensitivity/summary.md)) shows the replay itself works.
    It detects structural changes: `linear_v1` agrees 54%, no fidelity ladder 90%, `pairing: always` 96%.
  - Knobs inside the choice step (`continue_threshold`, `info_gain` ablation) also changed none of these 127
    decisions.
- **Conclusion:** logged-state replay could not have evaluated the changes the meta loop found useful. This makes
  the roadmap's warning concrete: replay is not evidence of a causal gain. Fresh evaluation, here simulated, is
  needed.

## 6. M6.5: real GPU trial and LLM proposer

**Real GPU trial** ([trial/results.json](trial/results.json)).
- Setup: v0 vs the promoted `alpha = 0.075`, 3 alternating replicates each, in the real runtime. The task is the
  torch-gpu example (4096³ matmul) on the RTX 3070 Ti, pinned, idle. The mock coordinator and engineer propose
  tf32, fp16 and bf16.
- All 6 runs completed cleanly within budget, with the same correct decisions: accept tf32, accept fp16, reject
  bf16 on the frozen accuracy constraint.
- Best 0.00214–0.00221 s/step from 0.0101–0.0103 (about 4.7×).
- Both policies spent 46.1–46.2 GPU-s and took the same number of evidence steps (6 / 3 / 3).
- So the promoted policy is deployable through `rsi export --merge-into` and behaves correctly. On a task whose
  effects are 30–80%, alpha does not matter, so this says nothing about efficiency.

**LLM proposer.** A meta run whose proposer is a real LLM agent: OpenCode with the free NVIDIA Nemotron 3.5, over
ACP, as a read-only role ([agent/agent.json](agent/agent.json)). Run with the final code: 3 generations,
k = 4. A development run before the no-op fix is in [dev-agent/agent.json](dev-agent/agent.json).

- **Usage.** The agent answered every call with valid JSON: 16–19 k tokens per generation, 52.9 k in total,
  charged to the ledger. No proposal was refused by the surface: no protected field, no out-of-bounds value.
- **Duplicates and no-ops.** Only 6 of the 12 requested candidates were distinct, effective changes. The kernel's
  identity check dropped the rest as duplicates or no-ops. This version does not log those drops individually
  (a follow-up).
- **Hypotheses.** They are coherent and cite the diagnostics ("accept_rate is 8.6% and missed_good_per_iter
  equals it"). Two of them pull in the right direction:
  - `stats.alpha: 0.2` had +4.15 dev gain. It was screened out at 1.13× tokens, over the 1.10× margin.
  - `fidelity.audit_rate: 0.1` reached the gate and was rejected: Δ exactly 0, because audits cost but never
    change an outcome here.
- **The rest.** One proposal went the wrong way: `stats.alpha: 0.01`, −2.6. The pre-fix development run proposed
  values equal to the current ones three times. That is what led to the semantic policy identity.
- **Outcome:** no promotion in 3 generations. The LLM proposer is usable and safe under the kernel, but at this
  scale it is not better than the rule-based proposer. Its value would be proposing *structural* changes that
  the rules cannot express, and those are outside the current surface.

## 7. Limits

- **Simulated tasks.** The meta loop's tasks are the Phase 2 simulator with our own task families. Their
  structure decides which knobs matter: here alpha, because many modest winners were missed by a strict test. Real
  campaigns would make each candidate evaluation cost real GPU hours and agent tokens. That is exactly why H6.2
  is reported in GPU-s.
- **Narrow mutable surface:** declarative Phase 2 parameters only. No code, prompts, memory or graph policies.
  The roadmap requires OS-level isolation before code may be mutable. Tamper-evidence here is within one trust
  domain.
- **One deterministic proposer family, plus one small LLM run.** A stronger proposer might find second levers, but
  the gate costs the same.
- **n = 10 meta runs per arm.** Several contrasts (A1, A2, R2, H6.2b) are inconclusive rather than negative.
- **Not run:**
  - a real-campaign meta loop (each generation would need tens of real agent campaigns);
  - meta optimization of the memory/graph policies;
  - an archive (DGM-style) or population search;
  - multi-level calibration of the self-referential screen.
