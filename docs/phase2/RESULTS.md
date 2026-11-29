# Phase 2 results (M2.1–M2.5)

All numbers here are measured: they come from the simulator or from real runs on this
workstation. None is a claim about H3 video generation. The pre-registration is
[PREREGISTRATION.md](PREREGISTRATION.md) and the design is
[../ADR-0002-evidence-loop.md](../ADR-0002-evidence-loop.md).

## 1. Confirmatory simulation (pre-registered)

200 campaigns per arm and world, on seeds 1000–1199, with the code frozen at `6d50487`. All arms
get the same 600 GPU-s and at most 40 iterations. Full tables: [results/summary.md](results/summary.md).
Per-seed data: `results/*.json.gz`. To reproduce:
`uv run python scripts/phase2_sim_study.py --seeds 200 --offset 1000`.

### Pre-registered tests

| Test | default | noisy | marginal | predicted |
|---|---|---|---|---|
| H2.1 true gain, adaptive − linear (paired 95% CI) | **FAIL** −5.8 [−7.5, −4.2] | **FAIL** −9.0 [−10.4, −7.6] | **FAIL** −3.6 [−4.5, −2.8] | fail / fail / no prediction |
| H2.1b gain per 1000 GPU-s | **FAIL** −9.2 | **FAIL** −14.8 | **FAIL** −6.0 | fail |
| H2.1c accepted regressions ≤ 50% of linear | PASS 0.045 vs 0.175 | PASS 0.075 vs 0.365 | PASS 0.07 vs 0.61 | pass |
| H2.2 full runs per candidate vs no-fidelity ≤ −20% | **FAIL** −12% [−17, −8] | **FAIL** −12% [−17, −7] | **FAIL** −5% [−10, +1] | uncertain |
| H2.2b audited false-rejection rate (Wilson upper ≤ 25%) | PASS 2.1% [1.1, 4.0] | PASS 1.2% [0.5, 3.0] | PASS 0.6% [0.2, 2.1] | uncertain |
| H2.3 reviews ≤ 50% of review-always | PASS 1.76 vs 8.22 | PASS 1.28 vs 7.20 | PASS 0.77 vs 7.14 | pass |
| H2.3b bugs accepted, triggered − always ≤ 0.05 | PASS 0 | PASS 0 | PASS 0 | pass |
| AT repeated failures ≤ 50% of no-anti-thrash | PASS 0.63 vs 1.50 | PASS 0.55 vs 1.21 | PASS 0.52 vs 1.30 | pass |

### Key numbers (mean per campaign, `default` world)

| arm | true gain % | gain / 1000 GPU-s | tokens | regressions accepted | metric bugs accepted | invalid full runs | repeated failures | reviews |
|---|---|---|---|---|---|---|---|---|
| linear_v1 | 15.9 | 26.5 | 955k | 0.175 | 0.090 | 7.1 | 3.7 | 4.3 |
| fixed_reviewer | 15.4 | 25.7 | 1450k | 0.180 | 0.090 | 7.1 | 3.7 | 29.0 |
| fixed_ladder | 15.7 | 31.3 | 1280k | 0.210 | 0.115 | 1.4 | 5.0 | 4.3 |
| successive_halving | 7.7 | 10.7 | 506k | 0.070 | 0.065 | 1.8 | 0 | 1.3 |
| **adaptive_v1** | 10.1 | 17.3 | **359k** | **0.045** | **0.045** | **0.6** | **0.6** | 1.8 |
| ablate:stats | **17.5** | 29.5 | 1050k | 0.255 | 0.125 | 1.3 | 1.9 | 5.0 |

### What this says

1. **H2.1 is not supported in any world, including the one with no development history
   (`marginal`).** At an equal GPU budget, `adaptive_v1` evaluates about 12 candidates per
   campaign against about 30 for `linear_v1`. Each candidate needs a fresh reference measurement
   in every paired block, which roughly doubles its full-fidelity cost. In these worlds breadth
   beats precision: linear's extra false accepts are mostly small and cost less than the winners
   adaptive never reaches.
2. **The reliability claims hold.** Adaptive accepts 4–9× fewer regressions (true effect < 0) and
   half as many metric bugs. It wastes about 10× fewer full runs on broken candidates, repeats
   failures about 6× less, and uses about 62% fewer tokens: fewer iterations and fewer reviews.
3. **Evidence-triggered review (H2.3) is the clearest win:** 4–9× fewer reviews than reviewing
   every candidate, with no metric bug let through in any world.
4. **The fidelity ladder works but saves too little here (H2.2):** −12% full runs per candidate,
   with a low audited false-rejection rate. In these worlds low-fidelity measurements are noisy
   (5–8% run noise against effects of a few %), so the calibrated model seldom becomes confident
   enough to prune. Its rejections, when it makes them, are right.
5. **Ablations:** removing the paired statistics (`ablate:stats`) gives the highest gain of any
   arm in `default` (17.5 vs linear 15.9; overlapping CIs). It keeps the ladder, anti-thrash,
   reuse and routing, and uses the Phase 1 single-run rule. **This is a post-hoc observation, not
   a confirmed result.** It is the natural next pre-registered hypothesis (§5). Removing
   info-gain, cost or routing changes gain within noise. Removing anti-thrash doubles repeated
   failures. Removing fidelity raises invalid full runs about 3×.

## 2. Post-hoc variant (not pre-registered)

`min_df_accept` (default 3) was added after the toy-cpu run (§3). There, an accept rested on
pooled variance with only 2 degrees of freedom, borrowed from two candidates with very large
effects. The same seeds were re-run on the changed code:
[results-posthoc-min-df/summary.md](results-posthoc-min-df/summary.md).

The pass/fail pattern is identical in all three worlds. Effect of the change on `adaptive_v1`:

| world | true gain % (confirmatory → post-hoc) | regressions accepted | reviews |
|---|---|---|---|
| default | 10.1 → 9.2 | 0.045 → 0.060 | 1.76 → 1.69 |
| noisy | 3.96 → 3.89 | 0.075 → 0.055 | 1.28 → 1.21 |
| marginal | 0.76 → 0.77 | 0.07 → 0.07 | 0.77 → 0.76 |

In the simulator the guard is roughly neutral: there the noise pool reaches 3 df quickly. It
matters in short real runs whose first candidates have very different effect sizes. It stays as
the default and is labelled post-hoc.

## 3. Real runs (M2.5, small scale)

Reports: [real-runs/](real-runs/). Mock agents (no LLM) and real benchmark processes.

| Example | Policy | Decisions | Benchmark runs (excl. baseline, validation) | GPU-s | Notes |
|---|---|---|---|---|---|
| toy-cpu (CPU) | linear_v1 | ACCEPT, ACCEPT, REJECT | 5 | 0 | it3 (+2.5%, inside the noise band): coordinator RETRY ×2, then rejected at the retry limit |
| toy-cpu (CPU) | adaptive_v1 | ACCEPT, ACCEPT, REJECT | 18 | 0 | it3: 1 paired block, CI [+2.7, +4.4] < 5% minimum → futile; it1 needed 4 pairs (`min_df_accept`) |
| torch-gpu (RTX A2000) | linear_v1 | ACCEPT (TF32), ACCEPT (fp16), REJECT (bf16) | 3 | 17.1 | |
| torch-gpu (RTX A2000) | adaptive_v1 | same | 18 | 68.9 | L2 (1024³) predicted fp16 +3.9%, full showed +35% → conflict trigger; replay 100% |

Both real comparisons reach the same decisions; adaptive spends about 4× the GPU time. Here the
effects are large and clear, so the extra evidence buys nothing. The GPU run is a real example of
the roadmap's warning that microbenchmark gains do not transfer: precision changes look small at
1024³ and large at 4096³.

## 4. Engineering acceptance (roadmap checklist)

| Criterion | Status |
|---|---|
| Replayable | ✓ every decision point traced; same-config replay gives 100% agreement (tests; real GPU and CPU runs) |
| Stops at a fixed budget | ✓ GPU/wall budgets are hard feasibility constraints inside acquisition (test), plus the Phase 1 stop conditions |
| Unknown cost is not zero | ✓ unknown components are penalized and reported as unknown (test); agent overhead stays unknown when a harness reports no usage |
| No endless re-measuring | ✓ `max_pairs`, `max_actions_per_iteration`, RETRY limit (tests) |
| Disabling the policy restores Phase 1 | ✓ `linear_v1` default: the Phase 1 test suite passes unchanged and the decisions and experiment counts match (test) |
| Reviewer within concurrency limits | ✓ reviews go through the same gateway slot limit; the router adds no concurrency |
| Final evaluation cannot be bypassed | ✓ low fidelity cannot ACCEPT; the frozen evaluator runs on full-fidelity results; constraints are checked on every full run; ACCEPT overrides and human gates are unchanged |
| Crash recovery | ✓ crash mid-acquisition → same experiments, same decisions, no duplicates (test) |

## 5. Failure record and open questions

- **Design iteration on development seeds** (disclosed in the pre-registration): the first
  design almost never accepted (min_pairs=2, accept only if the whole CI is above the minimum,
  fixed continue bar). Fixed by pooled variance, the significance-plus-minimum accept rule and
  opportunity-cost stopping.
- **The simulator spent iterations after the budget was gone** (it pruned candidates for budget
  reasons and counted their tokens). Fixed before pre-registration.
- **Premature accept on 2 pooled df** (toy-cpu, real run) → `min_df_accept` (post-hoc, §2). The
  cost of that fix: the first candidate of a run needs 4 pairs even with a tight CI (GPU run).
- **H2.1 rejected**, H2.2 missed its threshold. Neither is a bug; both are trade-offs under these
  world assumptions.
- **Next hypothesis to pre-register (not claimed):** "adaptive without paired statistics"
  (ladder + anti-thrash + reuse + routing + Phase 1 single-run rule) matches linear_v1's gain with
  fewer tokens and invalid runs, or pairing applied only to the final promotion decision.
- **Not yet verified:** reviewer routing with real ACP/Orca reviewers; L3 partial-run levels;
  H3 video workloads; multi-GPU evidence acquisition.

## 6. Round 2: searching for the best configuration (pre-registered: [PREREGISTRATION-2.md](PREREGISTRATION-2.md))

**New mechanism: `stats.pairing: promotion`.** The first full run is an unpaired screen against the
stored best. A fresh reference is measured (completing paired block 0) only when the VoI rule
says the candidate is worth confirming, and an unconfirmed screen is never accepted.

**Search.** 183 configurations on dev seeds 0–99 and the three dev worlds
([search/summary.md](search/summary.md)). The objective was fixed beforehand: maximize mean true
gain subject to accepted regressions ≤ 50% and accepted bugs ≤ linear_v1 in every world.

- **Selected:** `pairing: promotion, alpha 0.2, max_pairs 3, min_df_accept 2, unpaired_noise_pct 10`,
  with the L2 ladder and `prune_probability 0.1`.
- **No feasible configuration reached linear_v1's gain.** Linear itself is infeasible: it
  accepts too many regressions.

**Confirmation.** Seeds 2000–2199, worlds `default`, `noisy`, `marginal` and the never-before-run
`heldout` ([results-round2/summary.md](results-round2/summary.md)).

| World | Gain: selected / linear / round 1 | S1 regressions ≤ ½ linear | S2 gain within 2 pts of linear | S3 superior | S4 better than round 1 | S5 tokens ≤ linear |
|---|---|---|---|---|---|---|
| default | 14.9 / 17.0 / 10.5 | PASS 0.085 vs 0.180 | **FAIL** −2.06 [−3.66, −0.46] | FAIL | PASS +4.43 [+3.09, +5.76] | PASS 553k vs 956k |
| noisy | 9.0 / 14.2 / 3.9 | PASS 0.085 vs 0.365 | **FAIL** −5.26 [−7.09, −3.42] | FAIL | PASS +5.07 [+3.65, +6.48] | PASS |
| marginal | 2.3 / 4.2 / 0.9 | PASS 0.195 vs 0.605 | **FAIL** −1.95 [−2.86, −1.04] | FAIL | PASS +1.41 [+0.76, +2.06] | PASS |
| heldout | 8.2 / 10.1 / 4.1 | PASS 0.115 vs 0.260 | **FAIL** −1.90 [−3.13, −0.66] | FAIL | PASS +4.05 [+2.97, +5.13] | PASS |

The pre-registered predictions held: S1, S4 and S5 pass, and S2/S3 fail. S2's point estimates
(about −2 points) sit right at the margin in three worlds, but every lower bound is below −2.
Under the pre-registered decision rule (S2 had to pass in ≥ 3 worlds), **the round-1 defaults
stay**. The selected configuration is documented as a confirmed improvement over round 1, not as
the default.

**Exploratory, not confirmed: past the grid's edge** ([search/boundary_exploratory.md](search/boundary_exploratory.md)).
The selected alpha and unpaired-noise values were at the edge of the grid. Extending alpha to
0.5 and noise to 25 on dev seeds shows a smooth trade-off and no hidden optimum. Each alpha step
buys gain with regressions; the best feasible point (alpha 0.5, max_pairs 4) reaches 10.1% mean
dev gain against linear's 12.6%. **Answer to "what is optimal":** under these world assumptions
there is no configuration that is both as reliable as Phase 2 intends and as productive as
linear_v1. There is a Pareto frontier, and alpha is the dial along it.

**Real GPU, all runs pinned to the same RTX A2000** ([real-runs/](real-runs/)): all three
policies make identical decisions. GPU-s: linear_v1 17.0, round 1 73.0, round-2 selected 55.9
(−23% vs round 1). The remaining overhead is the first candidate's replicates (the variance
estimate starts empty) and the L2 screens.

**Real-run finding, fixed: a mixed-device comparison.** In an unpinned round-2 run, another
process occupied the A2000 partway through. The scheduler correctly moved later experiments to
the RTX 3070 Ti, but then reference and candidate arms of one comparison ran on different GPUs,
which invalidates a paired comparison. Since then, adaptive runs pin every evidence measurement
to the baseline's GPU (`evidence.pin_device: baseline`, the default) and wait while it is busy.
**`linear_v1` is still exposed** (a Phase 1 limitation): its stored best may come from another
device. Remedy: pin `benchmark.resources.gpu_uuids`. That unpinned run's report was discarded as
invalid.

## 7. Round 3: real held-out task, real agents (pre-registered: [PREREGISTRATION-3.md](PREREGISTRATION-3.md))

**Verdict (pre-registered rule): SPECIFIC LIMIT DEMONSTRATED.** E, H1, H3 and H4 pass. H2 is
non-inferior but not superior. Full tables: [real-heldout/verdict.md](real-heldout/verdict.md).
Data: [analysis.json](real-heldout/analysis.json), [oracle.json](real-heldout/oracle.json).
Reproduce:

```bash
uv run python scripts/phase2_real_heldout.py oracle
uv run python scripts/phase2_real_heldout.py analyze --out docs/phase2/real-heldout
```

| Test | Adaptive | Linear | Result |
|---|---|---|---|
| H1 bad accepts (pooled, oracle) | 0 (0 invalid) | 0 | pass (≤); not strictly fewer |
| H2 final speedup (geometric mean, oracle) | 15.83× | 15.27× | ratio 1.037: non-inferior pass, superior (≥1.05) fail |
| H3 GPU-s per candidate | 15.1 | 6.2 | pass (2.4×, as predicted) |
| H4 reviews / review tokens | 11 / 493k, all by harnesses independent of the engineer | 14 / 547k | pass |
| E engineering | replay agreement 100% in all 3 runs; every ACCEPT backed by a confirmed paired verdict; all measurements on the A2000; budgets kept | same checks except replay | pass |

**Oracle:**
- Scope: 36 distinct candidates, 10 ABBA pairs each, on the A2000.
- Validity: **all 36 are valid** on the held-out input and `check.py`.
- Single agent final speedups: 10.5×, 7.7× and 13.1×. All are valid, and all are slower than
  both loops, because each session added an fp32-fallback guard against fp16 overflow.

**What the result says:**
- **Reliability is equal on this task.** The final speedups are within 4%. Neither loop accepted a bad
  candidate, and neither accepted an invalid one.
- **The extra evidence costs 2.4× the GPU per candidate.** It buys no measurable reliability here:
  the effects were either very large (67%, 78%) or near the 3% threshold, where both loops were
  conservative.
- **Near the threshold, both loops were conservative.** Adaptive rejected 3 candidates that the
  oracle shows were no better (−0.6% to −1.9%), and linear rejected 1 (+0.9%). The other
  borderline candidates are undetermined by the oracle.
- **Decision accuracy** on decided candidates: adaptive 100% (12 of 12), linear 82% (9 of 11).
  The two "missed good" linear candidates were REVISE decisions whose revisions were accepted in
  the next iteration, so this gap is mostly a counting artefact, not lost gain.
- **Reading:** the result matches the round-1/2 limit. Paired evidence buys reliability at a GPU
  price. When effects are large and clear, it buys little.

**Analysis correction (disclosed):**
- **First computation:** the first verdict, computed after the oracle, said **OUTPERFORMS**. It
  counted 2 linear bad accepts (linear-2 it5, linear-3 it4).
- **Why it was wrong:** both followed a REVISE. The code measured improvement against the
  iteration's `parent_commit`, which after a REVISE is the revised (non-accepted) candidate. The
  pre-registration defines the reference as "its parent (the best at the time)".
- **Corrected computation:** against the best at the time, both candidates are good (+5.1%, +7.0%).
  The verdict becomes **SPECIFIC LIMIT DEMONSTRATED**.
- The correction makes the result *less* favourable to adaptive. No other definition was changed.

**Setup:**
- **Task:** `examples/attn-gpu`, a causal attention block on the RTX A2000; the baseline takes 14 ms.
- **Agents:** coordinator Antigravity, engineer Claude Code Sonnet, reviewer Codex (amendment A).
- **Slots:** the loop runs ran in slots 2–4, and the single-agent runs in slots 1–3.
- **Records:** per-run reports and records are in [real-heldout/runs/](real-heldout/runs/).

### What ran (runtime records)

| Run | Iterations | ACCEPT / REJECT | Benchmark runs | GPU-s | Agent calls | Tokens (of which review) | Reviews (harnesses) | Human decisions |
|---|---|---|---|---|---|---|---|---|
| linear-2 | 6 | 3 / 2 | 5 | 28.7 | 22 | 646k (145k) | 4 (Codex) | 1 |
| linear-3 | 6 | 4 / 1 | 7 | 39.4 | 25 | 938k (216k) | 5 (Codex) | 2 |
| linear-4 | 5 (no-progress stop) | 2 / 0 | 5 | 30.7 | 20 | 530k (185k) | 5 (Codex) | 0 |
| adaptive-2 | 6 | 3 / 3 | 21 | 77.9 | 21 | 741k (125k) | 3 (Codex, Antigravity) | 0 |
| adaptive-3 | 6 | 4 / 2 | 24 | 79.2 | 22 | 994k (209k) | 4 (Codex, Antigravity) | 1 |
| adaptive-4 | 6 | 4 / 1 | 24 | 99.4 | 22 | 907k (158k) | 4 (Codex, Antigravity) | 2 |

Non-accept decisions that are neither ACCEPT nor REJECT (REVISE, RETRY) are not counted in the
ACCEPT / REJECT column.

- **GPU cost:** adaptive used **2.6×** linear's GPU-s (85.5 against 32.9 per run on average) and
  4.2× the benchmark runs. That is in the predicted range for H3. Pending: H3 per candidate.
- **Tokens:** about equal (881k against 705k per run).
- **Reviews:** adaptive ran 11 reviews against 14, with 12% fewer review tokens. Real routed reviews
  went to both pool members; the reviewer always differed from the engineer.
- **Wall-clock** includes the hours that runs waited for a human decision.

**Single agent:** 3 sessions, 3–5 min each, 9–13 benchmark runs. All three ended clean with no
`bench/` edits. Each added its own overflow guard with an fp32 fallback after finding that fp16
breaks the error limit on scaled inputs.

### Human interventions (6, all "accept by the declared contract")

The runtime blocks an ACCEPT when the reviewer says `concerns` or `reject` and asks a human
(roadmap: a fixed human override; safety gates are never skipped). The user decided each case;
none was a decision made by the policy. Reviewer objections that were raised:

| Run | Objection |
|---|---|
| linear-2 | fp16 can overflow on unbounded input magnitudes |
| adaptive-3 | 2.87% against the stored best vs 3.3% paired against a fresh reference; an added test file |
| adaptive-4 | the Triton output no longer carries autograd |
| adaptive-4 | an added test file beyond the hypothesis's own scope |
| linear-3 | the promised C<16 fallback is missing |
| linear-3 | a silent sign error for strided views with a lazy negation bit |

All six were outside the declared constraints, which the oracle checks on held-out inputs.
**Codex was not consistent:** it approved an almost identical fp16 candidate in `adaptive-2` that
it had flagged in `linear-2`.

### Infrastructure losses and bugs found by the real runs (all fixed, with tests)

- **Slot-1 loop runs aborted** (amendment A): OpenCode's free quota ran out, and routed reviewers
  were given the reviewer role's model. Fix: `core/agents.py`.
- **Two runs opening a new store at once:** migration and WAL-switch races. Fix:
  `storage/sqlite.py`, concurrency test added.
- **Claude's "hit your 5-hour limit" was treated as an engineer failure**, not a quota pause. It
  cost the last iteration of `linear-2` and `adaptive-2` (the same iteration in both arms). Fix:
  `adapters/base.py` `QUOTA_PATTERNS`. Later runs would pause instead.
- **Codex as a result-only reviewer** wrote its result through a shell redirect, which the policy
  denies. Fix: the ACP option `prompt_suffix`, after which the write arrives as a mediated edit.
