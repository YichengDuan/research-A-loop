# Phase 2 pre-registration (simulation study, M2.5 offline part)

Written 2026-11-26, **before** the confirmatory seeds below were run. The code is frozen at the
commit that adds this file. Results go to `docs/phase2/results/` and are reported whatever they
show, in [RESULTS.md](RESULTS.md).

## What is being tested

The roadmap hypotheses (docs/roadmap/02_phase2_evidence_loop.md) on a synthetic
GPU-optimization campaign with known ground truth (`researchloop.evidence.sim`). The simulator
models candidate effects, low→full transfer per category, run-to-run noise, slow drift,
correctness failures, rare "metric bugs" (big apparent speed-up, really slower), a coordinator
that sometimes repeats a failing approach or an identical candidate, and an imperfect reviewer
(it catches bugs with probability 0.9). It is a model, not evidence about real hardware.

`adaptive_v1` and its ablations run through the same `EvidenceController`/policy code as the
runtime. Baselines that are not runtime policies (fixed ladder, successive halving, fixed
reviewer) are implemented only in the simulator.

## Design

- **Policies:** `linear_v1`, `fixed_reviewer` (linear + review every candidate), `fixed_ladder`
  (L2 screen, prune if the low-fidelity diff is < 0, then one full run), `successive_halving`
  (batches of 8), `adaptive_v1`, `adaptive:review_always`, and the ablations `info_gain`, `cost`,
  `fidelity`, `routing`, `anti_thrash`, `stats`.
- **Equal budgets:** every policy gets the same GPU budget (600 GPU-s; full run 20 GPU-s, L2 run
  2 GPU-s) and at most 40 iterations. Tokens are reported separately and are not traded against
  the GPU budget. Exception: successive halving uses 8 candidates per round and can overshoot
  the budget by one round; this is reported.
- **Worlds:** `default` (many sizeable winners), `noisy` (2× noise and drift), `marginal` (mostly
  marginal or slightly harmful candidates, rare winners, noisy measurements). The parameters are
  in `sim.WORLDS`.
- **Seeds:** confirmatory seeds **1000–1199** (200 campaigns per policy per world). Comparisons
  are paired by seed: the candidate stream is the same for every policy, the lab noise differs.
- **Frozen configuration:** `EvidenceConfig(policy="adaptive_v1")` defaults at this commit,
  with one L2 screening level. Key values: `min_pairs=1`, `max_pairs=4`, `alpha=0.05`
  (Bonferroni over the 4 looks), accept rule `significant_and_min`, `prune_probability=0.10`,
  `audit_rate=0.25`, `min_pairs_for_model=3`, opportunity-cost stopping on, anti-thrash
  `switch_after=2`, `stop_after=4`.

## Pre-registered tests and pass criteria (per world)

| ID | Claim | Pass if |
|---|---|---|
| H2.1 | Adaptive evidence acquisition yields more true improvement than linear_v1 at equal GPU budget | paired 95% CI of (adaptive − linear) `true_gain_pct` has lower bound > 0 |
| H2.1b | … and more gain per GPU-second | same for `gain_per_1000_gpu_s` |
| H2.1c | Fewer accepted regressions (true effect < 0) | adaptive mean ≤ 50% of linear |
| H2.2 | The learned fidelity ladder reduces full-fidelity runs per evaluated candidate | relative change vs `ablate:fidelity`, upper 95% bound ≤ −20% |
| H2.2b | … while keeping false rejection controlled | audited false-rejection rate, Wilson 95% upper bound ≤ 25% |
| H2.3 | Evidence-triggered review needs far fewer reviews | adaptive reviews ≤ 50% of `adaptive:review_always` |
| H2.3b | … without letting more metric bugs through | paired 95% CI upper bound of (triggered − always) `bugs_accepted` ≤ 0.05 |
| AT | Anti-thrash reduces repeated failures | adaptive mean ≤ 50% of `ablate:anti_thrash` |

The roadmap's challenge numbers (−50% GPU time, −30% tokens, …) are long-term targets and are
not acceptance criteria here.

## Predictions stated before running (from the development seeds)

- H2.1/H2.1b: **expected to FAIL in `default` and `noisy`.** On development seeds,
  adaptive_v1 reached about 6% true gain against about 14% for linear_v1. Paired measurement
  roughly doubles the GPU cost per candidate, and in these worlds breadth beats precision.
  **`marginal`: no confident prediction.**
- H2.1c, H2.3, H2.3b, AT: expected to pass.
- H2.2/H2.2b: uncertain. Low-fidelity screening in these worlds is noisy (5–8% run noise
  against effects of a few %), so the model seldom becomes confident enough to prune.

## Disclosure: what was seen before this pre-registration

Everything below used development seeds 0–29, unless noted.

1. First adaptive design (min_pairs=2, accept only if the CI lower bound exceeds the minimum
   effect, fixed continue threshold): about 4% gain against linear's 13%; it almost never accepted.
2. Changes after looking at those traces:
   - pooled repeated-measurement variance across candidates (the roadmap prescribes same-config
     replicates as the noise source);
   - the accept rule became "CI excludes 0 and the mean ≥ minimum effect" (the stricter rule
     stays available as `accept_rule: ci_above_min`);
   - the continue bar became the opportunity value of a fresh candidate;
   - the simulator stops when the budget cannot validate one more candidate.
3. `prune_probability` 0.1/0.2/0.3 and `max_pairs` 3 vs 4 were compared on `default` and `noisy`
   (30 dev seeds). None changed the picture, so the defaults were kept.
4. The `marginal` world was defined after that. It was run once for 3 seeds (0–2) as a CLI
   smoke test, which showed linear ≈ 6.8% and adaptive 0%. It has no other development history.
5. The `adaptive:review_always` arm and the `regressions_accepted` metric were added before
   writing this file.
