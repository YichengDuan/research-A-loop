# ADR-0002: Phase 2 adaptive evidence loop

Status: accepted (2026-11-26). Builds on ADR-0001 without changing it. Roadmap:
[docs/roadmap/02_phase2_evidence_loop.md](roadmap/02_phase2_evidence_loop.md). Baseline record:
[phase2/M2.0-baseline.md](phase2/M2.0-baseline.md). Results:
[phase2/RESULTS.md](phase2/RESULTS.md).

## Context

Phase 1 measures each candidate once at full fidelity and judges it against the stored best with
a single-run noise rule. Phase 2 asks whether choosing *which evidence to acquire* (action,
fidelity, executor/harness, cost) gives more useful progress under fixed GPU, token and wall-clock
budgets. Two constraints apply: Phase 1 must stay intact and be the fallback, and nothing may let
a policy bypass the frozen evaluator.

## Decisions

1. **A pluggable `EvidencePolicy` with a frozen `linear_v1`.** Its contract is `propose_actions /
   score / choose / update` over an `EvidenceState`, and the module is `researchloop.evidence`.
   `evidence.policy: linear_v1` is the default and leaves the Phase 1 loop as it was: the only
   addition is a passive DecisionTrace row per iteration. `adaptive_v1` is opt-in, and each
   mechanism can be switched off with `evidence.ablate`.

2. **Hooks, not a new state machine.** The loop states are unchanged. EXECUTE runs the
   `EvidenceController` when the policy is adaptive. EVALUATE runs the frozen Phase 1 evaluator
   on the first full-fidelity candidate measurement, then applies the paired test. REVIEW takes a
   routed harness. NEXT_ITERATION applies anti-thrash. All of it lives in
   `evidence/hooks.py` (a mixin) and touches `core/loop.py` in about a dozen lines.

3. **Every measurement is a Phase 1 experiment.** Same frozen argv, scheduler, GPU locks,
   supervisor and idempotent ids. Ids are deterministic (`<iteration>-r<attempt>-L<f>-p<pair>-
   <arm>`, with the Phase 1 id for the first full-fidelity candidate run), and every random choice
   is seeded from them. A crash mid-acquisition therefore resumes by re-submitting the same
   experiments, reusing their results and making the same decisions (tested).

4. **Scoring, in its initial form, as specified by the roadmap.**
   `(E[ΔU] + λ·I) / (ε + C)`. E[ΔU] is the expected improvement above the minimum effect under
   the current belief. I is the expected entropy reduction (bits) of "true effect > minimum"
   after the action (normal preposterior). C is the weighted cost, normalized by the run's budget
   where one exists. GPU-s, wall-s, tokens and USD are separate components; an unknown component
   is charged a fixed penalty and *reported as unknown*, never as zero. Budgets are feasibility
   constraints and are never traded against the score. Continuing to spend on a candidate must
   beat the opportunity value of a fresh candidate, computed with the same formula (the outside
   option). Policies are pure functions of the state, so every decision can be replayed.

5. **Fidelity ladder with a learned transfer model.** L0/L1 are the Phase 1 validation commands.
   L2/L3 are configured levels that override declared benchmark params. L4 is the frozen
   benchmark. The map is `D_full = a + b·D_low + e`, a Normal-Inverse-Gamma regression per
   candidate category, pooled when a category is small, fitted on this run's low/full pairs only
   (no long-term memory). Predictions made before full runs are scored later; when coverage falls
   short the predictive scale is inflated, and below a floor pruning is disabled. Until the model
   is calibrated, the ladder is fixed (screen, then full), which also trains the model.
   Low-fidelity *correctness* failures prune. Other low-fidelity quality metrics are never
   trusted. A random `audit_rate` of would-be-pruned candidates is measured at full fidelity
   anyway, which estimates false rejection. **Low fidelity alone never leads to ACCEPT.**

6. **Paired, alternated measurement with a bounded sequential test.** Each full-fidelity block
   measures the reference (the current best commit and params, in its own worktree) and the
   candidate, alternating the order (ABBA) to cancel drift. Looks are bounded by `max_pairs` and
   each gets alpha/K (Bonferroni), so peeking cannot inflate false accepts; stopping for futility
   is always allowed. The noise variance pools each earlier candidate's *repeated measurements of
   its own configuration* (residuals around its own mean), never differences between candidates.
   A candidate more than 2× noisier than the pool uses only its own data. Accept rule: the CI
   excludes 0 and the mean reaches `min_improvement_pct`. The stricter "whole CI above the
   minimum" rule is available. No accept is allowed with fewer than `min_df_accept` degrees of
   freedom. The single-run Phase 1 noise rule is replaced only for *significance*; every frozen
   constraint is checked on every full-fidelity candidate measurement.

7. **Anti-thrash from runtime records.** Failure categories come from the runtime's decision and
   override text and the evaluation (`engineer_failed`, `validation:<cmd>`, `constraint:<m>`,
   `timeout`, …), never from free agent text alone. N failures in a row in the same category
   inject a strategy-switch hint into the next hypothesis; M in a row stop the run. An identical
   candidate (same tree, params, benchmark, evaluator, environment and reference) reuses earlier
   evidence. An explicit RETRY always re-measures.

8. **Evidence-triggered, routed review.** Triggers: anomaly, quality failure with an apparent
   speed-up, conflicting evidence (low-vs-full disagreement beyond `conflict_sigma`, or paired vs
   single-run verdict), high-risk diff, promotion, random audit. `routing.mode: always|never` is
   the human override. Reviewers are chosen only from authorized harnesses (`reviewer_pool`), by
   Thompson sampling on a conservative Beta prior of this run's pass rate per harness, over
   pass-rate/cost. Same agent program + same model is never treated as an independent review;
   `require_independent` makes that a hard rule. Human approval gates are untouched.

9a. **Round 2: promotion-only pairing and device pinning.** `stats.pairing: promotion` makes
   the first full run an unpaired screen against the stored best. The fresh reference is
   measured, completing block 0 as (cand, ref), only when VoI favours confirming; an unconfirmed
   screen cannot be accepted. The screen's noise is the configured `unpaired_noise_pct`, inflated
   by this run's observed screen-vs-paired errors. `evidence.pin_device: baseline` (default) runs
   every evidence measurement on the baseline's GPU, so paired arms never straddle devices (a
   real failure seen on this workstation). Round-2 pre-registered result: better than round 1 in
   all worlds, still below linear_v1's gain; the defaults stay as in round 1 (RESULTS.md §6).

9b. **Round 3: real held-out task.** Real agents over ACP (Antigravity, Claude Code, Codex as reviewer)
   on `examples/attn-gpu`. Concurrent runs share one store, so GPU reservations serialize their
   measurements. A routed reviewer uses its harness's own `options.model`. Reviewer objections
   still go to a human (6 decisions, all made by the user). Pre-registered verdict: specific limit demonstrated (RESULTS.md §7).

9. **DecisionTrace + offline replay.** Every decision point stores the full state, candidate
   actions with scores and infeasibility reasons, the choice and the next observation
   (`decision_traces`). `researchloop evidence replay` re-runs any policy/config on the recorded
   states. The same config gives 100% agreement (tested, and verified on real GPU runs).

## Consequences

- With `adaptive_v1`, each candidate costs at least one reference run more than in Phase 1. In
  the simulation study and the real GPU run this is the dominant cost; see RESULTS.md. The
  paired test is the component that trades breadth for reliability.
- `min_df_accept` (added after the toy-cpu run, post-hoc) can force the first candidate of a run
  to use extra pairs even when its CI is already tight (observed on the GPU run: 4 pairs for a 66%
  speed-up).
- The simulator's baselines (fixed ladder, successive halving, fixed reviewer) exist only
  offline. Successive halving needs batches of candidates, which the sequential loop does not
  produce.
- Rollback: set `evidence.policy: linear_v1` (default). Migration 002 is additive, and Phase 1
  code paths ignore the new column and tables.
