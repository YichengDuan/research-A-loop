# ADR-0004: Phase 4 causal hypothesis graph

Status: accepted (2026-11-27). Builds on ADR-0001/0002/0003 without changing them. Roadmap:
[docs/roadmap/04_phase4_causal_hypothesis_graph.md](roadmap/04_phase4_causal_hypothesis_graph.md). Pre-registration:
[phase4/PREREGISTRATION.md](phase4/PREREGISTRATION.md). Results: [phase4/RESULTS.md](phase4/RESULTS.md).

## Context

Phases 1–3 decide *how much evidence* to collect about one candidate at a time and *what a candidate will
probably do* on this hardware. Nothing keeps track of *why* candidates win or lose, which explanations
compete, or how optimizations interact once combined. Phase 4 asks whether an explicit, evidence-gated
mechanism graph reduces wasted exploration (H4.1), whether choosing experiments that separate competing
explanations finds the real bottleneck faster (H4.2), and whether measuring pairwise interactions improves
combinations (H4.3).

## Decisions

1. **A separate, optional plugin (`researchloop.hypgraph`).** `hypothesis_graph.enabled: false` is the
   default. In that state the loop writes no graph rows, adds no context and gates nothing (tested). Each
   mechanism can be switched off with `ablate:`. The Phase 1 `Hypothesis` contract is unchanged; when the graph
   is enabled the coordinator gets `GraphHypothesis`, which adds two optional fields (`mechanism`,
   `competing_explanations`).

2. **Two structures (schema `hg-4.0`).** The *Version DAG* (`VersionNode`) mirrors git lineage: commits, the
   interventions each carries, and status (baseline / candidate / accepted / rejected / merged). It never
   rewrites git. The *hypothesis graph* has the roadmap's node kinds (Hypothesis, Mechanism, Intervention,
   Condition, Experiment, Observation, Constraint, Outcome) and relations (supports, refutes, depends_on,
   conflicts_with, synergizes_with, shares_mechanism, transfers_to). Structural relations (explains, targets,
   tests, produced, competes_with) are kept separate. Storage is SQLite edge/node tables with JSON bodies
   (migration 004), per run. There is no graph database and no cross-run memory.

3. **Claims are gated by evidence, and the code enforces it.** Every relation has a scope (code version,
   device, workload signature), a source, a status (proposed / supported / refuted / inconclusive), evidence
   ids and an audit trail. Anything from an LLM enters as `proposed`. LLMs and models (Phase 3 predictions)
   can never change a status. `supported` / `refuted` need an `EvidenceRecord` that has experiment ids and an
   isolated intervention and comes from a promoting design (controlled, factorial, paired, single full-fidelity
   run). A promoted claim adopts the evidence's scope and is reported only inside that scope. A claim pinned to
   one scope cannot be promoted by evidence from another. Evidence from different scopes is never pooled.
   `causal=True` is allowed only for a local controlled design (single-factor controlled or 2×2 factorial,
   isolated, no declared confounders). A human may override a status, and the override is audited as such.

4. **Loop integration through hooks only** (`hypgraph/hooks.py`, about 15 lines in `core/loop.py`).
   - At HYPOTHESIZE the coordinator gets the findings in scope, the interventions already tried, mechanism
     tallies, constraint conflicts, combination proposals and guidance.
   - At DECIDE, inside the decision's own transaction, the iteration's measurements become evidence for the
     claim "this intervention improves the objective by ≥ min in this scope":
     - a paired accept, or a significant single run, makes it supported;
     - a paired futile result, a single run with no improvement, or a failed frozen constraint makes it refuted;
     - anything else makes it inconclusive.
   - A single candidate's result never promotes a mechanism-level claim.
   - `skip_duplicates` (opt-in) rejects, before IMPLEMENT, a hypothesis whose intervention already has a
     decisive result in the same scope, and cites the earlier evidence.
   - The graph never changes a decision, an evaluation, a budget or a quality gate.

5. **M4.1: active discrimination.** Competing hypotheses plus a catch-all ("none of these", broad predictive).
   Each intervention declares, before it runs, the observation each hypothesis predicts. The choice is
   `argmax I(H;Y|a) / (ε + C(a))`: exact Gaussian-mixture mutual information by quadrature, with an optional
   Phase 2 utility term. Non-isolable or confounded interventions are infeasible. The posterior is updated by
   Bayes. Supported means posterior ≥ 0.9 plus an isolated observation; refuted means posterior ≤ 0.05; when
   the budget ends, the rest is inconclusive.

6. **M4.2: pairwise factorials.**
   - Each block measures all four cells (00 / 10 / 01 / 11) in a balanced Williams order, on the same base,
     inputs and device. A scope mismatch is an error.
   - The utility is U = −ln latency, and only when quality passes. The interaction δ = U11 − U10 − U01 + U00
     gets a t interval over blocks.
   - The raw-latency contrast and per-cell changes are always reported too, because the sign depends on the
     scale.
   - Compatibility prechecks run first: parameter clashes, format conflicts, declared conflicts, shape changes.
   - The combination is merged only when U11 − U(best single) has a CI above 0, and the merged version is then
     flagged for an independent retest.
   - Only pairwise interactions are estimated: no fractional designs.

7. **M4.3: graph-driven search.**
   - A candidate carries mechanism, predicted keep-fraction, preconditions, cost and risk.
   - Beliefs: a Dirichlet over mechanism time shares (Phase 3 prior when available; profile observations;
     Amdahl update after an accept, so the bottleneck migrates) and a Beta per precondition.
   - Score: `(E[(D−min)+]·P(conditions) + λ·I + ν·novelty − ρ·risk) / (ε + C)`.
   - After a shared failure, a doubtful precondition is prechecked cheaply rather than banned wholesale.
   - A mechanism is capped at `max_streak` picks in a row unless it is credibly dominant, and rephrased
     duplicates (the same intervention key) are never re-measured.

8. **Runtime designs reuse the Phase 1 path** (`hypgraph/runner.py`, `researchloop graph factorial|discriminate`).
   Every cell or intervention is a commit on the same base (the candidate file written as an Engineer would)
   and a Phase 1 experiment with an idempotent id, run behind the scheduler. The merged cell is a real merged
   version in the Version DAG.

9. **Phase 3 model as priors and predictions** (`hypgraph/hardware.py`, added after the first real test). It
   reuses the evidence layer's workload template.
   - The schedule of the current best configuration gives a mechanism prior (pcie / launch / memory / compute)
     for the coordinator context.
   - Each parameter-level hypothesis gets a predicted effect before implementation. It is stored as
     `prediction` evidence (source `model`, never promoting) and checked against the measurement.
   - The model abstains when it has no builder for a change (code edits).
   - Ablation: `hardware_prior`.

10. **Intervention identity = declared parameters + normalized description** (amended after the real test:
    parameters alone conflated different code changes). Human rejections become human-sourced constraints.

## Consequences

- See RESULTS.md for what held. The interaction-aware combination is not better than simply measuring the
  cumulative combination step by step (greedy sequential) in our simulation, and the factorial estimates added
  little over the compatibility precheck. In a sequential loop, factorials are worth their cost mainly where
  versions are combined *blindly* (parallel branches) or where the scale question matters.
- The graph's search advantage in simulation depends strongly on the hardware prior (an assumption).
- Rollback: `hypothesis_graph.enabled: false` (default). Migration 004 is additive.
- Not done: H3-scale tasks, cross-run transfer (`transfers_to` exists
  in the schema but nothing promotes it; that is Phase 5 territory).
