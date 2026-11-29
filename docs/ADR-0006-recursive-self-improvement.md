# ADR-0006: Phase 6 resource-constrained recursive self-improvement

Status: accepted (2026-11-27). Builds on ADR-0001–0005 without changing them. Roadmap:
[docs/roadmap/06_phase6_recursive_self_improvement.md](roadmap/06_phase6_recursive_self_improvement.md).
Pre-registration: [phase6/PREREGISTRATION.md](phase6/PREREGISTRATION.md). Results: [phase6/RESULTS.md](phase6/RESULTS.md).

## Context

Phases 2–5 each added a pluggable *research policy* to the runtime: how to buy evidence (Phase 2), how to use a
hardware model (3), a hypothesis graph (4), and memory (5). The Phase 2 policy was tuned once, by hand: the
round-2 grid search over 183 configurations ([phase2/PREREGISTRATION-2.md](phase2/PREREGISTRATION-2.md)). Phase 6
asks whether the system can do that tuning **itself**, repeatedly, under a fixed budget, and whether the gains
hold on tasks it never saw:

- **H6.1:** offline replay plus real held-out validation lets a meta loop find research-efficiency gains that
  transfer across tasks.
- **H6.2:** counting the cost of searching, evaluating and deploying policies, the cumulative net benefit over
  many tasks beats the best static configuration.
- **H6.3:** without adding resident agents, recursive improvement stays reliable, stays within resource limits,
  and keeps producing confirmed gains over several generations.

Related work, checked online at the start of this phase:
- [AIDE²](https://arxiv.org/abs/2609.26457) rewrites a research agent's own code. It keeps the version that
  scores best on a *private* selection grade, then checks transfer on external benchmarks. It reports noise-driven
  false accepts and no total meta cost.
- The [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954) keeps an archive of self-modified agents, with
  staged evaluation. Parent selection stays outside the mutable surface. It reports objective hacking when the
  agent could reach its own checks.
- Anthropic's [*When AI Builds Itself*](https://www.anthropic.com/institute/recursive-self-improvement) (June 2026)
  defines RSI as AI autonomously building its successor, and says plainly that we are not there yet. It measures
  uplift with like-for-like comparisons against a floor and a ceiling, with cost (agent-hours, compute) next to
  the result. It discounts self-reported or proxy signals, and it stresses keeping the ability to oversee, verify
  and pause.

Two lessons shape this design. Only the *policy* is mutable; the selection grade, the evaluator and the gate are
not. And a claim of self-improvement needs an independent check of the outcome and its full cost, not the
system's own score.

## Decisions

1. **An external, optional package (`researchloop.rsi`).** Nothing in `core/` imports it (tested). The meta loop
   writes versioned policy *overlays* to its own registry. A project uses one only when a human runs
   `researchloop rsi export --merge-into`. With the meta loop unused, the runtime is the ordinary Phase 1–5
   runtime. Rollback is the same command with an earlier version, or plain git on the project config.

2. **The mutable object is the Phase 2 evidence policy, as declarative parameters only** (roadmap 6.3: "initially
   only config, prompts and explicit plugins").
   - `rsi/surface.py` is an explicit allow-list of 24 knobs with types and bounds: pairing, alpha, pair caps,
     variance df, noise priors, accept rule, prune and audit rates, scoring weights, anti-thrash, review routing,
     and on/off switches for mechanisms. Anything else is refused, not ignored.
   - Explicitly protected: fidelity level params/commands (execution surface), cost weights and budgets, the
     reviewer pool, reviewer independence and triggers, high-risk paths, the hardware-model path, device pinning,
     seeds, and `routing.mode: never` (switching review off weakens oversight).
   - **A field is mutable only if the trusted evaluator exercises it.** `routing.high_risk_lines` was removed from
     the surface after development showed the simulator never uses it: a change nobody can measure cannot be
     promoted.
   - A candidate is a minimal change: one field, or two coupled fields under one hypothesis. The kernel
     recomputes `parent + diff` itself and refuses a candidate whose claimed overlay differs (tested with a lying
     proposer).
   - Applying an overlay to a real project keeps that project's protected fields (tested on the toy example).

3. **Trusted kernel** (`rsi/meta.py`, `registry.py`, `evaluate.py`, `gate.py`, `tasks.py`). It owns everything a
   proposer could gain by changing:
   - **Evaluation.** The candidate policy runs inside the Phase 2 runtime controller in the Phase 2 simulator.
     It is scored with ground truth it only ever sees through noisy measurements: true speed-up at the task's
     fixed GPU budget, accepted regressions and metric bugs, tokens, and time to a 5% target.
   - **Tasks and splits.** Five parametric task families. Four (`kernel`, `systems`, `fragile`, `screen_trap`)
     are used for dev, promotion, canary and final. The fifth (`offload`) appears **only** in the final set, as the
     cross-task transfer test.
     - Dev tasks are fresh each generation.
     - Promotion uses a fresh, family-stratified **rotating** sample of a finite pool.
     - The canary uses never-used tasks.
     - The final set is **sealed**: the registry lets a meta run open it once, and the meta loop refuses any
       evaluation on it (tested).
   - **Registry.** A separate SQLite DB.
     - Immutable versions; the active version is derived from `promote` / `rollback` events.
     - An **append-only, hash-chained audit log**. UPDATE/DELETE are refused by triggers, and `verify()` detects
       raw edits (tested).
     - A per-campaign **resource ledger** by purpose: diagnosis, static, dev, promotion, canary, final, proposer.
       Cache hits are free, so nothing is double-charged.
     - A frozen, hashed meta config, so resuming with a different config is refused.
     - A human **stop** request, honoured at the next checkpoint.
   - **Budgets.** A hard meta budget in simulated GPU-s. A generation does not start unless it can be paid for.

   This is tamper-*evidence* within one trust domain, not OS isolation. The roadmap requires OS-level isolation
   before the mutable surface may include code. It does not include code (decision 2).

4. **Generation protocol** (roadmap 6.3):
   1. diagnose the incumbent on fresh dev tasks;
   2. propose k candidates;
   3. static and adversarial checks (re-validation, then a stress check on high-bug tasks);
   4. screen on dev tasks;
   5. **independent promotion gate**;
   6. **canary/rollback**.

   The gate and the canary are pre-registered and immutable:
   - **Gate.** Paired with the incumbent on the same tasks and seeds, clustered by task. It requires:
     - the one-sided lower bound of the mean true-gain difference > 0 (α = 0.05, Bonferroni over finalists);
     - the regressions upper bound ≤ +0.08 per campaign;
     - metric bugs ≤ +0.03;
     - tokens ≤ 1.1×;
     - no family mean below −1 point.
   - **Canary.** The promotion is kept only if the gain *replicates* (mean > 0) on never-used tasks without a
     reliability drop. Otherwise the kernel rolls back.
     - **Why replication:** false promotions *accumulate* over generations.
     - **What the replication costs:** about half of the null candidates that slip through the gate get rolled
       back, at no extra campaigns.

5. **Proposers only suggest** (`rsi/propose.py`):
   - **`local`:** one random knob (baseline).
   - **`diagnosis`:** reads the incumbent's measured diagnostics (full runs per candidate, missed winners,
     regressions, audit false rejections, review yield, repeated failures). It applies directed rules, each
     with a stated hypothesis. Its rule weights are **learned from the kernel's verdicts** on its earlier
     candidates: the *meta-policy* adapting.
   - **`agent`:** an LLM through any harness adapter (the coordinator role, time-shared, so no new resident agent).
     It runs with a read-only permission policy, and its JSON is data: only validated diffs are used, and refusals
     are logged.

6. **Two meanings of "recursive", both tested** (roadmap 6.4: generations, not a single prompt improvement):
   - **Iterated self-improvement.** Each promoted version is the parent of the next generation, and is judged on
     new tasks.
   - **Self-referential improvement** (`screen: recursive`). The dev screen *is* the Phase 2 `EvidenceController`,
     treating candidate policies as candidates and dev tasks as paired blocks. It runs with the **currently
     promoted research policy**, so improving the research policy also changes how the system researches its own
     improvements.
     - The gate stays outside this loop.
     - `evidence_fixed` (the controller with the frozen base policy) separates "using the controller" from
       "using the *improved* controller".

7. **Equal-budget comparisons.** Every arm gets the same meta budget (1.5 M simulated GPU-s), with the roadmap's
   baselines:
   - static policy (v0);
   - manual tuning (the Phase 2 round-2 configuration);
   - one-shot meta optimization (one generation, 120 candidates);
   - iterated;
   - recursive;
   - ablations:
     - no independent gate (offline only, never deployable);
     - no rotation;
     - local proposer;
     - no rule learning.

   Net benefit is reported as the break-even number of deployment tasks: meta GPU-s ÷ per-task time-to-target
   saving. There is no single arbitrary weight.

## Consequences

- See [phase6/RESULTS.md](phase6/RESULTS.md).
- Rollback:
  - stop using an exported overlay, or `rsi rollback --to <v>` followed by `rsi export`;
  - delete the registry DB;
  - no run-state migration was added.
- The Phase 2 simulator gained one additive field (`trajectory`, the true gain after each accept), used for
  time-to-target.
- Not done:
  - the mutable surface excludes code and prompts (code needs OS isolation first);
  - memory (Phase 5) and graph (Phase 4) policies are not yet mutable, because their simulators are separate;
  - the meta loop's evaluation is simulated: real campaigns would make each candidate evaluation cost real GPU
    hours and agent tokens, which is exactly what H6.2 accounts for.
