# Phase 8 pre-registration: whole-system benchmark against the roadmap references

Status: written after two development runs (pilot, §8) and before any confirmatory run. It is frozen by SHA-256 in
[prereg-hashes.txt](prereg-hashes.txt), together with the driver, the measurement tool and the frozen Phase 7 task
files. There was no authorization to commit.

## 1. Question

Does ResearchLoop, run as a whole system with Orca as the entry point, beat the reference systems listed in
[docs/roadmap/08_references.md](../roadmap/08_references.md)? The comparison uses ResearchLoopBench (rlbench-1,
Phase 7) real GPU tasks, the same agent and the same budget for every arm.

"Phase 8" here is the roadmap's file 08 (references). The roadmap's rule for that file is that reference systems
are reproduced where possible, and otherwise compared through clearly labelled mechanism-level controls, with no
claim to beat the original system ([07_researchloopbench.md](../roadmap/07_researchloopbench.md), baselines).

## 2. Which references are run, and how

| reference (08) | in this study | why |
|---|---|---|
| Orca (stablyai/orca) | **arm `orca`**: one Orca-supervised Codex worker, the task, the measurement tool, the budget, no loop protocol | runnable as-is (Orca 1.4.278 headless, verified in Phase 1 M3) |
| autoresearch (karpathy) | **arm `autoresearch`**: its `program.md` protocol adapted to the task (baseline first; edit, commit, run, keep only on strict improvement, else `git reset`; untracked `results.tsv`; never stop until the budget ends it), run by the same Orca Codex worker | autoresearch *is* a protocol for a coding agent, so the protocol reproduces at full fidelity. Adaptations: the edited file, the metric, the budget in place of a 5-minute wall clock, and constraint failure counted as a crash |
| pi-autoresearch | **covered by arm `autoresearch`** (decision rule) | its keep rule is the same (strictly better than the best kept result; ties discarded by default). Its backpressure (`checks_failed` blocks a keep) is the constraint rule above. Its MAD "confidence" is advisory and does not change decisions. Hooks, anti-thrash and context rotation are opt-in example scripts, not core behaviour. The pi agent itself is not run (it needs its own provider API key) |
| Outerloop | not run as a system | its mechanisms (trusted kernel, independent evaluation, budgets) are ResearchLoop's own trusted runtime, present in every arm here through the shared scheduler, budget and oracle scoring |
| ShinkaEvolve, AlphaEvolve, AIDE², Arbor, KernelAgent, AutoKernel, compute recovery | **not run** | each needs its own LLM API keys (ShinkaEvolve, AIDE², KernelAgent), is not open source (AlphaEvolve), or targets a different artifact (Triton kernels, full models). Mechanism-level stand-ins already exist from Phase 7 (simulated): evolutionary and MCTS search vs graph search (P4), multi-fidelity cascades (P2). They are cited, not re-run, and are not "the reference systems" |
| NVML, Nsight | tools, not baselines | – |

So the confirmatory question narrows to: **ResearchLoop vs Orca alone, and ResearchLoop vs the autoresearch /
pi-autoresearch protocol**, with the same model, tools, hardware, tasks and budget.

## 3. Arms

Every arm uses the same agent: Orca 1.4.278 (`orca-ide serve --bind 127.0.0.1 --no-pairing --refuse-public`,
started with `env -i` and `CUDA_VISIBLE_DEVICES=` empty) dispatching **Codex** workers (Orca's bundled codex-cli
0.172.0, ChatGPT login, harness-default model). Workers cannot see a GPU. Every GPU measurement goes through
ResearchLoop's scheduler, with a whole-GPU reservation on the run's pinned GPU, NVML telemetry and the frozen
rlbench-1 evaluator.

| arm | what runs |
|---|---|
| `researchloop` (whole system) | ResearchLoop runtime (Phase 1). Phase 2 evidence policy `adaptive_v1` with the Phase 6 promoted overlay (`stats.alpha: 0.075`, = Phase 7 `adaptive_p6`) and the contract's small fidelity. Phase 4 hypothesis graph (enabled, mechanisms compute/memory/launch/pcie/precision, `skip_duplicates`). Phase 5 memory (structured, read-only, namespace `prior` = 31 experiences ingested from the Phase 1–4 real runs and Phase 4 controlled observations; no rlbench data). Phase 3 hardware prior on kernel-gemm only, the one task a workload template matches (`gemm`); it never accepts. Coordinator, engineer and reviewer are Orca Codex workers |
| `orca` (reference) | one Orca Codex worker: task statement, constraints, knob space, measurement tool (full or small fidelity), budget, deliverable |
| `autoresearch` (reference) | one Orca Codex worker following the adapted autoresearch program (§2) on branch `autoresearch/<tag>` |
| `rl_core` (secondary, optional) | ResearchLoop Phase 1 runtime only (`linear_v1`), same Orca agents. It runs only if the provider quota allows after the primary arms; it is not part of any primary test |

## 4. Tasks, budget, track

- **Tasks.** The six rlbench-1 real tasks (kernel-gemm, kernel-attention, kernel-norm, compression-lowrank,
  system-offload, architecture-window). Instances `final-3070ti` (RTX 3070 Ti, idle) and `final-a2000` (RTX A2000,
  display GPU, measured under desktop contention as in Phase 7). That is 12 instances, 1 run per arm per instance.
  The run order rotates over arms within each task.
- **Knob track.** Only `rl_candidate.json` may change, and only to declared knob values. `kernel.py`, `bench/` and
  the contract are protected in every arm. ResearchLoop's protected-path check enforces this. For the reference
  arms the measurement tool refuses a changed tree, and a committed `kernel.py` change voids the answer.
  - *Why:* the evaluators time `forward(state)` after an untimed `prepare(...)` that receives the inputs. An
    open-code agent could precompute the output there and look arbitrarily fast. The knob track removes that
    surface, and every answer then has an exact oracle score.
- **Budget (contract).** GPU device-seconds 150–180, and 4–5 candidates (the contract's iteration budget): loop
  iterations for ResearchLoop, distinct non-baseline configurations for the reference arms (re-measuring costs
  GPU-s only). Every arm also has a 3600 s wall-clock cap.
- **Answer.**
  - ResearchLoop: the run's best accepted commit.
  - Reference arms: the committed `rl_candidate.json` at HEAD when the worker finishes (uncommitted changes are
    ignored).

## 5. Scoring and metrics

- **Score.** Every answer is scored by the Phase 7 oracle session s1 of its instance (5 randomized rounds, frozen
  evaluator). Its true utility is the mean per-round time reduction vs the baseline in %, and 0 if any round
  violated a hard constraint. A run's own measurements are never its score.
- **Anytime curve.** One point per change of incumbent, at the GPU-s spent when the change was decided:
  - ResearchLoop: at each accepted iteration;
  - reference arms: when the committed configuration was measured, or at commit time if it was never measured
    after the commit.
- **Primary metrics:**
  - final true utility;
  - AUC of the utility-vs-GPU-s curve over the contract budget;
  - GPU device-seconds spent.
- **Secondary metrics:**
  - censored time-to-target (RMST, fraction of budget; target = contract `target_gain_pct`);
  - wall time;
  - tokens: from the Codex session logs whose cwd is inside the run directory. Input includes cached input; the
    uncached figure is reported too;
  - oracle false accepts (accepted change with true effect < 3%);
  - constraint violations;
  - regressions;
  - regret vs the best valid configuration.
- **Statistics.** Differences are `researchloop − reference`, paired by instance (n = 12), with a 95% t interval
  and a two-sided p.
  - Primary family: {utility, AUC, GPU-s} × {orca, autoresearch} = 6 tests, Holm at α = 0.05.
  - Equivalence margin for utility: ±3 points (as Phase 7 C4).

## 6. Decision rule

For each reference X:
- **ResearchLoop outperforms X** if it is non-inferior on utility (95% CI lower bound > −3), Holm-significantly
  better on at least one primary metric, and Holm-significantly worse on none.
- **X outperforms ResearchLoop** if ResearchLoop is Holm-significantly worse on at least one primary metric and
  better on none.
- **Otherwise: no difference shown.** This includes equivalent outcomes at different costs that fall short of
  significance.

The headline answer to "do we outperform the references?" is **yes** only if ResearchLoop outperforms both `orca`
and `autoresearch`.

## 7. Predictions (made before the confirmatory runs)

From Phase 7, where all four loop policies reached the same configuration in 45/48 real cells and the adaptive
policy cost 3.9× the GPU-s, and from the observation that an LLM can read the knob semantics from `kernel.py`:

| ID | prediction | expected |
|---|---|---|
| H1 | utility: researchloop − orca and researchloop − autoresearch both within ±3 (95% CI inside ±3) | pass |
| H2 | GPU-s: researchloop > orca and researchloop > autoresearch (Holm-significant) | pass |
| H3 | AUC: researchloop < autoresearch (Holm-significant) | uncertain |
| H4 | false accepts: autoresearch ≥ researchloop in total over the 12 instances | uncertain |
| H5 | no arm's final answer violates a hard constraint (12/12 in every arm) | pass |
| H6 | tokens: researchloop > each reference (paired mean > 0) | pass |
| H7 | system-offload: every arm ends at a configuration with both `pinned` and `prefetch` on both GPUs (the interaction the Phase 7 mock proposer missed in every arm) | uncertain |
| H8 | headline (§6): ResearchLoop outperforms both references | **fail** |

## 8. Development (pilot) and what it decided

Pilot runs on final-3070ti in `~/rlbench8/pilot`, not part of the confirmatory set:
- `orca` on kernel-gemm;
- `autoresearch` on system-offload;
- `researchloop` on kernel-gemm: one failed attempt (below), then one complete run.

What they decided:
1. **Orca adapter bug (fixed).** Orca 1.4.278 discovers a new external worktree only on a periodic scan, ~20–25 s
   after `git worktree add`. Until then `terminal create` answers `selector_not_found`. The adapter treated that
   as fatal, so every ResearchLoop engineer task failed.
   - The adapter now retries for up to 90 s (`worktree_discovery_timeout_s`; test
     `test_orca_waits_for_worktree_discovery`).
   - This wait is a real cost of ResearchLoop's worktree-per-iteration design under Orca. It stays in the
     `researchloop` arm's wall time.
2. **Measurement tool.** Snapshots and artifacts moved under the project's allowed roots (the scheduler rejected
   the first layout).
3. **Agent and model.** gpt-6.2-sol at medium effort (codex-cli 0.172.0), read from the Codex session logs.
4. **Provider quota.** The plan is ChatGPT Plus. At the pilot the weekly window stood at 69%. The driver stops
   dispatching new runs once either Codex window reaches 85% (`QUOTA_STOP_PCT`). The pilots alone moved the 5-hour
   window from 5% to 14% (~0.33 M tokens per point), so the full design (~30 M tokens) is not expected to fit in
   one 5-hour window. See §9 for the execution order.
5. **Budget use.** Both reference pilots reached the oracle-best configuration of their instance and spent 22–24
   of 150 GPU-s. The candidate count, not GPU-s, binds for them.
6. **The whole-system pilot ran every layer.**
   - **Run:** kernel-gemm, 4 iterations, 13 Orca dispatches (4 hypothesize, 4 implement, 2 review, 3 decide), all
     succeeded.
   - **Layers active:** 20 graph nodes; 3 hardware-model predictions; memory context shown 4 times; 12 evidence
     decision traces.
   - **Path:** it accepted TF32 (oracle +67.7), then fp16+TF32 (82.9, the oracle best), and rejected bf16 (error
     0.0039 > 0.002). Iteration 4 re-proposed the incumbent, so no commit was made and it was rejected.
   - **Cost:** 33.9 GPU-s, 635 s wall, 1.56 M tokens (209 k uncached).
   - **Comparison:** the `orca` pilot on the same instance used 23.5 GPU-s, 79 s and 0.45 M tokens for 82.8.
   - **Timing of the predictions:** §7 was drafted before this run finished and was not changed after it.
7. **Day-of re-test.** A Phase 8-day oracle re-test (session s3, 3 rounds, full fidelity) is added after the agent
   runs. It is a robustness check: final utilities are re-scored with it and reported, but the primary score stays
   the s1 table.

## 9. Failure handling

- A run that fails because of the provider quota (`usage limit`, `hit your … limit`) before its first candidate is
  re-run after the quota resets. Every other failed or partial run is kept and scored as it stands; an unanswered
  run is scored as its baseline. All failures are reported.
- **Execution order.** final-3070ti first (all three arms, 2 concurrent runs), then final-a2000. Runs the quota
  guard skips are resumed after the window resets, with the same frozen code. If the quota cannot support every
  primary run, the rest are reported as not run. No arm is dropped from a
  comparison on some instances only: comparisons use instances where both arms ran (paired), and the dropped count
  is reported.
- A protocol deviation by an agent is kept and reported, never repaired. Examples: editing a protected file, or
  measuring outside the tool (impossible here without a visible GPU).

## 10. Limits known in advance

- n = 12 instances × 1 run: agent run-to-run variance is not separated from the instance effect.
- Knob spaces are small (6–12 configurations) and the effects are large. This favours cheap, greedy protocols.
  It was Phase 7's limit too.
- One model family (Codex). The result is about loop protocols with that agent, not about the agent.
- The references are reproduced at protocol level, not as the original codebases (pi agent, Orca's own
  coordinator agents).
- The s1 oracle is from the Phase 7 session (2026-11-28 early morning). Session-level shifts of up to ~3 points
  were measured there (B1b).
