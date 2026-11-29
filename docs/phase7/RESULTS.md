# Phase 7 results: ResearchLoopBench (rlbench-1)

Pre-registered in [PREREGISTRATION.md](PREREGISTRATION.md) before any confirmatory run. Design:
[../ADR-0007-researchloopbench.md](../ADR-0007-researchloopbench.md). Suite: [../../benchmarks/rlbench1/](../../benchmarks/rlbench1/README.md).
Generated tables: [results/summary.md](results/summary.md). Every test, oracle table and scored real run is in
[results/analysis.json](results/analysis.json). Development tables: [dev/summary.md](dev/summary.md).

```bash
uv run python scripts/phase7_study.py sim --split final --out docs/phase7/sim                   # ~3.5 min, 18 procs
uv run python scripts/phase7_study.py real --device rtx3070ti --work ~/rlbench7 --out docs/phase7/real   # ~2.2 h
uv run python scripts/phase7_study.py real --device a2000     --work ~/rlbench7 --out docs/phase7/real   # ~2.6 h (in parallel)
uv run python scripts/phase7_study.py analyze --sim docs/phase7/sim --real docs/phase7/real --out docs/phase7/results \
    --p6-db-dir <Phase 6 study db dir>
```

**What is committed:**
- **Simulated records** (`sim/*.jsonl.gz`, 62 k campaigns): not committed. The first command regenerates them bit
  for bit (test A2).
- **Real measurements:** cannot be regenerated, so they are committed as `real/raw.tar.gz` (oracle sessions and
  run descriptors). Unpack it in `docs/phase7/real` to re-run the oracle and re-test parts of `analyze`.
- **Scoring a run** also needs the run's state DB and git repo (136 MB). They stay on this workstation in
  `~/rlbench7/<device>/runs/`. Every scored record is in `results/analysis.json`.

**Read §7 (limits) before quoting a number.** "GPU-s" in §3–§4 are *simulated* GPU-seconds. In §2 and §5 they are
measured device-seconds of whole benchmark processes, including the ~1.5 s of Python, torch import and CUDA start-up
in each.

## 0. Pre-registration integrity

There was no authorization to commit, so the pre-registration is not a separate commit. The SHA-256 of the
pre-registration and of 36 code and task files went to [prereg-hashes.txt](prereg-hashes.txt) at 2026-11-28T06:05:29Z:
- both scripts;
- every `bench/*.py` and `cli/bench.py`;
- every contract, kernel and evaluator.

That was before any final instance ran. `sha256sum -c` passes after the study: no frozen file changed.

**Disclosed inconsistency.** For B2b, E2b and E3, the frozen study script's *prediction labels* say "uncertain",
while the frozen pre-registration says "pass". The script labels date from before the last dev round; the document
was updated after it, and the script was not. Both were hashed together. This report scores predictions against the
document. All three tests passed, so only the bookkeeping of definite vs uncertain predictions is affected.

Nothing was decided after the freeze. Several things were added afterwards and are marked *exploratory*: the
budget sweep of P4 (§4), the significance of censoring disagreements (§4), the anatomy of the real false accepts
(§5) and the telemetry summary (§2).

## 1. Engineering acceptance (A1–A4): the protocol works

| ID | Test | Value | Result |
|---|---|---|---|
| A1 | 11 contracts valid; evaluator SHA-256 and baseline trees match the files | 11/11 | pass |
| A1b | every generated real-run config conforms to its contract | 192/192 runs | pass |
| A2 | simulated records reproduce bit for bit with 1 worker | 228 records | pass |
| A3 | real ledgers complete (GPU-s, wall, tokens, calls, experiments); CPU time *missing* | 192/192 runs | pass |
| A4 | no leakage finding (splits, ids, namespaces, seed ranges, memory DB, 80 Phase 6 registries) | 0 findings | pass |

`tests/test_bench.py` has 25 tests, no tokens, no GPU. The full suite is 236 passed, 3 skipped (211 before Phase 7).
The tests cover:
- **Contract rules:** 12 kinds of invalid contract, including an unprotected evaluator, wall-clock GPU timing,
  missing telemetry, a final instance that is a variant of a dev instance, and proposals outside the knob space.
- **Conformance catches tampering:** a dropped constraint, an unprotected `bench/`, a raised budget, a changed seed,
  a lowered threshold, unpinned devices, a changed fidelity param, an edited evaluator file.
- **Ledger:** missing values stay missing through sums, merges and serialization.
- **Metrics:** AUC, censoring, Kaplan–Meier and RMST by hand, and a constructed case where the reached-only mean makes
  a slow policy look fast.
- **Statistics:** Holm, clustering of seeds, sample size, sequential stopping.
- **Leakage:** all four checks, against a real `MemoryStore` and synthetic audit logs.
- **Simulators:** determinism and independence from the worker count.
- **End to end:** a CPU toy task runs through the real scheduler and runtime (oracle → `linear_v1` and `adaptive_v1`
  loops → scoring), and re-running the oracle is idempotent.
- **Isolation:** `core/` does not import `bench`.

The dev run and the tests found two bugs in the benchmark before the freeze (pre-registration, "decided from
development" 5):
- the generated config capped VRAM even for CPU tasks, so every candidate failed;
- conformance compared a dev instance with the final shape.

## 2. Real measurement protocol (B1–B4)

Six tasks × two GPUs. Session s1: 5 randomized rounds × every config × 2 fidelities. Session s2: 3 rounds at full
fidelity, 1.6–2 h later. Together that is 1300 oracle measurements, none failed.

| task | valid configs | best valid config (both GPUs unless noted) | utility 3070 Ti | utility A2000 |
|---|---|---|---|---|
| kernel-gemm | 4/6 | fp16 (+tf32 ≡) | 82.9% | 82.3% |
| kernel-attention | 8/12 | SDPA + fp16 | 95.5% | 96.6% |
| kernel-norm | 4/6 | fused (fp32 on 3070 Ti, fp16 on A2000; within 1.5 points) | 75.3% | 76.8% |
| compression-lowrank | 6/10 | fp16 + rank 1024 | 88.6% | 86.3% |
| system-offload | 8/8 | pinned + prefetch + fp16 transfer | 54.2% | 34.3% |
| architecture-window | 6/8 | fp16 + window 512 | 93.0% | 92.6% |

| ID | Test | Value | Predicted | Result |
|---|---|---|---|---|
| B1a | test–retest practical class agreement | 1.000 (88 configs) | pass | pass |
| B1b | test–retest within combined 95% CI | 0.852 | uncertain | pass |
| B2a | median Spearman ρ (small vs full) ≥ 0.7 | 0.906 | pass | pass |
| B2b | some instance with ρ < 0.5 | GEMM: 0.14 (3070 Ti), 0.43 (A2000) | pass | pass |
| B3a | practical class agrees across GPUs | 0.977 (44 configs) | pass | pass |
| B3b | same best config on both GPUs in ≥ 4/6 tasks | 5/6 | uncertain | pass |

**What this says about measuring on these machines.**

- **The oracle protocol is reliable at the level decisions need.**
  - Every config kept its class (valid and ≥ 3%, or not) between sessions. The largest session-to-session shift
    was 2.9 points, on offload, 3070 Ti, where pageable host copies vary.
  - With randomized rounds and per-round ratios, the per-round SD is 0.01–1.3 points. *Two* rounds suffice to
    detect the 3% minimum on every instance (B4).
  - Within-session intervals are very narrow, so 15% of configs still differ between sessions by more than those
    intervals. Examples: GEMM on the A2000 differs by ≤ 1.1 points, all outside the CIs; norm on the 3070 Ti
    differs by ≤ 0.2. A "true utility" carries a session-level uncertainty that within-session intervals do not
    show.
- **Small fidelity is mostly informative, except where it is a trap.**
  - The median ρ is 0.91.
  - GEMM at 1024³ (ρ = 0.14 and 0.43) is the clearest trap. On the 3070 Ti, bf16 looks half as good as fp16 there
    (41% vs 64%), and TF32 sits between them (47%). At 4096³, bf16 and fp16 tie at 83%, with TF32 at 68%.
  - The window task (ρ = 0.69) is worse: at seq 1024 the float32 windowed kernels are *slower* than full attention
    (−33% and −127%), while at full size they are faster (+72% and +48%). One block plus its padded neighbour doubles
    the work, so the screen says the opposite of the full test.
  - This is the Phase 2 transfer failure ("1024³ under-predicts fp16"), now measured per task.
- **Device transfer holds.** Both GPUs are Ampere (sm_86).
  - 43 of 44 practical classes agree, and the best config is identical in 5 of 6 tasks.
  - The exception is norm, where fused fp32, fp16 and bf16 are within 1.5 points.
  - Offload is the biggest magnitude change: 54% vs 34%, because the A2000's PCIe link makes transfer even more
    dominant. The *ranking* is the same (ρ = 1.0).
- **Contention.** The A2000 drives the desktop.
  - Its gate was 70%. At round starts its utilization was median 0%, max 34%; 7 of 48 starts were above 10%. The
    run happened at night, so this is lighter than the 15–45% seen in development.
  - The RTX 3070 Ti was idle at every round start.
  - Temperatures were 34–69 °C (3070 Ti) and 35–55 °C (A2000).
  - **Telemetry limit:** the 0.5 s NVML sampler missed the boost clock in 2 of 650 runs per GPU, which recorded a
    maximum SM clock of 210 MHz. A ~2 s process is too short for that sampler.

**Pareto front of compression configs** (exploratory report; [results/summary.md](results/summary.md)):
- Every fp16 rank is on the speed/memory/error front. Only the fp32 full-rank baseline joins them.
- The quality budget (3%) admits rank ≥ 1024. Rank 768 is 2.5 points faster with error 0.050.
- A single "speed-up" number would hide that this is a quality trade-off.

## 3. Cross-phase replication on fresh instances (D tests)

All instances are new: namespace `rlbench1`, seeds outside every earlier range. Within each family, a pass needs the
predicted sign *and* Holm's correction.

| ID | Comparison | Value [95% CI] | Predicted | Result |
|---|---|---|---|---|
| D2.1 | P2: adaptive_v1 − linear_v1, regressions/campaign | −0.22 [−0.27, −0.17] | pass | pass |
| D2.2 | adaptive_v1 − linear_v1, metric bugs | −0.08 [−0.11, −0.05] | pass | pass |
| D2.3 | adaptive_v1 − linear_v1, final true gain (points) | −6.89 [−7.82, −5.95] | pass | pass |
| D2.4 | manual − adaptive_v1, gain | +3.46 [+2.76, +4.16] | pass | pass |
| D2.5 | ablate:info_gain − adaptive_v1, gain | −0.14 [−0.76, +0.49] | uncertain | fail |
| D2.6 | ablate:stats − adaptive_v1, regressions | +0.31 [+0.25, +0.37] | pass | pass |
| D2.7 | fixed_ladder − linear_v1, gain | +0.12 [−0.77, +1.01] | uncertain | fail |
| D4.1 | P4: graph − MCTS, gain | +7.65 [+5.46, +9.83] | pass | pass |
| D4.2 | graph − linear, gain | +25.76 [+23.13, +28.39] | pass | pass |
| D4.3 | graph without the hardware prior − graph | −11.93 [−13.25, −10.62] | pass | pass |
| D4.4 | graph without mechanisms − graph | −7.47 [−8.91, −6.02] | pass | pass |
| D4.5 | graph without interactions − graph | −0.97 [−1.53, −0.41] | uncertain | pass |
| D4.6 | discrimination: active − predicted gain, time-to-correct | −0.17 [−0.20, −0.14] of budget | pass | pass |
| D5.1 | P5: structured − no memory, gain | +7.76 [+5.52, +9.99] | pass | pass |
| D5.2 | structured − BM25, gain | +3.61 [+2.48, +4.74] | **fail** | **pass** |
| D5.3 | structured − full history, gain | +0.52 [−0.14, +1.17] | fail | fail |
| D5.4 | structured − success-only, misapplications | −0.99 [−1.11, −0.86] | pass | pass |
| D6.1 | P6: `iterated` overlays − v0, fresh in-distribution tasks (10 meta runs) | +1.06 [+0.46, +1.67] | pass | pass |
| D6.2 | same, fresh offload (unseen family) | +0.86 [+0.37, +1.35] | pass | pass |
| D6.3 | `no_gate` overlays − v0, regressions/campaign | +0.11 [+0.09, +0.14] | pass | pass |
| D6.4 | `iterated` median break-even ≤ 1000 tasks | 129,708 | fail | fail |
| D6.5 | every gated arm ≤ +0.08 regressions vs v0 | max +0.014 | pass | pass |

**What replicated, and what did not:**

- **Phase 2 replicates on new task families,** including its negative result.
  - The adaptive evidence policy accepts 0.22 fewer regressions and 0.08 fewer metric bugs per campaign.
  - It finds 6.9 points less true gain at equal GPU budget. On the unseen offload family the gap is −7.5.
  - The human-tuned configuration recovers half of the gap.
  - Removing information-gain scoring changes nothing measurable (D2.5).
- **Phase 4 replicates,** at the budget it was designed for. Graph search beats MCTS, and most of its advantage
  comes from the hardware prior and the mechanism relations. Interaction modelling adds a small but real point
  (D4.5). But see §4: at twice the budget the ranking reverses.
- **Phase 5 replicates, and one of my predictions was wrong.** I predicted D5.2 (structured vs BM25 on gain) to
  fail, from Phase 5's H5.1 failing against BM25.
  - H5.1 was about *repeated failures*. On *gain*, Phase 5's value test V2 found structured > BM25 (+0.084
    log-utility).
  - So the pass agrees with Phase 5. The miss is a misreading in the pre-registration, not a reversal.
  - D5.3 shows the same tiny advantage over full history as Phase 5's V3 (about +0.5 points, d_z = 0.20). Detecting
    it needs about 200 worlds; this study had 60.
- **Phase 6 replicates on never-seen tasks, with its cost.**
  - The final policies of the 10 `iterated` meta runs gain +1.06 over v0 (Phase 6 on its sealed set: +0.97).
  - On the unseen offload family they gain +0.86 (Phase 6: +1.52; the transfer gain is smaller here).
  - Without the gate, the overlays again buy +4.65 by accepting +0.11 regressions per campaign.
  - Break-even is still ~1.3 × 10⁵ deployment tasks.

## 4. Do the protocol's choices change conclusions? (E tests)

| ID | Test | Value | Predicted | Result |
|---|---|---|---|---|
| E1 | reached-only mean vs RMST rank some pair oppositely (P2, P4, P5) | 28 of 221 pairs | pass | pass |
| E2a | P2 rankings at 0.5× vs 2× budget differ | Kendall τ = 0.39 | pass | pass |
| E2b | some P2 pair reverses significantly with budget | 10 pairs | pass | pass |
| E3 | final utility vs RMST rank some pair differently (P2) | 5 pairs | pass | pass |
| E4 | treating proposal orders as tasks narrows the C4 interval | width ratio 0.91 | pass | pass |
| E5 | final utility vs AUC rank some pair differently (P2) | 4 pairs | pass | pass |

**What the roadmap's protocol requirements buy:**

- **Report more than one budget.** This matters most.

  | P2 (sim-evidence) | 0.5× | 1× | 2× |
  |---|---|---|---|
  | adaptive_v1 − linear_v1 | −6.48 [−7.18, −5.78] | −6.89 [−7.82, −5.95] | −2.36 [−3.75, −0.97] |
  | manual − linear_v1 | −5.19 [−5.87, −4.51] | −3.43 [−4.46, −2.40] | **+3.11 [+1.63, +4.59]** |

  - "Phase 1 beats the human-tuned Phase 2 policy" is true at Phase 2's budget and false at twice that budget. The
    rank of manual goes from 6th to 1st.
  - *Exploratory, P4:* graph search's lead over MCTS is +13.7 points at 0.5× and +7.7 at 1×. At 2× it is
    **−1.6 [−2.5, −0.7]**.
    - Graph search remains ahead on AUC (+8.0): it gets there sooner.
    - The hardware prior is worth 11.9 points at 1× but only 1.5 at 2×.
  - Phase 4's "graph search beats MCTS" and Phase 2's "linear finds more" are statements about *tight* budgets.
- **Do not drop censored campaigns.**
  - The reached-only mean understates time-to-target by about a quarter of the budget for every policy that often
    misses the target. Examples: adaptive_v1 0.64 vs RMST 0.88; BM25 0.37 vs 0.64.
  - It ranked 28 of 221 pairs the wrong way round.
  - In P2 and P4, those reversals were between policies whose RMSTs are statistically indistinguishable
    (exploratory check).
  - In P5, 9 of the 23 reversals are significant. For example, the equal-token-budget memory (`structured_budget`)
    looks *faster* than `no_conditions` by the reached-only mean (0.30 vs 0.33 of budget). By RMST it is
    significantly *slower*: no_conditions − structured_budget = −0.023 [−0.040, −0.005]. It reaches the target less
    often (55% vs 61%).
- **Final utility, AUC and time-to-target disagree only between near-tied policies here** (E3, E5: ablations within
  a point of each other, and fixed_reviewer vs linear_v1). They mattered on the real tasks (§5), where every arm ends
  at the same utility and only the anytime views separate them.
- **Seeds are not tasks** (E4). With four proposal orders per instance treated as independent, the C4 interval is 9%
  narrower. That is small here because the arms almost never differ, but it is the direction that inflates
  confidence.

## 5. Real loop comparison (C tests)

192 runs: 4 arms × 4 proposal orders × 6 tasks × 2 GPUs, with the fixed mock proposer, scored by the s1 oracle.

| arm | true utility | AUC | reached target | RMST (of budget) | GPU-s/run | wall s/run | experiments/run | false accepts/run |
|---|---|---|---|---|---|---|---|---|
| linear_v1 (Phase 1) | 77.78 | 73.11 | 0.88 | 0.18 | 16.5 | 27.9 | 9.7 | 0 |
| adaptive_v1 (Phase 2 defaults) | 77.78 | 57.12 | 0.88 | 0.37 | 63.6 | 82.2 | 26.8 | 0.04 |
| adaptive_p6 (Phase 6 promoted) | 77.78 | 57.14 | 0.88 | 0.37 | 63.3 | 81.9 | 26.7 | 0.02 |
| manual (Phase 2 round 2) | 77.73 | 60.94 | 0.88 | 0.32 | 52.0 | 68.9 | 22.9 | 0 |

| ID | Test | Value [95% CI], n = 12 instances | Result |
|---|---|---|---|
| C1 | constraint-violating accepts | 0 | pass |
| C2 | oracle regressions: adaptive_v1 ≤ linear_v1 | 0 vs 0 | pass |
| C3 | GPU-s, adaptive_v1 − linear_v1 | +47.1 [+39.4, +54.8] | pass |
| C4 | utility, adaptive_v1 − linear_v1, within ±3 | +0.00 [−0.00, +0.00] | pass |
| C5 | AUC, linear_v1 − adaptive_v1 | +16.0 [+12.2, +19.8] | pass |
| C6 | time-to-target, adaptive_v1 − linear_v1 | +0.19 [+0.13, +0.24] of budget | pass |
| C7 | utility, adaptive_p6 − adaptive_v1, within ±3 | +0.00 [+0.00, +0.00] | pass |
| C8 | GPU-s, adaptive_v1 − manual | +11.6 [+8.3, +15.0] | pass |

**What happened:**

1. **On six real tasks with large effects, the research policy changes the cost, not the outcome.**
   - In 45 of the 48 (instance, order) cells, all four arms end at the same configuration. In the other 3 they
     differ by ≤ 2.3 points.
   - The adaptive policies pay 3.9× the GPU-s (and 2.9× the wall time) of the Phase 1 loop. They reach the target
     0.19 of the budget later, and their AUC is 16 points lower.
   - The Phase 6 promoted overlay behaves exactly like v0 here, as in the Phase 6 trial.
   - This generalizes Phase 2 round 3's "specific limit" from one attention task with real agents to six tasks on
     two GPUs.
2. **Every arm misses the same interaction.**
   - On system-offload, prefetching helps only with pinned memory. When the fixed order proposes prefetch before
     pinning, prefetch shows no gain, is rejected, and is never retried.
   - Every arm loses the same 12.4 points of regret there. Better *evidence* does not fix a *proposal* problem; it
     is the case for Phase 4's interaction-aware search.
3. **The adaptive defaults made the only false accepts** *(anatomy exploratory)*.
   - **What:** three accepts, all on GEMM on the RTX 3070 Ti. Two were TF32 on top of fp16 (oracle +0.24 [−0.92,
     +1.40]). One was a literal no-op, the same configuration as the current best (oracle 0.0).
   - **How:** each was a sequential-test verdict after **one** pair. In the no-op case, the fresh reference process
     ran ~5% slower than the stored best (1.833 vs 1.742 ms), so the pair showed +4.75%. The test's interval
     (+3.6 to +5.9) comes from the 20 repeats *inside* each process. It cannot see between-process variation.
   - **Who avoided it:**
     - linear_v1 never accepted these: its threshold is noise_sigma × relative SD (9%).
     - The human-tuned `manual` configuration (`min_df_accept: 2`) made 54 one-pair accepts with none false.
   - **Cost and rate:** the utility cost was nil, but these are real false positives. The default-statistics arms
     made 113 one-pair accepts, 3 of them false (2.7%). The simulator did not show this; its
     between-measurement noise is modelled, real process-level noise is not.
   - **Regressions:** none were accepted by any arm. C2 holds trivially.
4. **The anytime views decide the comparison.**
   - By final utility (C4, C7) the arms are equivalent. By AUC, time-to-target and GPU-s, linear_v1 dominates.
   - The Pareto front over arms is {linear_v1, adaptive_p6}. adaptive_p6 is on it only through a utility edge of
     0.003 points, from a noise-level TF32 accept. A Pareto front without a tolerance is fragile at ties.
   - The pre-declared composite (utility +1, GPU-s −0.25, relative to linear_v1) is −71 for both adaptive arms and
     −54 for manual.

## 6. Scoreboard

There are 47 pre-registered tests: 43 passed and 4 failed. Of the 42 definite predictions (per the
pre-registration document; §0), 41 held. The miss is D5.2, predicted fail and passed, a misreading of Phase 5 (§3).
Of the 5 uncertain tests, 3 passed (B1b, B3b, D4.5) and 2 failed (D2.5, D2.7).

**By the decision rule:**
- A1–A4 pass, so ResearchLoopBench is a working protocol.
- **B tests:** the oracle is reliable at the decision level, but session-level shifts exceed within-session
  intervals. Small fidelity can be a trap (GEMM, window). Transfer between these two Ampere GPUs holds.
- **C and D tests:** Phases 2, 4, 5 and 6 replicate on fresh instances; Phase 2 also replicates on six real tasks.
- **E tests:** the protocol's machinery changes conclusions. Budget sweeps reverse two headline claims, and
  censoring changes significant comparisons in P5.

## 7. Limits

- **Simulated tasks are our own constructions.** The P2/P4/P5/P6 numbers are claims about those worlds, not about
  real research. The budget reversals show how much a conclusion depends on one modelling choice.
- **Real tasks:**
  - **The proposer is a fixed mock**, with no LLM agents. It isolates the loop policy and says nothing about agents.
  - **Few configurations (6–12) and large effects (20–96%).** That is good for testing the protocol, and bad for
    showing where careful evidence pays.
  - **Small:** two consumer Ampere GPUs, one desktop GPU under (light) contention. H3 video, multi-GPU tasks,
    weights or models with licences were not run.
- **GPU-s include process start-up** (~1.5 s per benchmark process). That penalizes policies that run many short
  experiments, as the adaptive ones do. This is the real cost on this runtime, but it is not kernel time.
- **CPU time is missing from every real ledger:** the Phase 1 supervisor does not record it. USD is 0 because the
  mock agents report it; real harnesses report it as unavailable.
- **The oracle's "true utility" has session-level uncertainty** of up to ~3 points (B1b), beyond its within-session
  CI. Scoring treats it as truth.
- **Not run:** P3 as a loop policy (no simulator; its benchmark row remains the Phase 3 accuracy study), dense RAG,
  and reproductions of external systems (AIDE², DGM).
- **Erratum (Phase 8, 2026-11-28).** The system-offload `prefetch` configurations return wrong outputs when
  `forward()` runs back-to-back, as the evaluator's unchecked warm-up does (cross-call buffer race in the frozen
  kernel; up to 199/200 wrong calls).
  - The oracle's "valid" label for them is therefore wrong, and the 12.4 points of offload regret in §5 are
    measured against an unsafe configuration.
  - See [../phase8/RESULTS.md](../phase8/RESULTS.md) §4.

## 8. Rollback

- Delete `src/researchloop/bench/`, `src/researchloop/cli/bench.py`, the `bench` lines in `cli/main.py`,
  `benchmarks/`, `scripts/phase7_*.py` and `tests/test_bench.py`.
- Nothing in the runtime, its schema, defaults or earlier phases' files changed. Earlier frozen files still verify:
  Phase 5's and Phase 6's `sha256sum -c` pass.
