# Phase 8 results: whole-system benchmark against the roadmap references

Pre-registered in [PREREGISTRATION.md](PREREGISTRATION.md) before any confirmatory run. Design:
[../ADR-0008-whole-system-benchmark.md](../ADR-0008-whole-system-benchmark.md). Generated tables:
[results/summary.md](results/summary.md) (arms, per-instance answers, context, re-test) and
[results/tests.md](results/tests.md) (H1–H8, decision rule). All scored records are in
[results/analysis.json](results/analysis.json).

```bash
env -i HOME=$HOME USER=$USER PATH=$HOME/.local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES= \
    orca-ide serve --bind 127.0.0.1 --no-pairing --refuse-public          # Orca first; workers see no GPU
uv run python scripts/phase8_system.py run --device rtx3070ti --workers 2   # 18 runs (3 arms x 6 tasks)
uv run python scripts/phase8_system.py run --device a2000 --workers 2       # 18 runs
uv run python scripts/phase8_system.py retest --device rtx3070ti            # Phase 8-day oracle re-test (s3)
uv run python scripts/phase8_system.py retest --device a2000
uv run python scripts/phase8_system.py analyze --out docs/phase8/results
uv run python scripts/phase8_verdict.py --out docs/phase8/results
```

Agent runs spend real tokens: Codex on the operator's ChatGPT plan. Run data (repos, state DB, measurement logs,
Codex session logs) stays in `~/rlbench8` and `~/.codex/sessions`; it is not committed.

**Read §8 (limits) before quoting a number.** Only half of the pre-registered design ran. The provider quota stopped
it, and the operator chose not to resume (§1). n is 5–6 instances, one GPU, one run per arm.

## 0. Answer

**No. On these tasks, ResearchLoop does not outperform the roadmap references.** This holds by the pre-registered
rule and in every re-analysis.

- **Pre-registered result (§3).** Against the **autoresearch protocol**, the reference *outperforms* ResearchLoop.
  - Its anytime curve is better: AUC −14.0 [−19.2, −8.7] for ResearchLoop, Holm p = 0.006.
  - Final utility is not significantly different.
  - Against **Orca alone**, no difference is shown. ResearchLoop spent +21 GPU-s [+8, +35], which falls short of
    Holm (p = 0.064).
  - With the same agent, ResearchLoop needs 3–4× the total tokens (1.71 M vs 0.42–0.55 M per run), 6–11× the
    uncached tokens, and 5–8× the wall time (627 s vs 82–134 s).
- **What the score misses (§4).** On system-offload, ResearchLoop's reviewer rejected `pinned + prefetch`. The
  oracle rates that configuration the best one (+54%), and both references committed it.
  - The reviewer was right. The frozen rlbench-1 kernel has a cross-call race.
  - Run back-to-back, as the evaluator's own unchecked warm-up does, every prefetch configuration returns wrong
    outputs on at least one GPU.
  - The references' answer (pinned + prefetch + fp16) is wrong in 192/200 back-to-back calls on the RTX 3070 Ti
    and 199/200 on the A2000. The error is ~2× the output's magnitude.
  - The evaluator checks only the final synchronized output.
  - **Exploratory re-score.** With the configurations observed to corrupt outputs marked invalid, ResearchLoop is
    the only arm whose 6/6 final answers are correct (orca 4/5, autoresearch 5/6). Its AUC deficit vs autoresearch
    is no longer significant. No arm outperforms another under the §6 rule.
- **Bottom line.**
  - On small knob spaces with large effects, a strong agent plus a greedy keep-or-revert protocol reaches the same
    configurations as the whole system. It is faster and 3–4× cheaper.
  - The whole system's distinctive value showed up once: an independent review of the code caught a defect that
    the metric, both references and the Phase 7 oracle all missed. The pre-registered score counts that catch as a
    loss.

## 1. Pre-registration integrity and deviations

- **Freeze.** [prereg-hashes.txt](prereg-hashes.txt) was written at 2026-11-28T17:03:42Z, before any confirmatory
  run, after the pilot. It covers:
  - the pre-registration, the ADR, the driver, the measurement tool and the Orca adapter;
  - the memory DB and the hardware model;
  - every frozen rlbench-1 file.

  There was no authorization to commit. `sha256sum -c` passes after the study for all 40 frozen files, including
  `memory.db` and the hardware model.
- **Amendment before any run.** At 17:03:13Z the quota guard was lowered from 90% to 85% and the execution order
  was fixed (3070 Ti first), then the files were re-frozen. The pilots had shown the full design would not fit one
  5-hour Codex window.
- **Deviation: half the design ran.**
  - The guard stopped dispatching at 12:43 local, with the 5-hour window at 85% and the weekly at 82%.
  - final-3070ti ran 17 of 18 runs; `architecture-window × orca` was not started. final-a2000 ran 0 of 18.
  - Under the pre-registered rule (§9), the missing runs are *not run*. Comparisons use the instances both arms
    ran: n = 6 vs autoresearch, n = 5 vs orca.
  - The A2000 half could have run after the windows reset (§9 allows it, same frozen code). It would have taken
    the weekly Codex window from 82% to ~92%. **The operator decided to stop at this half** (2026-11-28), so the
    A2000 instances and `architecture-window × orca` are final as *not run*.
- **Added after the freeze** (separate files; the frozen driver is unchanged):
  - `scripts/phase8_verdict.py` computes H1–H8 and the §6 rule exactly as written;
  - `scripts/phase8_offload_race.py` and the `--exploratory-offload-race` re-score are **exploratory** (§4).
- **Development runs** (the pilot, §8 of the pre-registration) are excluded.

## 2. What ran

- **Agent.** Every arm used Orca 1.4.278 → Codex worker (codex-cli 0.172.0, gpt-6.2-sol, medium effort, ChatGPT
  Plus).
- **Tasks.** The six rlbench-1 real tasks, on the RTX 3070 Ti (`final-3070ti`), knob track, contract budgets
  (150–180 GPU-s, 4–5 candidates), with a 3600 s wall cap.
- **Engineering.** All 17 runs ended normally: every Orca worker reported `worker_done`, and every ResearchLoop
  agent task succeeded.
- **ResearchLoop layers.** Every layer was active in every run:
  - 18 evidence-routed reviews;
  - memory context shown to the coordinator at every iteration (21);
  - hypothesis-graph rows on every hypothesis;
  - hardware-model predictions on kernel-gemm.
- **Measurement cost.** No reference arm ever used the small fidelity. ResearchLoop's evidence policy did.

| reference (roadmap 08) | status here |
|---|---|
| Orca | **run** (arm `orca`) |
| autoresearch | **run** (arm `autoresearch`, program.md protocol) |
| pi-autoresearch | **decision rule run** (same arm: strict improvement over the best kept, checks block a keep); the pi agent itself not run |
| Outerloop | not run as a system; its trusted-kernel mechanisms are the shared runtime of every arm |
| ShinkaEvolve, AlphaEvolve, AIDE², Arbor, KernelAgent, AutoKernel, compute recovery | **not run** (API keys / closed / other artifacts). Not claimed beaten or matched |

## 3. Pre-registered results

| arm | runs | true utility | AUC | reached target | RMST (of budget) | GPU-s/run | wall s/run | tokens/run | measurements/run | false accepts/run |
|---|---|---|---|---|---|---|---|---|---|---|
| researchloop (whole system) | 6 | 78.77 | 64.69 | 0.83 | 0.30 | 48.3 | 627 | 1714 k | 22.8 | 0.00 |
| orca (Orca alone) | 5 | 79.29 | 66.77 | 1.00 | 0.16 | 25.8 | 82 | 417 k | 10.0 | 0.00 |
| autoresearch | 6 | 81.57 | 78.65 | 1.00 | 0.04 | 41.2 | 134 | 549 k | 15.8 | 0.33 |

Tokens include cached input. The uncached share differs by arm:

- researchloop: 13% (≈ 223 k per run);
- orca: 4.7% (≈ 20 k);
- autoresearch: 6.8% (≈ 37 k).

In uncached tokens, ResearchLoop costs 6–11× the references.

| comparison (researchloop − reference) | mean [95% CI] (n) | p | Holm p |
|---|---|---|---|
| utility − orca | −3.36 [−12.67, +5.96] (5) | 0.374 | 1.000 |
| AUC − orca | −4.32 [−13.93, +5.28] (5) | 0.279 | 1.000 |
| GPU-s − orca | +21.38 [+7.51, +35.25] (5) | 0.013 | 0.064 |
| utility − autoresearch | −2.80 [−9.99, +4.39] (6) | 0.363 | 1.000 |
| **AUC − autoresearch** | **−13.96 [−19.23, −8.69] (6)** | **0.001** | **0.006** |
| GPU-s − autoresearch | +7.06 [−58.13, +72.25] (6) | 0.792 | 1.000 |
| *secondary:* wall s − orca / − autoresearch | +530 [+449, +611] / +493 [+356, +630] | < 0.001 | – |
| *secondary:* tokens − orca / − autoresearch | +1.22 M [+0.97, +1.46] / +1.17 M [+0.90, +1.43] | < 0.001 | – |

| ID | prediction | value | predicted | result |
|---|---|---|---|---|
| H1 | utility within ±3 of both references | CIs [−12.7, +6.0] and [−10.0, +4.4] | pass | **fail** (too wide at n = 5–6, and the offload miss) |
| H2 | GPU-s: researchloop > both (Holm) | +21.4 (Holm p 0.064); +7.1 (p 0.79) | pass | **fail** |
| H3 | AUC: researchloop < autoresearch (Holm) | −14.0, Holm p 0.006 | uncertain | pass |
| H4 | false accepts: autoresearch ≥ researchloop | 2 vs 0 | uncertain | pass |
| H5 | every final answer meets the hard constraints | 6/6, 5/5, 6/6 (by the oracle) | pass | pass |
| H6 | tokens: researchloop > each reference | +1.2 M vs both | pass | pass |
| H7 | system-offload: every arm ends with pinned + prefetch | researchloop 0/1, orca 1/1, autoresearch 1/1 | uncertain | **fail** |
| H8 | headline: ResearchLoop outperforms both | orca: no difference shown; autoresearch outperforms ResearchLoop | fail | fail (as predicted) |

**Decision rule (§6):**
- vs `orca`: no difference shown.
- vs `autoresearch`: **autoresearch outperforms ResearchLoop**.
- Headline: **no**.

There were eight predictions. Three definite predictions held (H5, H6, H8) and two failed (H1, H2). Of the
uncertain ones, H3 and H4 passed and H7 failed.

**What drove the numbers:**

1. **Same destination, different route.**
   - Every arm ended at the oracle-best configuration on 5 of 6 instances. ResearchLoop missed the sixth, offload
     (§4).
   - ResearchLoop's coordinator changes one knob per iteration, as its prompt requires ("a change whose effect can
     be attributed to it"). Attention went SDPA fp32 → fp16; window went full → 1024 → 512; compression went fp16 →
     rank 1024.
   - The references commit their combined best guess first and then verify it. Their curves rise in the first
     measurement or two. That is the AUC gap.
2. **The whole-system loop is agent-bound.**
   - A ResearchLoop run averaged 13–16 Orca dispatches (hypothesize 33 s, implement 59 s, review 47 s, decide 25 s
     on average) for 553 s of agent time, against 54 s of benchmark processes.
   - The implement time includes Orca's ~20–25 s worktree discovery (ADR-0008 decision 6).
   - The reference arms are one worker session each.
3. **Reviews mostly duplicated the evaluator.**
   - 18 reviews: 13 approve, 5 reject.
   - Four of the rejects were configurations the evaluator also failed (bf16 error on GEMM and attention, rank 768
     error, window 256 error).
   - The fifth is §4.
4. **autoresearch's two false accepts** were noise-level TF32 keeps on top of fp16 (GEMM, attention): one
   single-shot measurement, kept on "strictly lower".
   - The final utility cost was nil, because TF32 does nothing once inputs are fp16.
   - On GEMM it also re-measured until it had spent the whole 150 GPU-s budget, following "never stop". That
     explains the wide GPU-s interval vs autoresearch.

## 4. system-offload: the reviewer found a real bug in the benchmark (exploratory)

**What happened.**
- In iteration 2, ResearchLoop measured `pinned + prefetch` (fp32 transfer) at +41.5% over the incumbent
  (CI +36.7 to +46.3).
- The small-fidelity screen had said +6.7%. That is the Phase 7 B2b trap, and it triggered a `conflict` review.
- The Codex reviewer read the frozen `kernel.py` and `bench/bench.py`, and rejected the candidate:
  - `forward()` creates fresh "buffer free" events on each call, so the next call's first two copies into the two
    shared device buffers do not wait for the previous call's reads;
  - the five back-to-back warm-up calls run exactly this path, and their outputs are never checked.
- The coordinator chose BRANCH, because the fix needs an edit to a protected file. The run ended at pinned + fp16
  without prefetch (37.4 vs the oracle's 54.2).

**The check** (`scripts/phase8_offload_race.py`, results in `results/race-*.json`). It ran the frozen kernel 200
times back-to-back without a host sync, then 200 times with a sync after each call, and compared every output with
the float64 reference (tolerance 5e-3).

| prefetch configuration | RTX 3070 Ti: wrong / 200 back-to-back | A2000: wrong / 200 back-to-back | synchronized (both) |
|---|---|---|---|
| pinned, fp32 transfer | 0 | 198 | 0 |
| pinned, fp16 transfer (**both references' answer**) | **192** | **199** | 0 |
| pageable, fp32 transfer | 199 | 199 | 0 |
| pageable, fp16 transfer | 1 | 199 | 0 |

Corrupted outputs have relative error 1.2–2.0, i.e. garbage. Whether the race shows depends on the ratio of copy
time to compute time per layer, so it varies with GPU and dtype. The race is in the kernel, not in the agents. The
evaluator's correctness check sees only the last output, measured after a synchronize, so every prefetch
configuration "passes".

**Consequences.**
- **Phase 7's oracle mislabels these configurations as valid,** on both GPUs. Phase 7 §5 reported "every arm misses
  the same interaction" on offload (12.4 points of regret). That regret was measured against a configuration that
  computes wrong results when used normally.
- **rlbench-1's system-offload needs a fix** (a new contract version; the frozen files are not edited). Either the
  evaluator checks every warm-up output, or the kernel orders each call's first copies after the previous call's
  last reads.
- **The exploratory re-score** ([results/tests-race-corrected.md](results/tests-race-corrected.md)) marks the
  configurations observed to corrupt on each device as invalid:
  - utility − orca +7.49 [−13.30, +28.28];
  - utility − autoresearch +6.24 [−9.81, +22.28];
  - AUC − autoresearch −5.73 [−22.04, +10.59] (no longer significant);
  - GPU-s unchanged;
  - correct final answers: researchloop 6/6, orca 4/5, autoresearch 5/6.

  The §6 verdict becomes "no difference shown" against both references, and the headline is still **no**.
- **This is one instance.** Phase 8 shows that ResearchLoop's review *can* catch what a metric misses, not how often
  it does. Its other reviews added nothing the evaluator did not already catch.

## 5. Robustness

- **Oracle re-test on the Phase 8 day** (session s3, 3 rounds, full fidelity, both GPUs).
  - The practical class (valid and ≥ 3%, or not) agreed with the Phase 7 s1 table for **every configuration on all
    12 instances**.
  - The largest utility shift was 1.81 points (offload, A2000), the same session-level size Phase 7 measured (B1b).
  - Re-scored with s3, the final utilities are 78.99 (researchloop), 79.48 (orca) and 81.72 (autoresearch). Nothing
    changes.
- **Context (no test).** On the same six final-3070ti instances, Phase 7's fixed mock proposer reached 80.1–80.2
  in every policy (4 proposal orders each), at 14.2 GPU-s (linear_v1) to 55.8 GPU-s (adaptive_v1) per run.
  - The generated context table in `results/summary.md` pools both GPUs.
  - On offload the mock reached the prefetch configuration in 2 of 4 orders, whenever `pinned` came first.
  - **Real agents did not raise the final utility on these tasks.** Phase 8 reached 78.8 (researchloop), 79.3
    (orca, n = 5, without the window task) and 81.6 (autoresearch). The differences are the offload instance only.
  - What the agents changed is cost and route: the whole-system arm (48 GPU-s) sits between Phase 7's linear and
    adaptive policies.

## 6. Scoreboard

By the pre-registered decision rule, **ResearchLoop does not outperform the roadmap references on rlbench-1**:
- autoresearch outperforms it on the anytime curve;
- against Orca alone there is no significant difference, at 4× the tokens and 7× the wall time.

The exploratory re-score removes autoresearch's advantage but gives ResearchLoop none. Reaching "outperforms"
would need, at minimum:
- tasks where evidence and review pay: many near-tied candidates, misleading low fidelity, hidden correctness
  hazards like §4;
- a coordinator allowed to combine knobs when attribution is not needed;
- the full n = 12, or more.

## 7. Engineering findings

- **Orca adapter bug, fixed.** Orca discovers external worktrees ~20–25 s late, which failed every ResearchLoop
  engineer task under Orca (ADR-0008 decision 6; [compatibility.md](../compatibility.md)).
- **Codex quota is the binding resource.** One ResearchLoop run costs ~5% of a ChatGPT Plus 5-hour window and ~0.6%
  of the weekly one; a reference run costs about a third of that. Orca reports no usage. Token totals come from the
  Codex session logs, matched by working directory.
- **The full suite** passes: 237 passed, 3 skipped, with one new adapter test. Phase 5, 6 and 7 frozen files still
  verify.

## 8. Limits

- **n and design.** n = 5–6 instances on one GPU, one run per arm. The planned n = 12 (both GPUs) did not run: the
  quota guard stopped the A2000 half, and the operator chose not to resume it. With one run per instance, agent
  run-to-run variance is not separated
  from instance effects. Equivalence (H1) is unprovable at this n.
- **Tasks.** Knob spaces are small (5–11 configurations) and effects large. This is the regime where greedy
  protocols do best (Phase 7's limit too). An open-code track was excluded on purpose (reward-hacking surface;
  ADR-0008 decision 3).
- **Agent.** One agent and model (Codex gpt-6.2-sol). The references were reproduced at protocol level: the
  autoresearch program and the pi-autoresearch decision rule, not the pi agent. Seven of the eleven 08 references
  were not run.
- **Scoring.** The pre-registered oracle labels the offload prefetch configurations valid, though they are not
  (§4). The primary scoring therefore rewards incorrect answers on one instance.
- **Not measured.** CPU time (missing in every ledger) and USD (subscription).

## 9. Rollback

- Delete `scripts/phase8_*.py`, `docs/phase8/` and `docs/ADR-0008-whole-system-benchmark.md`.
- Revert the `open_mailbox` retry in `src/researchloop/adapters/orca.py` (and its test) to restore the Phase 7
  runtime exactly. Keeping the retry is recommended: without it, the Orca engineer path fails.
