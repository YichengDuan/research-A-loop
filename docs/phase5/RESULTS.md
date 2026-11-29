# Phase 5 results: research memory (M5.0–M5.2, M5.3 partial, M5.4 decision)

Pre-registered in [PREREGISTRATION.md](PREREGISTRATION.md) before any confirmatory seed, before the replay
was computed, and before any real probe. Design: [../ADR-0005-research-memory.md](../ADR-0005-research-memory.md).
Generated tables:
- [m50/summary.md](m50/summary.md) (data assessment)
- [sim/summary.md](sim/summary.md) (confirmatory simulation) and [sim-dev/summary.md](sim-dev/summary.md) (dev)
- [replay/summary.md](replay/summary.md) (real records)
- [probe/results.json](probe/results.json) with [probe/predictions.json](probe/predictions.json) (real GPUs)

```bash
uv run python scripts/phase5_assess.py --out docs/phase5/m50
uv run python scripts/phase5_study.py sim --seeds 10000:10500 --out docs/phase5/sim
uv run python scripts/phase5_study.py replay --out docs/phase5/replay
uv run python scripts/phase5_probe.py --work <dir> --out docs/phase5/probe
```

**Read §6 (limits) before quoting any number.** The simulation worlds are our own construction, and there was
no LLM-agent campaign with memory enabled.

## 0. Pre-registration integrity

The session had no authorization to commit, so the pre-registration is not a separate commit. Instead, the
SHA-256 of the pre-registration, the study scripts and every `memory/*.py` file was written to
[prereg-hashes.txt](prereg-hashes.txt) (with a UTC timestamp) right before the confirmatory runs. The
pre-registration file is unchanged since: hash `4f9da4b3…4e41`. No code changed between the hashes and the
runs.

## 1. M5.0 / M5.1: data, schema, extraction

**Data used:** 12 real agent runs, giving 49 decided iterations: 35 attention (Phase 2 held-out), 14 gemm
(Phases 3–4). Of these, 43 ran on the A2000 and 6 on the 3070 Ti. Also used: 35 controlled Phase 4
observations on both GPUs.

**Quality of the records:**
- **Good:** experiment ids 94%, device and driver/python 100%, CI 61% (the paired runs).
- **Gaps:**
  - **No torch version recorded anywhere.** Staleness can therefore only key on driver and python.
  - Only 20% of interventions are declared parameters; the rest are code changes, identified by the tagger.
  - Only 22% have a coordinator-supplied mechanism (Phase 4 runs only).
  - 8 of the 49 decisions involved a human.

**Can experiences be extracted?** Yes, at small scale:
- 19 distinct interventions; 7 repeated across runs.
- 4 of those 7 got the same verdict every time. The other 3 differ because the base (techniques already
  applied) differs, or because one run's implementation differed.
- Only tf32 and fp16 on gemm were measured on both GPUs.
- Conclusion: the base matters, so `base_techniques` is part of the scope.

**Schema and lifecycle (`em-5.0`):** implemented as designed in the ADR. 13 tests in `tests/test_memory.py`
cover:
- the provenance rules: LLM, id-less and observational evidence can never verify;
- contradictions kept as counterexamples, with conflict dimensions;
- idempotent ingest, retraction, purge;
- namespace grants;
- secret redaction and instruction flagging;
- the loop hook, on and off;
- probes through the runtime.

The full suite is 181 passed, 3 skipped (168 before Phase 5).

**Ingesting all real data** gives 31 experiences (memory DB rebuilt by `researchloop memory ingest`):
- **Contested, with the right conflict dimension:**
  - fp16_accum on attention: 1 supporting, 4 refuting.
  - Custom flash attention: dimensions `code_hash` and `base_techniques`.
  - The Phase 4 pinned-copy and fusion options: dimension `workload_signature`, i.e. they help only in
    their own bottleneck case.
- **Verified mechanisms:** 5 Phase 4 discrimination cases.

**Annotated set:** [labels.json](labels.json), 45 real hypotheses. It was annotated **by the coding agent,
not a human**, before the tagger existed. Tagger agreement is 32/45 exact and mean Jaccard 0.83. That is
**in-sample**: the rules were tuned on this set. The remaining errors are multi-part proposals (for example
"profile first, then fuse casts and change layout"). Human review of the labels is still open.

## 2. M5.3 confirmatory simulation (500 worlds, seeds 10000–10499)

| Test | Contrast | Mean | 95% CI | Predicted | Result |
|---|---|---|---|---|---|
| S1a H5.1 | repeat failures, structured − BM25 | +0.075 | [+0.046, +0.102] | fail | **fail** |
| S1b H5.1 | repeat failures, structured − full history | −0.175 | [−0.194, −0.157] | pass | pass |
| S1c H5.1 | repeat failures, structured − none | −0.419 | [−0.450, −0.390] | pass | pass |
| S1d H5.1 | family-level repeats, structured − BM25 | +0.342 | [+0.287, +0.398] | fail | **fail** |
| S2a H5.2 | misapplications (new arch), structured − no verification & no counterexamples | −1.039 | [−1.104, −0.980] | pass | pass |
| S2b H5.2 | misapplications (new arch), structured − success-only | −1.041 | [−1.095, −0.987] | pass | pass |
| S2c H5.2 | misapplications (new arch), structured − full history | −0.801 | [−0.859, −0.742] | pass | pass |
| S3 H5.3 | gain, 10 experiences − 20 raw records (equal tokens) | +0.076 | [+0.056, +0.098] | pass | pass |
| V1 | gain, structured − none | +0.170 | [+0.154, +0.187] | pass | pass |
| V2 | gain, structured − BM25 | +0.084 | [+0.073, +0.096] | pass | pass |
| V3 | gain, structured − full history | +0.012 | [+0.007, +0.017] | pass | pass |
| V4 | gain, structured − success-only | +0.002 | [−0.001, +0.006] | uncertain | **fail** |
| V5 | gain on new arch, structured − none | +0.153 | [+0.132, +0.175] | pass | pass |
| A1 | gain, − no conditions | +0.010 | [+0.005, +0.015] | pass | pass |
| A2 | gain, − no mechanism | +0.003 | [+0.002, +0.004] | uncertain | pass |
| A3 | gain, − no counterexamples | +0.013 | [+0.006, +0.019] | pass | pass |
| A4 | gain, − no verification | −0.001 | [−0.002, −0.001] | fail | **fail** |
| A5 | gain, − no uncertainty | −0.001 | [−0.005, +0.002] | uncertain | **fail** |

Every predicted pass passed and every predicted fail failed. Of the uncertain tests, A2 passed and V4 and A5
failed.

What this says, inside these worlds:
- **H5.1 is mixed.** The structured memory repeats fewer failures than full history (−25%) and no memory
  (−44%), but **more than BM25**. BM25 mixes all failures of a family regardless of scope, so it becomes
  conservative. That costs it gain: 0.810 vs 0.895 log-utility. The structured memory deliberately retries
  a technique that failed in another scope.
- **H5.2 holds, but through counterexamples, not verification.** Misapplications on unseen architectures
  fall from 2.2 to 1.3 per campaign. The no-counterexamples ablation alone accounts for it.
- **Probes ran 0.05 times per campaign.** With 5 measurements and a probe costing a quarter of one, the VOI
  rule almost never fires. The earlier band rule probed 5.8 times and lost gain (dev). The roadmap's
  verification program has **no demonstrated value** here (A4).
- **H5.3 holds.** At equal tokens, 10 scoped experiences beat the 20 most recent raw records by +0.076 gain.
  But a bounded context is clearly worse than querying the memory per candidate (0.802 vs 0.895).
- **Decision value over no memory:** +0.17 log-utility in total, and +0.15 on unseen hardware.

## 3. M5.3 real-data replay (42 targets, 27 covered)

| Test | Result | Predicted | Verdict |
|---|---|---|---|
| R1 Brier, structured − BM25 (top-1 on the target's own text) | +0.003 [−0.042, +0.049], n = 27 | uncertain | **fail** (no difference) |
| R2 Brier, structured − full history | +0.027 [−0.007, +0.066] | fail | **fail** (structured slightly worse) |
| R3 false-warning rate, structured − full history | 0.000 (both 0.143) | ≤ 0 | pass |
| R4 structured warns on refuted targets it covers | 5/6 = 0.83 | ≥ 0.5 | pass |
| R5 3070 Ti tf32/fp16 targets get P ≥ 0.5 | tf32 0.78 / 0.82, fp16 0.54 / 0.54 | pass | pass (fp16 barely) |

**Why R2 fails:** most real targets repeat the same workload on the same GPU, where scope weighting adds
nothing. Down-weighting evidence whose base or dtype differs pulls P toward 0.5. That hurts on targets where
the result did transfer: fp16 on the 3070 Ti gets 0.54 against 0.86 from full history.

**Where structured helped:** fp16 accumulation, refuted 5 times, was excluded by its `tolerance ≥ 1e-2`
precondition. That is correct for 5 of the 6 targets. The sixth, a chunked FP32-outer-accumulation variant,
was supported. **The precondition is too strict for it: a real false exclusion.**

## 4. Real GPU transfer probes (both GPUs, idle gate passed)

Predictions were written before the probes ([probe/predictions.json](probe/predictions.json)). Each probe was
3 paired, order-alternated replicates through the Phase 1 scheduler, 30 repeats each.

| Test | GPU | Structured P before | Probe effect (CI) | Verdict | P after | Pre-registered rule |
|---|---|---|---|---|---|---|
| P1a tf32, new shape 1024³ | A2000 | 0.83 | +47.2% [46.1, 48.2] | supported | 0.85 | pass |
| P1a | 3070 Ti | 0.83 | +29.2% [27.7, 30.8] | supported | 0.87 | pass |
| P1b fp16+tf32, 1024³ | A2000 | 0.67 | +43.3% [42.8, 43.7] | supported | 0.75 | pass |
| P1b | 3070 Ti | 0.67 | +34.1% [29.7, 38.5] | supported | 0.79 | pass |
| P2 bf16, tolerance 1e-2 | A2000 | 0.47 | +78.5% [78.4, 78.6] | supported | 0.64 | as predicted: memory would misapply, probe corrects |
| P2 | 3070 Ti | 0.48 | +78.4% [78.3, 78.5] | supported | 0.71 | same |

- **P1:** both experiences transferred to a new shape on both GPUs. The effect sizes differ by GPU and shape
  (+29% to +47% at 1024³ vs about +67% at 4096³), which is why the memory reports the scope rather than a
  number.
- **P2:** bf16 had been refuted once under the 2e-3 contract (accuracy). Under a looser contract it is the
  fastest option. Structured retrieval kept P just under 0.5: the evaluator-contract dimension lowered the
  refutation's weight, but not enough. Full history said 0.33. A probe flipped it.
- **But the memory did not recommend that probe itself.** An experience with only refutations has no gain
  estimate, so its VOI is 0. **This is a real gap**, listed in §6 and as a follow-up.

## 5. M5.4 decision

**No graph DB, no embeddings, no latent memory for now.**
- Structured SQLite plus BM25 already covers everything that was tested.
- The measured weaknesses are not representation problems: the over-strict precondition, no probe for
  refuted-only experiences, and down-weighting on same-scope repeats.
- Dense RAG remains the main untested baseline.

## 6. Limits and open items

- **Simulation:** our worlds; the structure the memory exploits is built in. BM25 in the simulation uses our
  tags inside its top-k.
- **Replay:** n = 27 covered targets, two workloads, two GPUs of the same architecture (sm_86). The
  cross-architecture claims rest on the simulation only.
- **Not run:**
  - dense-embedding RAG (needs a model download);
  - LLM-agent campaigns with memory enabled, and so the harness/model usability part of M5.3 (paid tokens);
    the hook is tested only with the mock harness;
  - automatic probes inside the loop.
- **Found and not fixed (follow-ups):**
  - a refuted-only experience never recommends a probe, even when the contract changed (P2);
  - `fp16_accum`'s `tolerance ≥ 1e-2` precondition excluded a variant that passed at 2e-3;
  - the torch version should be recorded in experiment environments.
- **Annotated set:** labelled by the coding agent, not a human; tagger agreement is in-sample.
