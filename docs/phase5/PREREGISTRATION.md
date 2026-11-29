# Phase 5 pre-registration: research memory (M5.0–M5.3)

Written 2026-11-27, **before** any confirmatory simulation seed (10000–10499), before the real-data replay
was computed, and before any real GPU transfer probe was run. Roadmap:
[../roadmap/05_phase5_research_memory.md](../roadmap/05_phase5_research_memory.md). Design:
[../ADR-0005-research-memory.md](../ADR-0005-research-memory.md) (written with the results).

Not committed separately: this session had no authorization to commit. Its SHA-256 at the time the
confirmatory runs started is recorded in RESULTS.md §0, so later edits are detectable.

## 1. What was used for development

- **Real data, M5.0/M5.1.** All 12 real agent runs in `~/.local/state/researchloop/*/state.db` (49 decided
  iterations) and the Phase 4 real checks (`docs/phase4/real/results.json`, 35 controlled observations) were
  inspected while building the extractor ([m50/summary.md](m50/summary.md)). The technique tagger was tuned
  against the annotated set [labels.json](labels.json) (annotated by the coding agent *before* the tagger
  was written). Tagger agreement is therefore **in-sample**: 32/45 exact, mean Jaccard 0.83.
- **Real data, replay.** The verdicts of individual iterations were seen while building the extractor (e.g.
  that fp16 accumulation was rejected repeatedly in the attention runs). The replay metrics below were
  **not** computed before this file was written.
- **Simulation seeds 0–199 (dev).** Changes made while looking at them:
  1. "repeat failure" was first counted against any earlier failure of the technique in the same workload
     family. That definition penalizes scope-awareness by design (the memory deliberately retries a technique
     that failed elsewhere). It was narrowed to *same workload signature and architecture* (primary). The
     family-level count is kept as secondary test S1d.
  2. Bounded contexts used to show the top-k by score, which hides every warning. `select_for_context` now
     reserves half the slots for the strongest predicted failures (also used by the loop hook).
  3. Probes were recommended inside a probability band. That cost 1.45 of the 5 measurements per campaign
     and lost gain. A myopic value-of-information rule was added (probe only if VOI > 0.25 × 10 pct).
  4. Simulated observations got a parameter delta (so a probe exists), and half of the test tasks know
     their regime (as with a Phase 3 prior).

  Dev results: [sim-dev/summary.md](sim-dev/summary.md).

## 2. Confirmatory simulation

Seeds **10000–10499** (500 worlds × 6 test campaigns: 3 on old architectures, 3 on unseen ones). Evaluated
by `scripts/phase5_study.py sim --seeds 10000:10500 --out docs/phase5/sim`. All differences are paired over
worlds; 95% percentile bootstrap CIs (4000 resamples, seed 7). Rules: `lt0` passes if the CI upper bound is
below 0, `gt0` if the CI lower bound is above 0.

| Test | Hypothesis | Contrast (metric, subset) | Rule | Predicted (dev mean) |
|---|---|---|---|---|
| S1a | H5.1 | structured − BM25 (repeat failures, same sig+arch) | lt0 | **fail** (+0.096) |
| S1b | H5.1 | structured − full history (repeat failures) | lt0 | pass (−0.164) |
| S1c | H5.1 | structured − no memory (repeat failures) | lt0 | pass (−0.400) |
| S1d | H5.1 | structured − BM25 (repeat failures, family level) | lt0 | **fail** (+0.395) |
| S2a | H5.2 | structured − no verification & no counterexamples (misapplications, new arch) | lt0 | pass (−1.02) |
| S2b | H5.2 | structured − success-only (misapplications, new arch) | lt0 | pass (−0.99) |
| S2c | H5.2 | structured − full history (misapplications, new arch) | lt0 | pass (−0.76) |
| S3 | H5.3 | structured at 10 items − raw long context of 20 records, equal tokens (gain) | gt0 | pass (+0.081) |
| V1–V4 | value | structured − none / BM25 / full history / success-only (gain) | gt0 | pass, pass, pass, uncertain (+0.006) |
| V5 | transfer | structured − none (gain, new arch) | gt0 | pass |
| A1–A3 | ablation | structured − no conditions / no mechanism / no counterexamples (gain) | gt0 | pass, uncertain (+0.002), pass |
| A4 | ablation | structured − no verification (gain) | gt0 | **fail** (−0.001: probes are rarely worth their cost here) |
| A5 | ablation | structured − no uncertainty (gain) | gt0 | uncertain (+0.002) |

Expected reading: the structured memory finds more gain than every baseline and misapplies far less on
unseen hardware. **The H5.2 effect comes from the counterexamples, not the probes**: no_counterexamples
alone matches no_verif_no_cx on dev. BM25 is more conservative: it retries less, finds less, and has fewer
repeat failures. H5.1 as worded ("fewer repeated failures than text retrieval") is therefore predicted to
**fail** against BM25, while holding against full history and no memory.

## 3. Real-data replay (M5.3, real records only)

`scripts/phase5_study.py replay --out docs/phase5/replay`. Targets: the decisive (supported/refuted),
tagged iterations of the real agent runs, in time order. Memory for a target = observations measured
strictly earlier, in other runs (plus the Phase 4 controlled checks, timed by their results' commit).
Small n, so the rules are descriptive. Prediction for each is *uncertain* unless noted.

| Test | Rule |
|---|---|
| R1 | Brier(structured) − Brier(BM25 top-1 on the target's own text), paired on common targets: CI < 0 |
| R2 | Brier(structured) − Brier(full history): CI < 0 (predicted: fail. Most real targets repeat the same workload on the same GPU, where scope weighting changes little) |
| R3 | false-warning rate (supported target predicted < 0.5), structured − full history: mean ≤ 0 |
| R4 | structured warns (P < 0.5) on ≥ 50% of refuted targets it covers |
| R5 | every supported tf32/fp16 target on the RTX 3070 Ti gets structured P ≥ 0.5 (cross-device transfer from the A2000) — predicted pass |

## 4. Real GPU transfer probes (M5.2/M5.3, this workstation)

`scripts/phase5_probe.py`. Memory = all real observations. Each target is a copy of `examples/torch-gpu`
with its own state dir. Retrieval predictions are written to `docs/phase5/probe/predictions.json`
**before** the probes run. Every measurement goes through the Phase 1 scheduler. Probes use the declared
`ProbeSpec` of the experience, 3 paired order-alternated replicates. A GPU is used only if it is idle at the
start (otherwise that is recorded and the GPU skipped).

| Test | Target | Experience | Rule / prediction |
|---|---|---|---|
| P1a | m=n=k=1024, tolerance 2e-3 (new shape) | tf32 | structured P ≥ 0.5 and probe supported → transfer correct. Predicted pass |
| P1b | same | fp16+tf32 | same. Predicted pass |
| P2 | m=n=k=4096, tolerance relaxed to 1e-2 (new contract) | bf16 (refuted once at 2e-3) | memory predicts P < 0.5. Probe predicted **supported**: the refutation should not carry over to a looser contract, so the memory would misapply without the probe. Ground truth = probe |

## 5. Known limits (stated in advance)

- The simulation is built by us around the structure the memory exploits: scope-dependent effects,
  preconditions, redundancy, per-architecture factors. Wins there show the implementation uses that
  structure, not that real research has it.
- The BM25 baseline in the simulation looks candidates up by our technique tags inside its top-k; in the
  replay it is pure text (top-1 on the target's own wording). Dense-embedding RAG is **not run** (no local
  embedding model was set up; adding one would need a model download, which requires the user's permission).
- No LLM-agent campaign with memory enabled is run (that costs tokens on paid harnesses and needs the user's
  go-ahead). So "same model / different harness" and "different model" usability (M5.3) is not measured.
  It is only argued: the context is plain JSON, identical for every harness (tested with the mock harness).
- No latent / KV memory (M5.4 decides whether to study it).
