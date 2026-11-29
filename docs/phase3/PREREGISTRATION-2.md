# Phase 3 pre-registration, round 2: structural host model (hwm-3.1)

Registered 2026-11-27, **before any round-2 test data (`test2`) was collected**. Round 1 is
[PREREGISTRATION.md](PREREGISTRATION.md) / [RESULTS.md](RESULTS.md). The commit that adds this file
freezes `src/researchloop/hwmodel/`, `scripts/phase3_eval_r2.py`, `scripts/phase3_eval.py`,
`docs/phase3/data/r2/{profiles,dev}` and `docs/phase3/workloads/test2-*.json`. Between that commit and the
round-2 results, they may change only to fix a crash, and any such fix is disclosed.

## 1. Why a round 2

Round 1 found two defects after the fact (RESULTS §2, §10):

1. **Unmodelled host work.** The residual's largest coefficient (host-issue share, +0.20) learned that
   host-bound dev workloads (small blocks, MLPs, `linear_cast`) run slower than scheduled, and applied
   that to host-bound elementwise chains, which the schedule already predicted within ~1%. Measured
   on 2026-11-27, the cause is host time the 3.0 model did not charge: non-kernel Python ops
   (view/permute/select/transpose, 1–3 µs each in isolation) and launch costs that are about 1.5×
   higher in a mixed op sequence than in the 3.0 tight loop on 8×8 tensors.
2. **Warm pageable curve.** The 3.0 pageable H2D curve repeated one CPU-cache-resident buffer. A
   workload streaming distinct weights is about 25% slower per copy; this explains the +14% error on
   the pageable offload families, part of the T1d failure.

The fix is structural, not a retuned residual. Probe 3.1 measures both mechanisms
([MEASUREMENT_PROTOCOL.md](MEASUREMENT_PROTOCOL.md), amendment 1), and the graph builders emit every
non-kernel host op of the workload code. A node's host cost is its isolated cost plus κ·ln D, where D
is the number of distinct host classes in the graph; a sequence also pays a fixed `entry` cost. This
form captures that per-op host cost grows with how varied the op sequence is. κ and `entry` are fitted
on the probe's random sequences only, never on workloads. The residual keeps its round-1 features and
priors unchanged.
A third, smaller change addresses the unverified OOD detector: a prediction is also out of
distribution when a node's work exceeds its measured curve's largest point by more than 4×.

## 2. What was done before registering (disclosed)

- Exploration on 2026-11-27 (scratch, not data): host time of dev workloads, isolated host costs, and
  pageable copies with one buffer or rotating buffers on the 3070 Ti, while another session's
  jobs loaded the CPU and the A2000. These runs motivated the design and are not used anywhere.
- `docs/phase3/data/r2/profiles`: round-1 device profiles merged with the probe-3.1 host suite, run once per
  GPU through the scheduler behind the idle gate.
- `docs/phase3/data/r2/dev`: the round-1 dev grid re-collected once with host issue timing (training
  data for every round-2 model, and the host model's development check).
- **Model form chosen on dev (disclosed).** The first 3.1 form charged each class a free per-class cost
  from an additive regression on the random sequences. On r2 dev host times it over-predicted:
  MAPE 26.6% (A2000) and 13.6% (3070 Ti), worst for runs of one or two classes (single GEMMs,
  elementwise chains). Four forms were compared on r2 dev host times:
  - additive;
  - isolated + κ·L·(D−1);
  - isolated + κ·L·ln D;
  - isolated·(1 + κ·ln D).

  The ln-D form was best (13.6% / 8.6%, bias within ±1%) and was adopted. Its two parameters
  (κ, entry) are still fitted on the probe sequences only. Nothing else was tuned on dev numbers:
  the host classes, the builder mapping, the 4× threshold and the residual are as designed.
- The real-loop replay (P11) was computed during the dev check, because it needs only the dev-trained
  model and round-1 measurements. It is therefore **known before registration** and is not
  confirmatory. It is reported, with that label.
- The test2 grid (`scripts/phase3_workloads.py`, `test2()`) was written before any r2 data existed.
  No shape appears in dev or round-1 test.

## 3. Data plan

- **Test grid** `docs/phase3/workloads/test2-*.json`: 73 single-GPU workloads × 2 GPUs, 8 dual-GPU
  workloads × 2 device orders. It is weighted toward round 1's failures: host-bound small blocks and
  3-layer MLPs, and offload in all five modes (pinned/pageable, serial/prefetch, resident). Designed
  extrapolation items (work > 4× the largest measured curve point): GEMM 8192³ (4 dtypes), a
  3·2²⁸-element fp16 chain, explicit attention at S = 4096 with B = 3 (fp16). One designed OOM: explicit
  attention, S = 4096, B = 6, fp32.
- **Collection:** `scripts/phase3_collect_r2.sh test2` through the scheduler, behind the idle gate, with
  host issue timing. Each file is collected once. A file may be repeated **once**, disclosed, if its
  collection crashes or more than 20% of its records are excluded for contention.
- **Exclusion:** sentinel GEMM > 1.25× the sentinel at the round-2 host calibration of that GPU.
  Failed and OOM records are excluded from latency and used for OOM detection.
- **Training set for every round-2 model:** `docs/phase3/data/r2/dev` only.

## 4. Predictors

| Name | Profiles | Host model | Residual trained on |
|---|---|---|---|
| **W31** (round-2 world model) | r2 (3.0 curves + host suite + cold pageable) | 3.1 | r2 dev |
| S31 | r2 | 3.1 | none (schedule only) |
| W30 | round 1 | 3.0 | r2 dev (same data as W31) |
| S30 | round 1 | 3.0 | none |
| F30 | round 1 | 3.0 | round-1 dev (the frozen round-1 model; reference only) |
| sum / DAG | r2 inputs, as in round 1 | | |
| static roofline | measured peaks, no host cost | | |

## 5. Tests (APE = |pred/measured − 1|; paired bootstrap, 2000 resamples, seed 0; test2 only)

| Test | Rule | Prediction |
|---|---|---|
| **P1** fix works | mean APE(W31) − APE(W30): whole 95% CI < 0 | pass |
| **P2** residual no longer hurts | APE(W31) − APE(S31): CI upper bound < +0.5 pts (round 1: +1.9 [+0.9, +3.1]) | uncertain (in-sample −0.3 [−1.0, +0.3]; the residual still mildly hurts dev elementwise chains) |
| **P3** round-1 "next hypothesis" | APE(W31) − APE(S30): whole CI < 0 | pass |
| **P4** T1d again | offload + dual subset: W31 vs DAG **and** vs static roofline, whole CI < 0 | pass vs roofline, uncertain vs DAG |
| **P5** host model, directly | single-GPU items without blocking copies: MAPE(predicted host issue time) ≤ 15% **and** APE diff vs the 3.0 host model CI < 0 | pass |
| **P6** calibration | W31 90% interval coverage on items not flagged OOD ∈ [0.80, 0.97] | pass |
| **P7a** OOD flag | every measured designed-extrapolation item is flagged | pass (by construction, if they do not OOM) |
| **P7b** OOD intervals | coverage of all flagged items ≥ 0.70, if ≥ 5 are flagged; otherwise "not testable" | uncertain |
| **P8** pageable mechanism | pageable offload items (serial + prefetch): APE(S31) − APE(S31 with the warm 3.0 curve): CI < 0 | uncertain (8 items; pageable copy speed varied ±15% between runs on 2026-11-27) |
| **P9** decisions | replay as round-1 H3.2, W31: wasted full measurements ≤ 0.7 × measure_all; false-rejection rate ≤ 10%; fewer false rejections than the low-fidelity screen | pass |
| **P10** VRAM | every OOM predicted; ≤ 2 false alarms; median relative peak error (> 50 MiB) ≤ 10% | pass |
| **P11** real loop, replayed | W31 on the M3.5 torch-gpu candidates (A2000, measured in round 1): ≥ 2 of 3 measured effects inside the 90% interval; fp16 > +20% at 4096³ and < +10% at 1024³ | known: pass (3/3; fp16 +34.7% full, +4.0% at 1024³) |

Reported, not tested: per-family MAPE; ablations of W31 (no host model, no cold curve, no residual,
no extrapolation flag, no overlap, no launch, no topology); residual coefficients; drift of r2 dev
against round-1 dev; F30 for reference.

## 6. Development numbers seen before registering (r2 dev, in-sample)

From `scripts/phase3_eval_r2.py --dev-only` (dev evaluated in-sample; residuals fitted on the same data):

| | W31 | S31 | W30 | S30 | sum | DAG | roofline |
|---|---|---|---|---|---|---|---|
| MAPE | 7.3% | 7.6% | 8.6% | 11.1% | 11.7% | 19.6% | 36.8% |
| hetero MAPE | 7.1% | 8.5% | 6.5% | 9.1% | 9.2% | 9.3% | 17.8% |

- Host issue time (124 items without blocking copies): 3.1 model 11.1% MAPE, 3.0 model 30.9%.
- Residual host-issue coefficient: 3.0 +0.298 → 3.1 +0.105. LOO coverage 91.2%.
- Drift of r2 dev against round-1 dev, same workloads: median ratio 1.004 (A2000), 1.014 (3070 Ti).
- Pageable serial offload (4 dev items): 15.7% MAPE with the cold curve, 17.8% with the warm one.

## 7. Decision rule

Each test is PASS / FAIL against its rule, with the prediction next to it. No rule is redefined
after seeing test2. Negative results are reported with the same prominence as positive ones. The
round-1 results stand as they were. Round 2 adds to them and replaces nothing.
