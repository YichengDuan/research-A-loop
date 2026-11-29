# Phase 3 round 2 (hwm-3.1): generated summary

train 136 records, test 160 (+2 failed/OOM), excluded for contention: train 0, test 0

## Tests

| Test | Result | Value |
|---|---|---|
| P1 W31 vs W30 (APE diff CI < 0) | PASS | -2.7 pts [-3.9, -1.6] |
| P2 W31 vs S31 (CI upper < +0.5) | FAIL | -0.0 pts [-0.7, +0.7] |
| P3 W31 vs S30 (CI < 0) | PASS | -4.0 pts [-5.7, -2.5] |
| P4 hetero: vs DAG and vs roofline (CI < 0) | FAIL | DAG -0.2 pts [-1.1, +0.6]; roofline -6.1 pts [-9.1, -3.3] |
| P5 host issue MAPE <= 15% and better than 3.0 | FAIL | 3.1 15.5% vs 3.0 35.8% (n=136), -20.3 pts [-22.9, -17.9] |
| P6 coverage (not OOD) in [0.80, 0.97] | PASS | 93.2% (n=148) |
| P7a designed extrapolation flagged | PASS | 12/12; flagged total 12 (0 not designed) |
| P7b coverage of flagged >= 0.70 | PASS | 100.0% (n=12) |
| P8 pageable: cold curve vs warm (CI < 0) | PASS | -13.2 pts [-19.7, -7.3]; MAPE 5.4% vs 18.6% (n=8) |
| P9 decisions | PASS | wasted 43 vs 141, FRR 0.8%, false rejections 1 vs low screen 24 |
| P10 VRAM | PASS | OOM 2/2, false alarms 0, median rel err 0.1% |
| P11 real-loop replay | PASS | inside 3/3; fp16 full +34.7% vs L2 +4.0% |

## Latency (MAPE / MdAPE / hetero MAPE)

| Predictor | MAPE | MdAPE | hetero |
|---|---|---|---|
| W31 | 7.1% | 5.0% | 5.0% |
| S31 | 7.1% | 4.2% | 5.0% |
| W30 | 9.8% | 5.5% | 6.0% |
| S30 | 11.2% | 6.3% | 8.0% |
| F30 | 9.9% | 6.1% | 7.1% |
| sum | 12.2% | 7.7% | 11.6% |
| dag | 18.4% | 8.0% | 5.2% |
| roofline | 33.0% | 22.3% | 11.1% |

## By family (MAPE)

| Family | W31 | S31 | W30 | S30 | roofline |
|---|---|---|---|---|---|
| dual_gpu_mlp | 1.5% | 1.7% | 2.7% | 1.7% | 12.1% |
| elementwise | 10.4% | 3.6% | 21.5% | 4.8% | 74.6% |
| gemm | 8.2% | 8.5% | 8.3% | 9.6% | 24.3% |
| linear_cast | 4.6% | 4.3% | 4.5% | 7.5% | 29.1% |
| mlp | 8.0% | 11.2% | 8.7% | 14.1% | 37.6% |
| offload_mlp:prefetch:pageable | 6.4% | 7.2% | 10.3% | 18.7% | 4.9% |
| offload_mlp:prefetch:pinned | 12.9% | 12.5% | 7.1% | 12.5% | 11.8% |
| offload_mlp:resident:pinned | 7.5% | 6.7% | 8.4% | 6.8% | 14.3% |
| offload_mlp:serial:pageable | 3.2% | 3.6% | 11.2% | 19.2% | 9.1% |
| offload_mlp:serial:pinned | 9.1% | 8.3% | 6.4% | 8.3% | 11.2% |
| transformer_block:math | 8.1% | 9.7% | 15.4% | 22.6% | 45.9% |
| transformer_block:sdpa | 5.4% | 6.8% | 11.9% | 21.1% | 46.0% |

## Ablations of W31

| Variant | MAPE | hetero | coverage | OOD flagged |
|---|---|---|---|---|
| no_host_model | 9.7% | 5.5% | 84.5% | 12 |
| no_cold_pageable | 7.3% | 5.6% | 91.2% | 12 |
| no_residual | 7.1% | 5.0% | 95.3% | 12 |
| no_extrapolation_ood | 7.1% | 5.0% | 92.4% | 2 |
| no_overlap | 8.1% | 9.2% | 92.6% | 12 |
| no_launch | 21.4% | 13.4% | 95.3% | 12 |
| no_topology | 11.7% | 23.4% | 93.2% | 12 |

## Residual coefficients

- W31: bias +0.016, log10_T +0.006, share_issue +0.105, share_xfer -0.033, share_mem +0.037, log10_kernels +0.012, multi_device -0.034, fp32_compute -0.011; LOO coverage 91.2%, inflation 1.00, noise sd 0.110
- W30: bias -0.019, log10_T -0.013, share_issue +0.298, share_xfer +0.121, share_mem -0.021, log10_kernels +0.014, multi_device -0.108, fp32_compute -0.012; LOO coverage 89.7%, inflation 1.01, noise sd 0.129

## Real-loop replay (A2000, linear_cast 4096^3)

| Candidate | predicted full (90%) | measured | predicted L2 |
|---|---|---|---|
| tf32 | +66.2% [+56.2, +73.8] | +66.26% | +54.5% |
| fp16 | +34.7% [+15.9, +49.4] | +35.30% | +4.0% |
| bf16 | -0.4% [-28.7, +21.7] | -0.44% | -0.8% |

## Drift (round-2 dev / round-1 dev, same workload and GPU)

- A2000+3070Ti: median 1.002 (p10 1.001, p90 1.007, n=4)
- 3070Ti+A2000: median 1.003 (p10 0.999, p90 1.005, n=4)
- A2000: median 1.004 (p10 0.998, p90 1.052, n=64)
- 3070Ti: median 1.014 (p10 0.990, p90 1.085, n=64)
