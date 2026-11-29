# Phase 5 simulation (seeds 0:200, 200 worlds)

| test | hypothesis | contrast | metric | subset | mean | 95% CI | pass |
|---|---|---|---|---|---|---|---|
| S1a | H5.1 | structured − bm25 | repeat_failures | all | +0.096 | [+0.048, +0.143] | FAIL |
| S1b | H5.1 | structured − full_history | repeat_failures | all | -0.164 | [-0.195, -0.136] | pass |
| S1c | H5.1 | structured − none | repeat_failures | all | -0.400 | [-0.445, -0.357] | pass |
| S1d | H5.1 | structured − bm25 | repeat_failures_family | all | +0.395 | [+0.312, +0.479] | FAIL |
| S2a | H5.2 | structured − no_verif_no_cx | misapply | new_arch | -1.018 | [-1.110, -0.927] | pass |
| S2b | H5.2 | structured − success_only | misapply | new_arch | -0.993 | [-1.075, -0.910] | pass |
| S2c | H5.2 | structured − full_history | misapply | new_arch | -0.757 | [-0.842, -0.668] | pass |
| S3 | H5.3 | structured_budget − long_context | gain | all | +0.081 | [+0.054, +0.109] | pass |
| V1 | value | structured − none | gain | all | +0.165 | [+0.142, +0.189] | pass |
| V2 | value | structured − bm25 | gain | all | +0.084 | [+0.069, +0.101] | pass |
| V3 | value | structured − full_history | gain | all | +0.012 | [+0.008, +0.016] | pass |
| V4 | value | structured − success_only | gain | all | +0.006 | [+0.000, +0.013] | pass |
| V5 | transfer | structured − none | gain | new_arch | +0.160 | [+0.129, +0.195] | pass |
| A1 | ablation | structured − no_conditions | gain | all | +0.009 | [+0.006, +0.013] | pass |
| A2 | ablation | structured − no_mechanism | gain | all | +0.002 | [+0.001, +0.004] | pass |
| A3 | ablation | structured − no_counterexamples | gain | all | +0.015 | [+0.009, +0.022] | pass |
| A4 | ablation | structured − no_verification | gain | all | -0.001 | [-0.001, -0.000] | FAIL |
| A5 | ablation | structured − no_uncertainty | gain | all | +0.002 | [-0.000, +0.005] | FAIL |

| policy | gain (log) | repeat failures (same sig+arch) | repeat failures (family) | misapply | probes | failures |
|---|---|---|---|---|---|---|
| none | 0.732 | 0.93 | 2.88 | 0.00 | 0.00 | 2.94 |
| full_history | 0.885 | 0.69 | 2.35 | 2.09 | 0.00 | 2.66 |
| bm25 | 0.813 | 0.43 | 1.45 | 0.59 | 0.00 | 1.62 |
| success_only | 0.891 | 0.59 | 2.02 | 2.35 | 0.00 | 2.33 |
| structured | 0.897 | 0.53 | 1.85 | 1.35 | 0.07 | 2.15 |
| no_conditions | 0.888 | 0.66 | 2.26 | 2.08 | 0.00 | 2.56 |
| no_mechanism | 0.895 | 0.56 | 1.98 | 1.40 | 0.08 | 2.30 |
| no_counterexamples | 0.882 | 0.48 | 1.65 | 2.26 | 0.00 | 1.95 |
| no_verification | 0.898 | 0.55 | 1.89 | 1.36 | 0.00 | 2.19 |
| no_uncertainty | 0.895 | 0.51 | 1.76 | 1.98 | 0.00 | 2.08 |
| no_verif_no_cx | 0.882 | 0.48 | 1.65 | 2.26 | 0.00 | 1.95 |
| structured_budget | 0.822 | 0.79 | 2.48 | 1.10 | 0.04 | 2.59 |
| long_context | 0.741 | 0.53 | 1.78 | 1.78 | 0.00 | 2.00 |
