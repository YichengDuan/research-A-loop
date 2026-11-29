# Phase 5 simulation (seeds 10000:10500, 500 worlds)

| test | hypothesis | contrast | metric | subset | mean | 95% CI | pass |
|---|---|---|---|---|---|---|---|
| S1a | H5.1 | structured − bm25 | repeat_failures | all | +0.075 | [+0.046, +0.102] | FAIL |
| S1b | H5.1 | structured − full_history | repeat_failures | all | -0.175 | [-0.194, -0.157] | pass |
| S1c | H5.1 | structured − none | repeat_failures | all | -0.419 | [-0.450, -0.390] | pass |
| S1d | H5.1 | structured − bm25 | repeat_failures_family | all | +0.342 | [+0.287, +0.398] | FAIL |
| S2a | H5.2 | structured − no_verif_no_cx | misapply | new_arch | -1.039 | [-1.104, -0.980] | pass |
| S2b | H5.2 | structured − success_only | misapply | new_arch | -1.041 | [-1.095, -0.987] | pass |
| S2c | H5.2 | structured − full_history | misapply | new_arch | -0.801 | [-0.859, -0.742] | pass |
| S3 | H5.3 | structured_budget − long_context | gain | all | +0.076 | [+0.056, +0.098] | pass |
| V1 | value | structured − none | gain | all | +0.170 | [+0.154, +0.187] | pass |
| V2 | value | structured − bm25 | gain | all | +0.084 | [+0.073, +0.096] | pass |
| V3 | value | structured − full_history | gain | all | +0.012 | [+0.007, +0.017] | pass |
| V4 | value | structured − success_only | gain | all | +0.002 | [-0.001, +0.006] | FAIL |
| V5 | transfer | structured − none | gain | new_arch | +0.153 | [+0.132, +0.175] | pass |
| A1 | ablation | structured − no_conditions | gain | all | +0.010 | [+0.005, +0.015] | pass |
| A2 | ablation | structured − no_mechanism | gain | all | +0.003 | [+0.002, +0.004] | pass |
| A3 | ablation | structured − no_counterexamples | gain | all | +0.013 | [+0.006, +0.019] | pass |
| A4 | ablation | structured − no_verification | gain | all | -0.001 | [-0.002, -0.001] | FAIL |
| A5 | ablation | structured − no_uncertainty | gain | all | -0.001 | [-0.005, +0.002] | FAIL |

| policy | gain (log) | repeat failures (same sig+arch) | repeat failures (family) | misapply | probes | failures |
|---|---|---|---|---|---|---|
| none | 0.725 | 0.95 | 2.91 | 0.00 | 0.00 | 2.95 |
| full_history | 0.883 | 0.70 | 2.30 | 2.03 | 0.00 | 2.60 |
| bm25 | 0.810 | 0.45 | 1.46 | 0.61 | 0.00 | 1.61 |
| success_only | 0.892 | 0.59 | 1.98 | 2.29 | 0.00 | 2.27 |
| structured | 0.895 | 0.53 | 1.80 | 1.30 | 0.05 | 2.08 |
| no_conditions | 0.885 | 0.67 | 2.22 | 2.00 | 0.00 | 2.50 |
| no_mechanism | 0.892 | 0.57 | 1.94 | 1.34 | 0.05 | 2.24 |
| no_counterexamples | 0.882 | 0.48 | 1.59 | 2.19 | 0.00 | 1.88 |
| no_verification | 0.896 | 0.54 | 1.82 | 1.30 | 0.00 | 2.10 |
| no_uncertainty | 0.896 | 0.51 | 1.73 | 1.88 | 0.00 | 2.02 |
| no_verif_no_cx | 0.882 | 0.48 | 1.59 | 2.19 | 0.00 | 1.88 |
| structured_budget | 0.802 | 0.80 | 2.44 | 1.05 | 0.03 | 2.53 |
| long_context | 0.725 | 0.50 | 1.69 | 1.76 | 0.00 | 1.89 |
