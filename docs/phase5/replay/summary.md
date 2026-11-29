# Phase 5 real-data replay (42 targets)

| method | coverage | Brier | false-warning rate | warned-repeat rate | supported / refuted |
|---|---|---|---|---|---|
| structured | 27 | 0.160 | 0.143 | 0.833 | 21 / 6 |
| bm25 | 39 | 0.165 | 0.167 | 0.556 | 30 / 9 |
| full_history | 27 | 0.134 | 0.143 | 0.667 | 21 / 6 |
| success_only | 27 | 0.147 | 0.048 | 0.667 | 21 / 6 |
| no_conditions | 27 | 0.134 | 0.143 | 0.667 | 21 / 6 |
| no_mechanism | 27 | 0.160 | 0.143 | 0.833 | 21 / 6 |
| no_counterexamples | 27 | 0.161 | 0.143 | 0.667 | 21 / 6 |
| no_verification | 27 | 0.160 | 0.143 | 0.833 | 21 / 6 |
| no_uncertainty | 27 | 0.163 | 0.143 | 0.833 | 21 / 6 |

| test | n | mean | 95% CI |
|---|---|---|---|
| R1_brier_structured_minus_bm25 | 27 | 0.003 | [-0.042, 0.049] |
| R2_brier_structured_minus_full_history | 27 | 0.027 | [-0.007, 0.066] |
| R3_false_warning_structured_minus_full_history | 27 | 0.000 | [0.000, 0.000] |

R4 warned-repeat rate (structured): 0.833
R5 cross-device (3070 Ti, supported tf32/fp16 targets): [{"techniques": ["tf32"], "p": 0.7794928335170893}, {"techniques": ["fp16"], "p": 0.5431703974417542}, {"techniques": ["tf32"], "p": 0.8160073597056118}, {"techniques": ["fp16"], "p": 0.5431703974417542}]
