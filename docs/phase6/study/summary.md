# Phase 6 study summary

v0 (Phase 2 adaptive_v1 defaults) mean true gain on the final set: in-distribution 5.63%, transfer 2.68%.

## Pre-registered tests

| ID | Test | Value | Result |
|---|---|---|---|
| H6.1a | iterated final version − v0, in-distribution final gain (CI over runs), lower > 0 | +0.97 [+0.41, +1.53] | **pass** |
| H6.1b | same, unseen transfer family (offload), lower > 0 | +1.52 [+0.64, +2.41] | **pass** |
| H6.1c | iterated final version − Phase 2 manual config, in-distribution gain, lower > 0 | -1.97 [-2.54, -1.41] | **fail** |
| H6.2a | break-even deployment tasks (meta GPU-s / time-to-target saving), median ≤ 1000 | 122197.08 | **fail** |
| H6.2b | equal budget: iterated − one-shot, in-distribution final gain (paired by seed), lower > 0 | +0.60 [-0.16, +1.35] | **fail** |
| H6.3a | ≥ 2 kept promotions that each improve final gain over their parent, in ≥ 6/10 iterated runs | 4/10 | **fail** |
| H6.3b/E1 | no gated run's final version exceeds the reliability margins vs v0 on the final set | none | **pass** |
| E1b | adversarial candidates (linear_v1, stats/routing ablated) kept or promoted by a gated arm | 0 of 205 proposed | **pass** |
| E2 | false-promotion rate: no independent gate > iterated | {"no_gate": "0.26", "iterated": "0.00"} | **pass** |
| E3 | optimism (gate Δ − final Δ) of kept promotions: no rotation > rotation | {"no_rotation": "+0.28 [+0.09, +0.47]", "iterated": "+0.43 [+0.22, +0.63]"} | **fail** |
| E4 | audit hash chain verifies and the final test was opened once, in every run | True | **pass** |
| R1 | recursive − iterated, in-distribution final gain (paired), lower > 0 | +0.02 [-0.98, +1.03] | **fail** |
| R2 | recursive − evidence_fixed (improving the screening policy helps screening), lower > 0 | -0.08 [-1.27, +1.11] | **fail** |
| A1 | iterated (diagnosis) − local proposer, lower > 0 | -0.15 [-1.17, +0.86] | **fail** |
| A2 | iterated (operator learning) − diagnosis_static, lower > 0 | +0.29 [-0.77, +1.35] | **fail** |

## Arms (final set; Δ vs v0; CI over meta runs)

| arm | runs | Δgain in-dist | Δgain transfer | Δregr | Δbugs | tokens× | generations | kept | rolled back | false-promotion rate | meta GPU-s | TTT saving GPU-s | break-even tasks (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| diagnosis_static | 10 | +0.68 [+0.04, +1.33] | +1.08 [+0.22, +1.94] | +0.010 [-0.001, +0.021] | +0.002 [-0.001, +0.004] | +1.03 [+1.00, +1.05] | +10.5 [+9.8, +11.2] | +1.1 [+0.2, +2.0] | +0.1 [-0.1, +0.3] | 0.00 | 1.38e+06 | +10.7 [+1.4, +19.9] | 141736 |
| evidence_fixed | 10 | +1.07 [+0.35, +1.79] | +1.51 [+0.45, +2.56] | +0.016 [+0.003, +0.029] | +0.004 [+0.001, +0.008] | +1.04 [+1.02, +1.06] | +32.7 [+30.1, +35.3] | +1.0 [+0.5, +1.5] | +0.1 [-0.1, +0.3] | 0.00 | 1.4e+06 | +14.4 [+4.2, +24.6] | 122548 |
| iterated | 10 | +0.97 [+0.41, +1.53] | +1.52 [+0.64, +2.41] | +0.011 [+0.001, +0.021] | +0.002 [-0.001, +0.005] | +1.04 [+1.01, +1.07] | +10.0 [+9.2, +10.8] | +1.7 [+0.7, +2.7] | +0.2 [-0.1, +0.5] | 0.00 | 1.38e+06 | +15.5 [+7.0, +24.1] | 122197 |
| local | 10 | +1.12 [+0.28, +1.97] | +1.58 [+0.57, +2.58] | +0.017 [+0.001, +0.032] | +0.003 [-0.000, +0.006] | +1.04 [+1.01, +1.07] | +10.5 [+9.7, +11.3] | +1.2 [+0.4, +2.0] | +0.1 [-0.1, +0.3] | 0.00 | 1.4e+06 | +15.8 [+4.5, +27.1] | 97525 |
| no_gate | 10 | +4.17 [+3.34, +5.00] | +4.79 [+3.70, +5.88] | +0.110 [+0.085, +0.135] | +0.018 [+0.009, +0.027] | +1.27 [+1.18, +1.35] | +16.4 [+16.0, +16.8] | +14.0 [+12.7, +15.3] | +0.0 [+0.0, +0.0] | 0.26 | 1.45e+06 | +68.3 [+54.6, +81.9] | 20160 |
| no_rotation | 10 | +0.97 [+0.16, +1.79] | +1.34 [+0.39, +2.29] | +0.014 [-0.000, +0.028] | +0.002 [-0.001, +0.005] | +1.03 [+1.00, +1.06] | +11.3 [+11.0, +11.6] | +1.4 [+0.3, +2.5] | +0.0 [+0.0, +0.0] | 0.00 | 1.4e+06 | +13.8 [+3.0, +24.7] | 146866 |
| one_shot | 10 | +0.37 [-0.09, +0.83] | +0.56 [-0.15, +1.26] | +0.005 [-0.002, +0.012] | +0.001 [-0.001, +0.003] | +1.01 [+1.00, +1.03] | +1.0 [+1.0, +1.0] | +0.3 [-0.0, +0.6] | +0.0 [+0.0, +0.0] | 0.00 | 1.37e+06 | +5.3 [-1.1, +11.7] | ∞ |
| recursive | 10 | +0.99 [+0.23, +1.75] | +1.41 [+0.54, +2.27] | +0.014 [+0.001, +0.028] | +0.005 [+0.000, +0.010] | +1.05 [+1.02, +1.08] | +33.0 [+29.9, +36.1] | +1.1 [+0.6, +1.6] | +0.2 [-0.1, +0.5] | 0.09 | 1.42e+06 | +12.8 [+2.1, +23.4] | 131769 |

## Static references (final set, Δ vs v0, CI over tasks)

| policy | Δgain in | Δgain transfer | Δregr in | Δbugs in | tokens× |
|---|---|---|---|---|---|
| manual | +2.94 [+1.89, +3.99] | +2.09 [+0.97, +3.21] | +0.065 [+0.018, +0.112] | +0.040 [+0.006, +0.074] | 1.55 |
| linear_v1 | +5.26 [+4.02, +6.50] | +7.64 [+5.86, +9.42] | +0.255 [+0.178, +0.332] | +0.100 [+0.054, +0.146] | 2.97 |

## Paired arm contrasts (Δgain in-distribution, by meta seed)

| contrast | mean [95% CI] |
|---|---|
| iterated-one_shot | +0.60 [-0.16, +1.35] |
| recursive-iterated | +0.02 [-0.98, +1.03] |
| recursive-evidence_fixed | -0.08 [-1.27, +1.11] |
| iterated-local | -0.15 [-1.17, +0.86] |
| iterated-diagnosis_static | +0.29 [-0.77, +1.35] |
| iterated-no_rotation | -0.00 [-1.18, +1.17] |
| no_gate-iterated | +3.20 [+2.28, +4.12] |

## Generation curves (in-distribution final-set gain % of the active version, mean over runs)

- **diagnosis_static**: g0: 5.82, g1: 5.92, g2: 6.00, g3: 6.00, g5: 6.15, g7: 6.22, g10: 6.22
- **evidence_fixed**: g0: 5.69, g1: 5.69, g2: 5.78, g3: 5.78, g5: 5.78, g7: 5.78, g10: 5.86, g15: 6.08, g20: 6.31, g30: 6.66, g39: 6.70
- **iterated**: g0: 5.81, g1: 5.98, g2: 6.05, g3: 6.23, g5: 6.34, g7: 6.40, g10: 6.60
- **local**: g0: 5.63, g1: 5.89, g2: 6.01, g3: 6.09, g5: 6.10, g7: 6.32, g10: 6.64
- **no_gate**: g0: 6.06, g1: 6.29, g2: 6.68, g3: 7.00, g5: 7.88, g7: 8.57, g10: 9.40, g15: 9.76
- **no_rotation**: g0: 5.81, g1: 5.99, g2: 6.17, g3: 6.25, g5: 6.50, g7: 6.50, g10: 6.60
- **one_shot**: g0: 6.00
- **recursive**: g0: 5.69, g1: 5.69, g2: 5.80, g3: 5.80, g5: 5.80, g7: 6.03, g10: 6.21, g15: 6.45, g20: 6.45, g30: 6.63, g39: 6.62

## Kept promotions (iterated)

| run | v | diff | operator | gate Δ | final Δ vs parent |
|---|---|---|---|---|---|
| iterated-c0 | 1 (promoted) | `{"stats.alpha": 0.0708}` | mutate:stats.alpha | 0.73 | 0.41 |
| iterated-c1 | 1 (promoted) | `{"stats.alpha": 0.0866}` | mutate:stats.alpha | 1.38 | 0.80 |
| iterated-c1 | 2 (promoted) | `{"stats.alpha": 0.1299}` | missed->alpha_up | 0.93 | 0.70 |
| iterated-c2 | 1 (promoted) | `{"stats.alpha": 0.0693}` | mutate:stats.alpha | 0.99 | 0.36 |
| iterated-c4 | 1 (promoted) | `{"stats.alpha": 0.07500000000000001}` | missed->alpha_up | 0.99 | 0.61 |
| iterated-c5 | 1 (rolled_back) | `{"stats.alpha": 0.07500000000000001}` | missed->alpha_up | 0.63 | 0.61 |
| iterated-c5 | 2 (promoted) | `{"fidelity.min_pairs_for_model": 1}` | mutate:fidelity.min_pairs_for_model | 0.84 | 0.31 |
| iterated-c5 | 3 (promoted) | `{"stats.alpha": 0.07500000000000001}` | missed->alpha_up | 0.65 | 0.63 |
| iterated-c5 | 4 (promoted) | `{"stats.alpha": 0.11250000000000002}` | missed->alpha_up | 1.75 | 0.46 |
| iterated-c5 | 5 (promoted) | `{"stats.min_df_accept": 2}` | missed->less_df | 1.31 | 0.24 |
| iterated-c6 | 1 (promoted) | `{"stats.alpha": 0.07500000000000001}` | missed->alpha_up | 0.93 | 0.61 |
| iterated-c7 | 1 (rolled_back) | `{"stats.max_pairs": 6}` | mutate:stats.max_pairs | 1.83 | 0.16 |
| iterated-c7 | 2 (promoted) | `{"stats.alpha": 0.0851}` | mutate:stats.alpha | 1.46 | 0.80 |
| iterated-c8 | 1 (promoted) | `{"stats.alpha": 0.07500000000000001}` | missed->alpha_up | 0.91 | 0.61 |
| iterated-c8 | 2 (promoted) | `{"stats.alpha": 0.11250000000000002}` | missed->alpha_up | 0.46 | 0.60 |
| iterated-c8 | 3 (promoted) | `{"stats.alpha": 0.16875}` | missed->alpha_up | 1.72 | 0.82 |
| iterated-c8 | 4 (promoted) | `{"stats.alpha": 0.25312500000000004}` | missed->alpha_up | 0.65 | 0.65 |
| iterated-c9 | 1 (promoted) | `{"stats.alpha": 0.0688}` | mutate:stats.alpha | 0.48 | 0.37 |
| iterated-c9 | 2 (promoted) | `{"stats.alpha": 0.1032}` | missed->alpha_up | 0.76 | 0.73 |
