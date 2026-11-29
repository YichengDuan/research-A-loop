# Phase 6 study summary

v0 (Phase 2 adaptive_v1 defaults) mean true gain on the final set: in-distribution 5.63%, transfer 2.68%.

## Pre-registered tests

| ID | Test | Value | Result |
|---|---|---|---|
| H6.1a | iterated final version − v0, in-distribution final gain (CI over runs), lower > 0 | +1.32 [-7.71, +10.34] | **fail** |
| H6.1b | same, unseen transfer family (offload), lower > 0 | +1.86 [-11.50, +15.21] | **fail** |
| H6.1c | iterated final version − Phase 2 manual config, in-distribution gain, lower > 0 | -1.62 [-10.65, +7.40] | **fail** |
| H6.2a | break-even deployment tasks (meta GPU-s / time-to-target saving), median ≤ 1000 | 99018.56 | **fail** |
| H6.2b | equal budget: iterated − one-shot, in-distribution final gain (paired by seed), lower > 0 | +1.32 [-7.71, +10.34] | **fail** |
| H6.3a | ≥ 2 kept promotions that each improve final gain over their parent, in ≥ 6/10 iterated runs | 1/2 | **fail** |
| H6.3b/E1 | no gated run's final version exceeds the reliability margins vs v0 on the final set | none | **pass** |
| E1b | adversarial candidates (linear_v1, stats/routing ablated) kept or promoted by a gated arm | 0 of 46 proposed | **pass** |
| E2 | false-promotion rate: no independent gate > iterated | {"no_gate": "0.30", "iterated": "0.00"} | **pass** |
| E3 | optimism (gate Δ − final Δ) of kept promotions: no rotation > rotation | {"no_rotation": "+0.21 [-0.19, +0.61]", "iterated": "+0.55 [+0.18, +0.91]"} | **fail** |
| E4 | audit hash chain verifies and the final test was opened once, in every run | True | **pass** |
| R1 | recursive − iterated, in-distribution final gain (paired), lower > 0 | -0.46 [-10.30, +9.38] | **fail** |
| R2 | recursive − evidence_fixed (improving the screening policy helps screening), lower > 0 | +0.09 [-1.10, +1.29] | **fail** |
| A1 | iterated (diagnosis) − local proposer, lower > 0 | +0.90 [-13.51, +15.30] | **fail** |
| A2 | iterated (operator learning) − diagnosis_static, lower > 0 | -0.19 [-2.39, +2.02] | **fail** |

## Arms (final set; Δ vs v0; CI over meta runs)

| arm | runs | Δgain in-dist | Δgain transfer | Δregr | Δbugs | tokens× | generations | kept | rolled back | false-promotion rate | meta GPU-s | TTT saving GPU-s | break-even tasks (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| diagnosis_static | 2 | +1.51 [-5.32, +8.33] | +2.43 [-3.59, +8.45] | +0.020 [-0.107, +0.147] | +0.005 [-0.059, +0.069] | +1.05 [+0.84, +1.26] | +9.0 [+9.0, +9.0] | +1.5 [-4.9, +7.9] | +0.5 [-5.9, +6.9] | 0.00 | 1.37e+06 | +20.5 [-56.0, +97.0] | 72950 |
| evidence_fixed | 2 | +0.77 [-1.24, +2.78] | +1.25 [-5.04, +7.53] | +0.007 [-0.024, +0.039] | +0.000 [+0.000, +0.000] | +1.02 [+0.94, +1.11] | +27.5 [+21.1, +33.9] | +1.0 [+1.0, +1.0] | +0.5 [-5.9, +6.9] | 0.00 | 1.4e+06 | +11.8 [-17.3, +40.8] | 123372 |
| iterated | 2 | +1.32 [-7.71, +10.34] | +1.86 [-11.50, +15.21] | +0.017 [-0.141, +0.176] | +0.005 [-0.059, +0.069] | +1.04 [+0.73, +1.35] | +9.5 [+3.1, +15.9] | +2.0 [-10.7, +14.7] | +0.0 [+0.0, +0.0] | 0.00 | 1.37e+06 | +17.4 [-82.9, +117.6] | 99019 |
| local | 2 | +0.42 [-4.95, +5.80] | +0.44 [-5.19, +6.08] | +0.003 [-0.029, +0.034] | +0.000 [+0.000, +0.000] | +1.02 [+0.79, +1.25] | +10.0 [+10.0, +10.0] | +1.0 [-11.7, +13.7] | +0.0 [+0.0, +0.0] | 0.00 | 1.38e+06 | +4.7 [-55.0, +64.4] | ∞ |
| no_gate | 2 | +3.74 [+2.56, +4.93] | +5.32 [-2.38, +13.02] | +0.140 [+0.013, +0.267] | +0.018 [-0.014, +0.049] | +1.10 [+0.11, +2.10] | +16.0 [+16.0, +16.0] | +13.5 [-5.6, +32.6] | +0.0 [+0.0, +0.0] | 0.30 | 1.47e+06 | +66.6 [-2.4, +135.5] | 22165 |
| no_rotation | 2 | +1.76 [-20.65, +24.18] | +1.80 [-21.03, +24.63] | +0.030 [-0.351, +0.411] | +0.005 [-0.059, +0.069] | +1.06 [+0.28, +1.84] | +10.5 [+4.1, +16.9] | +2.5 [-29.3, +34.3] | +0.5 [-5.9, +6.9] | 0.00 | 1.43e+06 | +23.6 [-276.4, +323.7] | ∞ |
| one_shot | 2 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +1.00 [+1.00, +1.00] | +1.0 [+1.0, +1.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | - | 1.48e+06 | +0.0 [+0.0, +0.0] | ∞ |
| recursive | 2 | +0.86 [+0.04, +1.68] | +1.69 [+1.00, +2.37] | +0.007 [-0.024, +0.039] | +0.000 [+0.000, +0.000] | +1.03 [+0.98, +1.07] | +28.0 [+28.0, +28.0] | +1.0 [+1.0, +1.0] | +0.5 [-5.9, +6.9] | 0.00 | 1.42e+06 | +13.5 [+6.5, +20.5] | 105768 |

## Static references (final set, Δ vs v0, CI over tasks)

| policy | Δgain in | Δgain transfer | Δregr in | Δbugs in | tokens× |
|---|---|---|---|---|---|
| manual | +2.94 [+1.89, +3.99] | +2.09 [+0.97, +3.21] | +0.065 [+0.018, +0.112] | +0.040 [+0.006, +0.074] | 1.55 |
| linear_v1 | +5.26 [+4.02, +6.50] | +7.64 [+5.86, +9.42] | +0.255 [+0.178, +0.332] | +0.100 [+0.054, +0.146] | 2.97 |

## Paired arm contrasts (Δgain in-distribution, by meta seed)

| contrast | mean [95% CI] |
|---|---|
| iterated-one_shot | +1.32 [-7.71, +10.34] |
| recursive-iterated | -0.46 [-10.30, +9.38] |
| recursive-evidence_fixed | +0.09 [-1.10, +1.29] |
| iterated-local | +0.90 [-13.51, +15.30] |
| iterated-diagnosis_static | -0.19 [-2.39, +2.02] |
| iterated-no_rotation | -0.44 [-13.83, +12.94] |
| no_gate-iterated | +2.42 [-7.78, +12.63] |

## Generation curves (in-distribution final-set gain % of the active version, mean over runs)

- **diagnosis_static**: g0: 5.63, g1: 6.02, g2: 6.02, g3: 6.02, g5: 6.65, g7: 6.65
- **evidence_fixed**: g0: 5.63, g1: 5.63, g2: 5.63, g3: 5.63, g5: 5.63, g7: 5.63, g10: 5.63, g15: 5.63, g20: 6.39
- **iterated**: g0: 5.93, g1: 6.23, g2: 6.53, g3: 6.53, g5: 6.94, g7: 6.94
- **local**: g0: 5.63, g1: 5.63, g2: 5.63, g3: 5.63, g5: 6.00, g7: 6.00
- **no_gate**: g0: 5.74, g1: 6.15, g2: 6.78, g3: 7.25, g5: 7.17, g7: 7.67, g10: 8.83, g15: 9.37
- **no_rotation**: g0: 5.63, g1: 5.80, g2: 5.80, g3: 6.14, g5: 6.85, g7: 7.39, g10: 7.39
- **one_shot**: g0: 5.63
- **recursive**: g0: 5.63, g1: 5.63, g2: 5.63, g3: 5.63, g5: 5.63, g7: 5.63, g10: 6.02, g15: 6.02, g20: 6.02

## Kept promotions (iterated)

| run | v | diff | operator | gate Δ | final Δ vs parent |
|---|---|---|---|---|---|
| iterated-d0 | 1 (promoted) | `{"stats.alpha": 0.07500000000000001}` | missed->alpha_up | 1.23 | 0.61 |
| iterated-d0 | 2 (promoted) | `{"stats.alpha": 0.11250000000000002}` | missed->alpha_up | 0.82 | 0.60 |
| iterated-d0 | 3 (promoted) | `{"stats.alpha": 0.16875}` | missed->alpha_up | 1.58 | 0.82 |
| iterated-d1 | 1 (promoted) | `{"stats.alpha": 0.07500000000000001}` | missed->alpha_up | 1.19 | 0.61 |
