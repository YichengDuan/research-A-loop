# Phase 4 real checks

Data: `docs/phase4/real/results.json`. Rules: docs/phase4/PREREGISTRATION.md §4.

| test | rule | result | pass | predicted |
|---|---|---|---|---|
| M | manipulation check: designed intervention >= 25% and the other two within +-10% (per case) | 5/6 cases verified | FAIL | uncertain |
| D1 | active supports the designed cause in every verified case; no wrong support in any case | supported 5/5, wrong 0 | PASS | pass |
| D2 | active needs <= 2 measurements per verified case on average | 2.40 | FAIL | pass |
| F1 | fp16 x TF32: antagonism, keep_best_single with fp16 (10), additive prediction >= 5 pts above 11 | 3070Ti: antagonism, keep_best_single/10; A2000: antagonism, measure_more/10 | FAIL | pass |
| F2 | pin x fuse: raw-scale interaction CI contains 0, log-scale verdict synergy, merge_and_retest | 3070Ti: raw CI [20.78, 29.7], antagonism, merge_and_retest; A2000: raw CI [-1.46, 49.44], inconclusive, measure_more | FAIL | uncertain |
| G | every supported/refuted claim recorded from the real runs cites experiment ids | 21 findings | PASS | pass |

## Discrimination cases

| GPU | case | pin | fuse | half | manipulation check | active measured | active leader | status | round robin | predicted gain | random | info only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3070Ti | pcie | +30.7 | +1.5 | +0.1 | ok | half,pin | pcie (0.963) | supported | 2 | 2 | 3 | 2 |
| 3070Ti | launch | +2.9 | +99.2 | +1.3 | ok | half,pin,fuse | launch (0.995) | supported | 2 | 3 | 2 | 3 |
| 3070Ti | compute | +0.7 | +0.6 | +75.1 | ok | half,pin | compute (0.979) | supported | 3 | 2 | 2 | 2 |
| A2000 | pcie | -11.5 | +0.3 | +4.2 | FAILED | half,pin,fuse | compute (0.369) | inconclusive | 3 | 3 | 3 | 3 |
| A2000 | launch | +2.3 | +98.9 | -0.6 | ok | half,pin,fuse | launch (0.995) | supported | 2 | 3 | 2 | 3 |
| A2000 | compute | -0.2 | +5.1 | +79.9 | ok | half,pin | compute (0.978) | supported | 3 | 2 | 2 | 2 |

## Factorials

| id | GPU | 00 | 10 | 01 | 11 (pct vs 00) | additive prediction | log delta [CI] | verdict | raw delta pct [CI] | U11-U(best single) [CI] | proposal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 | 3070Ti | +0.0 | +78.8 | +67.3 | +78.8 | +93.1 | -1.1223 [-1.1492, -1.0953] | antagonism | +67.45 [+66.65, +68.24] | +0.0000 [-0.0101, +0.0102] | keep_best_single |
| F2 | 3070Ti | +0.0 | +44.8 | +33.1 | +53.3 | +63.5 | -0.2448 [-0.3130, -0.1765] | antagonism | +25.24 [+20.78, +29.70] | +0.1647 [+0.1427, +0.1867] | merge_and_retest |
| F1 | A2000 | +0.0 | +78.9 | +67.4 | +78.0 | +93.1 | -1.1536 [-1.2380, -1.0691] | antagonism | +68.09 [+66.03, +70.16] | -0.0337 [-0.0973, +0.0299] | measure_more |
| F2 | A2000 | +0.0 | +20.6 | +26.5 | +27.6 | +41.5 | -0.2702 [-0.5886, +0.0483] | inconclusive | +23.99 [-1.46, +49.44] | -0.0436 [-0.3607, +0.2735] | measure_more |
