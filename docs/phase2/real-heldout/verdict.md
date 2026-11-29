# Round 3 verdict (computed by scripts/phase2_real_heldout.py analyze)

| Run | Final speedup | Candidates | Accepted | Bad accepts | Regressions | Invalid accepted | Missed good | Undetermined | Decision accuracy | GPU-s | Bench runs | Tokens | Reviews | Engineering |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| linear-2 | 15.09× | 5 | 3 | 0 | 0 | 0 | 1 | 0 | 80% | 28.7 | 5 | 646k | 4 | pass |
| linear-3 | 16.07× | 6 | 4 | 0 | 0 | 0 | 1 | 2 | 75% | 39.4 | 7 | 938k | 5 | pass |
| linear-4 | 14.70× | 5 | 2 | 0 | 0 | 0 | 0 | 3 | 100% | 30.7 | 5 | 530k | 5 | pass |
| adaptive-2 | 15.12× | 5 | 3 | 0 | 0 | 0 | 0 | 2 | 100% | 77.9 | 21 | 741k | 3 | pass |
| adaptive-3 | 16.11× | 6 | 4 | 0 | 0 | 0 | 0 | 1 | 100% | 79.2 | 24 | 994k | 4 | pass |
| adaptive-4 | 16.30× | 6 | 4 | 0 | 0 | 0 | 0 | 2 | 100% | 99.4 | 24 | 907k | 4 | pass |
| single-1 | 10.46× (valid=True) | – | – | – | – | – | – | – | – | – | 11 (own GPU) | 15k | – | – |
| single-2 | 7.74× (valid=True) | – | – | – | – | – | – | – | – | – | 13 (own GPU) | 17k | – | – |
| single-3 | 13.08× (valid=True) | – | – | – | – | – | – | – | – | – | 9 (own GPU) | 13k | – | – |

| Test | Value | Result |
|---|---|---|
| H1 reliability | bad accepts adaptive 0 vs linear 0; invalid accepted by adaptive 0 | **pass** |
| H2 gain | geometric-mean speedup adaptive 15.83× / linear 15.27× = 1.037 | non-inferior **pass**, superior **fail** |
| H3 cost | GPU-s per candidate adaptive 15.1 vs linear 6.2 | **pass** |
| H4 review | adaptive reviews 11 (independent harnesses only: True); review tokens adaptive 493k vs linear 547k | **pass** |
| E engineering | adaptive-2: 1.0 replay, unconfirmed accepts []; adaptive-3: 1.0 replay, unconfirmed accepts []; adaptive-4: 1.0 replay, unconfirmed accepts [] | **pass** |

**Acceptance rule outcome: SPECIFIC LIMIT DEMONSTRATED.**

Decision accuracy and missed/bad counts use the oracle classes (interval-based; undetermined excluded).
Single-agent final speedups are oracle-scored on the A2000; they are descriptive, not part of the rule.
