# Phase 2 pre-registration, round 2: policy search and confirmation

Written 2026-11-26, after round 1 ([PREREGISTRATION.md](PREREGISTRATION.md), [RESULTS.md](RESULTS.md)).
Part A was committed **before** the search ran. Part B is added after the search and **before**
the confirmatory seeds run.

## Part A: search protocol (fixed before searching)

**Motivation.** In round 1, `adaptive_v1` was reliable but too expensive per candidate: paired
reference runs halved how many candidates it could try. This round adds one new mechanism,
`stats.pairing: promotion`. The first full run is an unpaired screen against the stored best,
and a fresh reference is measured (completing paired block 0) only when the VoI rule says the
candidate is worth confirming. An unconfirmed screen can never be accepted.

**Search space** (`scripts/phase2_policy_search.py`, 183 configurations):
- pairing ∈ {always, promotion}
- fidelity ladder ∈ {on, off}
- alpha ∈ {0.05, 0.10, 0.20}
- max_pairs ∈ {3, 4, 6}
- min_df_accept ∈ {2, 3} (≤ max_pairs − 1)
- unpaired_noise_pct ∈ {4, 6, 10} (promotion only)
- prune_probability ∈ {0.1, 0.3} (ladder only)
- the two "stats off" arms (Phase 1 single-run rule, with and without the ladder)
- `linear_v1` as the reference

**Development data only:** seeds 0–99, worlds `default`, `noisy` and `marginal`.

**Objective:** maximize the mean true gain (%) over the three development worlds, **subject to**,
in every development world:
- accepted regressions ≤ 50% of `linear_v1`'s;
- accepted metric bugs ≤ `linear_v1`'s.

Ties go to fewer tokens. The constraint keeps what Phase 2 is for (reliability) and rules out
simply turning the statistics off. The Pareto front (gain vs regressions) is reported as well.

**Held-out world `heldout`.** Defined in `sim.WORLDS` at this commit and never run before the
confirmation. It has different categories and transfer, full runs cost 30 GPU-s with a 900 GPU-s
budget, and bugs and failures are more frequent.

**Confirmation:** seeds **2000–2199**, worlds `default`, `noisy`, `marginal` and `heldout`. Arms:
the selected configuration, `linear_v1` and round-1 `adaptive_v1`.

**Pre-registered tests** (per world; paired by seed):

| ID | Pass if |
|---|---|
| S1 reliability | selected config: accepted regressions ≤ 50% of linear_v1 |
| S2 non-inferior gain | 95% CI of (selected − linear) true gain has lower bound > −2.0 points |
| S3 superior gain | same CI, lower bound > 0 |
| S4 improvement over round 1 | 95% CI of (selected − adaptive_v1) true gain has lower bound > 0 |
| S5 tokens | selected config's tokens ≤ linear_v1's |

The decision rule for the runtime default is fixed in advance. If S1 and S4 pass in all four
worlds and S2 passes in at least three, the selected configuration becomes the documented
recommended `adaptive_v1` setting. Otherwise the round-1 defaults stay, and the result is
reported as negative.

## Part B: selected configuration (added after the search, before confirmation)

The search ran on dev seeds 0–99 (`docs/phase2/search/summary.md`, `grid.json`). 183
configurations; 6 m 46 s on 18 processes.

**Selected** (best feasible under the objective):
`promotion | ladder on | alpha 0.20 | max_pairs 3 | min_df_accept 2 | unpaired_noise_pct 10 | prune_probability 0.1`

```yaml
evidence:
  policy: adaptive_v1
  fidelity: {levels: [{level: 2, name: micro}], prune_probability: 0.1}
  stats: {pairing: promotion, alpha: 0.2, max_pairs: 3, min_df_accept: 2, unpaired_noise_pct: 10}
```

Dev results, mean over the 3 worlds: gain 8.57% (linear_v1 12.56%, infeasible: regressions 0.330);
regressions 0.107; tokens 517k (linear 971k).

**Observations stated before confirmation:**
1. The selected alpha (0.20) and unpaired noise (10) are both at the edge of the grid, so the true
   optimum within this design family may lie outside it. This is not acted on in this round: the
   confirmation uses the selection above, unchanged. A wider grid is an exploratory follow-up.
2. No feasible configuration reaches linear_v1's gain on the dev seeds. The best feasible one is
   about 4 points lower. **Predictions:** S1 pass; S2 (non-inferiority within 2 points) **likely
   fail** in `default` and `noisy`; S3 fail; S4 pass; S5 pass. `heldout`: no prediction.
3. The comparison arm "round-1 adaptive_v1" is the current defaults (including the post-hoc
   `min_df_accept=3`) with one L2 level, i.e. `study_configs()["adaptive_v1"]`.
