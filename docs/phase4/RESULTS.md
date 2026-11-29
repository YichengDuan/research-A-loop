# Phase 4 results: causal hypothesis graph (M4.0–M4.3, M4.4 partial)

Pre-registered in [PREREGISTRATION.md](PREREGISTRATION.md) at commit `5ab30a4`, before any confirmatory seed
or confirmatory GPU measurement. Design: [../ADR-0004-causal-hypothesis-graph.md](../ADR-0004-causal-hypothesis-graph.md).
Generated tables: [results/summary.md](results/summary.md) (simulation), [real/summary.md](real/summary.md)
(GPU). Per-world rows: `results/per_world.json.gz`; raw GPU records: `real/results-*.json`.

```bash
uv run python scripts/phase4_study.py --seeds 10000:10500 --out docs/phase4/results
uv run python scripts/phase4_study.py --real docs/phase4/real/results.json --out docs/phase4/real   # both GPUs combined
```

**Read §6 (limits) before quoting any number.** The simulation worlds were built around the mechanisms the
graph policy models, and the M4.4 items (H3 video task, LLM campaign with the graph enabled) were not run.

## 1. M4.0: contracts, evidence rules, baseline

- Baseline before Phase 4: the Phase 3 head `ffad5e7` (Phase 2 included), merged into this branch,
  146 tests passed, 2 skipped. With Phase 4 added, the suite has the same tests plus 19 new ones in
  `tests/test_hypgraph.py`. With `hypothesis_graph.enabled: false`, the graph writes no rows and adds no
  context, and the toy loop makes the same decisions (ACCEPT, ACCEPT, REJECT) (tested).
- The evidence rules are enforced in code and each has a test:
  - LLM-proposed claims stay `proposed`; LLMs and models cannot change a status.
  - Predictions, observational evidence, evidence without experiment ids, and non-isolated interventions
    cannot promote a claim.
  - A promoted claim adopts its evidence's scope. Cross-scope promotion and cross-scope pooling are refused.
  - `causal=True` is allowed only from a controlled or factorial design.
  - Human overrides are audited.
- Inside the loop, every hypothesis's supported or refuted status traces back to its experiment ids and to the
  version it was measured on. A frozen-constraint failure becomes a supported `conflicts_with` edge to the
  constraint. `skip_duplicates` avoids re-measuring an intervention already decided in the same scope (no
  experiment runs). The same intervention on a new best version is a new scope and is measured again.

## 2. Simulation: pre-registered tests (seeds 10000–10499, 500 worlds per study)

| Test | Rule | Result | Verdict | Predicted |
|---|---|---|---|---|
| **H4.2** A1 | cost to correct support: active − predicted gain, CI < 0 | −0.739 [−0.840, −0.641] | **PASS** | pass |
| A2a | … − round robin | −0.323 [−0.416, −0.231] | **PASS** | pass |
| A2b | … − random | −0.641 [−0.750, −0.536] | **PASS** | pass |
| A3 | wrong-conclusion rate of active ≤ 0.05 | 0.048 | **PASS** (barely) | uncertain |
| A4 | unforeseen-cause worlds: wrong rate, active − no catch-all, CI < 0 | −0.574 [−0.702, −0.426] | **PASS** | pass |
| **H4.3** B1 | final utility, interaction-aware − blind merge, CI > 0 | +0.0256 [+0.0199, +0.0313] | **PASS** | pass |
| B2 | degradation rate, interaction-aware − blind merge, CI < 0 | −0.032 [−0.060, −0.004] | **PASS** | fail |
| B3 | interaction-aware − same without interaction estimates, CI > 0 | +0.0103 [+0.0063, +0.0146] | **PASS** | uncertain |
| B4 | interaction-aware − greedy sequential merge, CI > 0 | −0.0357 [−0.0416, −0.0303] | **FAIL** | fail |
| **H4.1** C1a | final gain, graph − linear (pct points) | +24.25 [+22.65, +25.81] | **PASS** | pass |
| C1b | … − equal-budget hypothesis tree | +17.16 [+15.70, +18.59] | **PASS** | pass |
| C2a–d | … − random / greedy / MCTS / evolution | +22.5 / +11.1 / +6.5 / +39.7, all CIs > 0 | **PASS** | pass |
| C3 | repeat ratio graph < linear | 0.000 vs 0.187 | **PASS** | pass (by construction) |
| C4a | graph − no mechanism relations | +8.06 [+6.99, +9.22] | **PASS** | pass |
| C4b | graph − no hardware prior | +11.92 [+11.08, +12.77] | **PASS** | pass |
| C4c | graph − no information gain (profile actions) | +0.59 [+0.38, +0.80] | **PASS** | uncertain |
| C4d | graph − no interaction (Amdahl share update) | +0.26 [−0.08, +0.60] | **FAIL** | uncertain |
| C4e | graph − no condition beliefs | +0.51 [+0.28, +0.73] | **PASS** | uncertain |
| C4f | graph − no dedup | **−0.79** [−1.19, −0.40] | **FAIL** (reversed) | uncertain |
| C5 | false prunes: graph 0, ban-on-shared-failure > 0 | 0.00 vs 3.30 per campaign | **PASS** | pass |
| C6 | campaigns with a wrong dominant-mechanism claim ≤ 0.15 | 0.118 | **PASS** | uncertain |
| C7 | gain after 25% of the budget, graph − MCTS | +22.64 [+20.86, +24.39] | **PASS** | pass |

22 of 25 tests pass. B4 (predicted to fail), C4d and C4f fail. B2 passed against its prediction.

## 3. What the simulation says

**H4.2 (discrimination): supported in simulation.** Choosing the intervention with the most bits per unit
cost reaches a correct, supported conclusion at 72% of the cost of choosing by predicted performance
(1.86 vs 2.60), and beats one-hypothesis-at-a-time testing (2.18) and random choice (2.50). Ignoring cost
(info only) uses the fewest experiments when correct (1.21) but costs the most (2.50), because it buys the
expensive diagnostic. The catch-all matters: in worlds whose true cause was not among the proposals, the
policy without it supported a wrong hypothesis in 100% of cases. With it, the rate falls to 43%, which is
still high. **An unforeseen cause is the main source of the 4.8% wrong conclusions (A3 passed with almost no
margin).** A hardware prior (exploratory) cuts the cost further, to 1.52.

**H4.3 (interactions): partly supported, with a strong caveat.** Against blind merging of all individually
positive optimizations, the interaction-aware strategy ends with higher utility (+0.026 log units, about
2 points of speed-up) and degrades less often (3.8% vs 7.0% of worlds; we had predicted no difference). The
interaction estimates contribute, beyond the compatibility precheck (B3, +0.010). **However, simply adding
optimizations one at a time and measuring the cumulative version (greedy sequential) is clearly better
(+0.036 over the graph strategy) and cheaper (18 vs 27 runs).** In a sequential loop, measuring the
combination you would ship is a more efficient way to account for interactions than estimating the
interactions. Factorials earn their cost where versions are combined blindly (parallel branches, crossover)
or where an interaction itself is the research question. The evolutionary baseline with blind crossover is
the worst strategy in study C (40% vs 80%, with 0.20 false accepts per campaign).

**H4.1 (graph-driven search): supported in simulation, but mostly through two components.** The graph policy
reaches 79.8% final gain vs 73.3% (MCTS over mechanisms), 68.7% (greedy), 62.7% (equal-budget hypothesis tree)
and 55.6% (linear proposal order). The gap is largest early (25% of the budget: 49.9% vs 27.3% for MCTS).
Ablations show where the gain comes from:
- the hardware prior (−11.9 points without it; an assumption of the world, see §6);
- mechanism relations (−8.1 points without them).

Profile actions (+0.6), condition beliefs (+0.5) and the Amdahl share update (+0.3, not significant) add
little. **Deduplication cost 0.8 points** (C4f, reversed). Measuring a rephrased duplicate again gives a
candidate whose first measurement failed for an unrelated reason (5% risk) or fell just below the threshold a
second chance. Dedup is still the right default when the duplicate's earlier result is decisive; the
simulation's duplicates often were not. The shared-failure rule works as designed: banning every variant after
one shared precondition failure prunes 3.3 feasible candidates per campaign, while the precheck rule prunes
none, at no loss of gain. The graph's belief about the dominant mechanism is still overconfident: 51% of
campaigns end with p ≥ 0.9 on one mechanism, and 11.8% of campaigns are wrong. That is why such beliefs stay
`proposed` in the graph and are never published as findings.

**Maintenance cost:** 17 decisions per campaign and about 46 ms of policy time per campaign (Dirichlet Monte
Carlo included). That is negligible next to one GPU experiment.

## 4. Real GPU checks

### 4.1 RTX 3070 Ti (protocol as pre-registered, except the VRAM override in §5)

Every measurement went through the Phase 1 scheduler behind the Phase 3 idle gate. Every intervention or
factorial cell was a git commit on the same base, and each effect is the median of paired, order-alternated
replicates (warmup 10, 30 timed steps). Full tables: [real/summary.md](real/summary.md).

| Test | Rule | Result | Verdict | Predicted |
|---|---|---|---|---|
| M | manipulation check: designed intervention ≥ 25%, others within ±10% | 3/3 cases (pin +30.7, fuse +99.2, half +75.1; off-target ≤ 2.9) | **PASS** | uncertain |
| D1 | active supports the designed cause in every case, no wrong support | 3/3 supported (posterior 0.963 / 0.995 / 0.979), 0 wrong | **PASS** | pass |
| D2 | ≤ 2 measured interventions per case on average | 2.33 (2, 3, 2) | **FAIL** | pass |
| F1 | fp16 × TF32: antagonism, keep fp16 alone, blind additive prediction ≥ 5 points too high | fp16 +78.8%, TF32 +67.3%, both +78.8%; δ = −1.12 [−1.15, −1.10]; additive prediction +93.1%; keep_best_single (10) | **PASS** | pass |
| F2 | pinned copy × fused chain: additive in seconds, synergy in log utility, merge | pin +44.8%, fuse +33.1%, both +53.3%; raw contrast **+25.2% [+20.8, +29.7]** of T00; log δ −0.24 (antagonism); merge_and_retest (U11 − U(pin) +0.165 [+0.143, +0.187]) | **FAIL** | uncertain |
| G | every recorded supported/refuted claim cites experiment ids | 13 findings, all traced | **PASS** | pass |

What this shows:

- **M4.1 works on real hardware.** For each case, the policy supported the cause we built into the workload,
  and it refuted the other two and the catch-all. **It was no cheaper than the baselines here:** with equal
  costs and symmetric predictions, every strategy (active, round robin, predicted gain, random, info-only)
  used 7 measurements over the three cases. The first choice is a tie that is broken by a fixed rule (D2
  failed in the launch case, where the tie-break tested the two wrong targets first). The efficiency claim
  (H4.2) therefore rests on the simulation, where costs and informativeness differ between interventions.
- **F1 is the textbook redundant pair.** TF32 only matters for fp32 matmuls, so with fp16 it adds nothing.
  Blind addition of the two main effects would predict +93%; the measured combination is +78.8%, which equals
  fp16 alone. The graph records a causal `conflicts_with` (local factorial, this device and code) and keeps
  fp16 alone.
- **F2 falsified our prediction, and in an informative way.** We predicted that a pinned copy and a fused
  elementwise chain act on independent stages, so they would be additive in seconds. The raw contrast is
  +25% of the baseline step time instead: the two savings overlap. A pinned `non_blocking` copy lets the host
  issue the elementwise launches while the DMA runs, so both changes shorten the same host-side critical path.
  The combination is still credibly the best version, so the proposal is to merge and retest. Blind addition
  would have over-predicted it by 10 points (63.5% vs 53.3%). This is why the runtime estimates interactions
  from measurements rather than from what the mechanism labels suggest.

### 4.2 RTX A2000 Laptop (idle gate off, under contention; see §5)

| Check | A2000 result |
|---|---|
| M | transfer case **failed** (pin −11.5%, fuse +0.3, half +4.2); launch (fuse +98.9) and compute (half +79.9) verified |
| D1 | launch and compute supported (0.995, 0.978); transfer case **inconclusive** (leader at 0.37). Nothing wrongly supported |
| D2 | 3 and 2 measurements in the verified cases |
| F1 | fp16 +78.9%, TF32 +67.4%, both +78.0%; δ −1.15 [−1.24, −1.07] antagonism. The proposal is **measure_more**, not keep_best_single: with the extra noise, U11 − U(fp16) has CI [−0.097, +0.030], whose upper end exceeds the ±0.02 equivalence margin |
| F2 | pin +20.6% (vs +44.8% on the 3070 Ti), fuse +26.5%, both +27.6%; inconclusive, measure_more |

### 4.3 Pre-registered verdicts over both GPUs

| Test | Verdict | Why |
|---|---|---|
| M | **FAIL** | 5/6 cases verified; the A2000 transfer case failed under contention |
| D1 | **PASS** | 5/5 verified cases supported correctly; 0 wrong supports in all 6 cases, including the contaminated one |
| D2 | **FAIL** | 2.40 measurements per verified case |
| F1 | **FAIL** | antagonism on both GPUs, but the A2000 proposal was measure_more instead of keep_best_single |
| F2 | **FAIL** | the time-additivity prediction was wrong (3070 Ti); inconclusive on the A2000 |
| G | **PASS** | 21 findings, all traced to experiment ids |

2 of 6 pass over both GPUs (4 of 6 on the 3070 Ti alone). The failures split into two kinds.
- **Our predictions were wrong:** D2, which depends on the tie-break with symmetric costs, and F2, where the
  savings overlap in time.
- **The A2000 data was degraded:** with the idle gate off, the desktop drew at about 23% on the A2000, ComfyUI
  rendered at about 97% on the other GPU, and the two GPUs share the host transfer path. On that data the
  safety rules behaved as intended. The policy concluded nothing rather than something wrong (the transfer
  case), and asked for more blocks rather than deciding (F1, F2). This degraded run is the strongest real
  evidence we have that the evidence rules are conservative. It is not evidence about efficiency.

## 5. Deviations from the pre-registration

1. The A2000 was busy with a user job (a 3DGS research script at 99% utilization, plus a ComfyUI server) when
   the real runs started, so the 3070 Ti was measured first, separately (`--gpus 3070Ti`).
2. The A2000 was measured later. Its first case (transfer) ran right after the user job finished, behind the
   idle gate, while ComfyUI was rendering on the 3070 Ti. The desktop (Xorg, GNOME Shell, Firefox) then kept the
   A2000 at 23–33% utilization, so the rest was run with **the idle gate off** (`--no-idle-gate`, at the user's
   request). Load at the start: `real/a2000-load-at-start.txt`. The pre-registration required the gate; the
   roadmap does not. A2000 timings are therefore contaminated by other work, as §4.2 shows.
3. The 3070 Ti holds 2.3 GiB for the desktop and an idle ComfyUI server, above the examples'
   `busy_vram_threshold_mb: 2048`, so the scheduler would never start a job. The script got a
   `--busy-vram-mb 3000` override (in memory; the frozen benchmark config is unchanged). The Phase 3
   utilization idle gate (≤ 10% utilization, foreign compute processes idle) still applied to every measurement.

## 6. Limits

- **The simulated worlds are ours.** Time shares, Amdahl stacking, shared preconditions, duplicates and the
  hardware prior's noise were all chosen by us, and the graph policy models exactly these. Study C shows that
  the implementation uses that structure correctly. It does not show that real research campaigns have it.
- The C4b effect (+11.9) assumes a hardware prior with log-sd 0.5 on time shares. Phase 3 measured latency
  accuracy (≈ 5–7% MAPE on its workloads), not share accuracy on arbitrary code.
- The graph was exercised inside the loop only with mock agents. No LLM campaign with
  `hypothesis_graph.enabled: true` was run, so it is unverified whether coordinators use the context, report
  mechanisms usefully, or stop re-proposing tested interventions.
- No H3 video task and no unseen real task (M4.4). Only pairwise interactions; no fractional designs.

## 7. Full real test: LLM agents + graph + Phase 3 model (2026-11-27, functional test, not pre-registered)

Purpose: check that the Phase 4 machinery works end to end with real agents, the Phase 2 evidence layer and the
Phase 3 hardware model, and fix what breaks. Measured effects here are a functional check, not a study.

Setup: `examples/torch-gpu/researchloop-graph.yaml`
- task: 4096³ matmul, precision and TF32 settings plus free code edits, max_rel_error ≤ 2e-3;
- `evidence.policy: adaptive_v1`; Phase 3 model `hw-model.json` (hwm-3.1);
- `hypothesis_graph` enabled with `skip_duplicates`;
- coordinator: Antigravity; engineer: Claude Code (Sonnet);
- reviewer: Antigravity in runs 1–2 (Codex had no balance), Codex in run 3.

Records: [real-agents/](real-agents/) (exported graphs and reports per run).

| Run | GPU | Iterations | Decisions | Graph statuses | Phase 3 checks |
|---|---|---|---|---|---|
| 1 `…170903-936b` | A2000 (desktop load) | 5 | ACCEPT (TF32 +67.3%), ACCEPT\* (fp16 +32.6%), REJECT\* (drop `.float()`, +7.0%), REJECT (false duplicate, bug 2), REJECT (TF32 off, −17.1%) | supported, supported, supported (measurement) + human constraint, inconclusive, refuted | 3/3 inside (66.4→67.3, 35.7→32.6, 0.0→−17.1); abstained on the code change |
| 2 `…181754-4958` | 3070 Ti (intermittent foreign load) | 4 | ACCEPT (TF32 +61.7%), ACCEPT (fp16 +35.6%), REJECT (config caching, n=1), REJECT after 2 RETRYs (cuBLAS path, CI [−10.6, +25.7]) | supported, supported, inconclusive, inconclusive | 2/2 inside; abstained twice |
| 3 `…191619-b887` | 3070 Ti | 2 | ACCEPT (TF32 +71.1%), ACCEPT after 1 RETRY (fp16 +34.3%), both approved by Codex | supported, supported | 2/2 inside |

\* human gates. In run 1 the user decided both (ACCEPT; REJECT to keep the float32 output contract). Later gates
were to be answered by a simulated human (Claude, labelled as such); none occurred in runs 2–3.

Verified with real agents:
- The coordinator receives the graph context. It answers with the optional `GraphHypothesis` fields (every
  hypothesis named a mechanism from the vocabulary and listed 2–3 competing explanations). These stay
  `proposed`.
- Every decided hypothesis becomes supported, refuted or inconclusive only from its paired measurement, with
  experiment ids and the version it was measured on. RETRY and NEEDS_HUMAN leave the graph untouched until the
  decision is final.
- Before implementation, the Phase 3 model predicts each parameter-level hypothesis. The prediction is stored as
  non-promoting `prediction` evidence, checked against the measurement afterwards (7/7 inside the 90%
  interval, mean |error| 3.6 points), and shown back to the coordinator. On code changes it has no builder
  for, the model abstains instead of guessing. The mechanism prior of the current best ("compute") is in the
  context.
- The graph never changed a decision, an evaluation, a budget or a gate.
- `researchloop graph discriminate`, `graph factorial`, `graph show` and `graph export` were run directly on
  the real stores.

Bugs found and fixed during the test, each with a regression test:
1. **ACP read-only classifier** (Phase 1 adapter, which blocks the reviewer). `git -C <path> status` was
   denied: the path after `-C` was taken for the subcommand. Antigravity then failed the whole tool batch
   (including its `read_file` calls), so the reviewer could not inspect the diff and answered `concerns`, which
   created a needless human gate. Fixed: `-C <path>` and `--no-pager` are skipped, while `-c key=value` is still
   rejected because it can set an executing pager.
2. **False duplicates.** An intervention's identity was its tunable parameters only. Coordinators restate the
   current parameters for every code change, so a different change with the same parameters was skipped as a
   duplicate (run 1, iteration 4). Fixed: identity = parameters + normalized description. Before implementation,
   only an exact restatement is a duplicate; identical implementations are still caught after implementation by
   the Phase 2 fingerprint reuse. Verified live in run 2, where iterations 3 and 4 kept the same parameters and
   were both measured.
3. **Decision-time intervention lookup.** The decision hook recomputed the intervention id from parameters that
   the engineer may have changed, which could point at a missing node. Fixed: the hypothesis node stores its
   intervention id.
4. **Human rejections were invisible.** A human REJECT of a measured-positive candidate (an API contract
   reason) left only a `supported` measurement in the graph. Fixed: it becomes a human-sourced, audited
   `conflicts_with` constraint, shown in the coordinator context and in duplicate messages.

Observations (not fixed; outside Phase 4 or by design):
- With `pairing: always`, a candidate can be accepted after **one** pair by borrowing pooled variance from
  earlier candidates. Under foreign load (12% within-run jitter) this produced wide or contradictory one-pair
  results (run 2, iteration 4: −102%, then +39.5% on retry, then +7.5% with CI [−10.6, +25.7]). This is
  Phase 2's `min_df_accept` design; coordinators and reviewers flagged it and asked for retries.
- Antigravity occasionally fails to start a session (retried successfully) or ends a review without writing
  its result file (counted as a failed review; the coordinator then chose RETRY).
- Token use (input/output) over the three runs: coordinator and Antigravity reviewer 1.53 M / 0.31 M,
  Claude engineer < 0.1 M output, Codex reviewer 96 k / 6 k. Cost is not reported by these harnesses.
