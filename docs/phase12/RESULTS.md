# Phase 12 · Comparing canopy models on held-out locations and years

> **Workflow demonstration.** The joint holdout covers six geographic cells. The example illustrates how to evaluate predictions and cannot establish a biological mechanism.
>
> [English](../use-cases/README.md#predict-spring-green-up) · [简体中文](../use-cases/README_ZH.md#冷量能解释森林返青吗)

[Protocol](README.md) · [English journal](JOURNAL.md) · [Model lock](lock/lock.json) · [Study data](study.json) · [Writing sample](paper/manuscript.md) · [Data credits](CREDITS.md)

**The prespecified chilling model showed no clear transfer benefit.** In new locations and later
years together, adding the fixed chill adjustment increased mean absolute error by 0.04
days. The estimated gain was −0.04 days, with a descriptive 95% interval of −1.50 to +0.50.
These observations leave the effect uncertain.

**The retained model had lower error in this example.** Its error fell from 11.31
to 6.46 days relative to heat alone. The reduction was 4.84 days (1.54 to 8.94), or
42.8%. Removing the chilling gate and refitting changed only one of 42 predictions.
The retained model still predicted green-up 5.25 days too early on average in this set.

## Transfer after selection

Each entry is mean absolute error in days. We first averaged within each camera site and
then weighted sites equally. The three columns contain disjoint site-years. The [cell summaries](cells.json) let you
recompute each column by weighting cell errors by the number of sites.

| Model | New cells through 2020 | Later years in development cells | New cells in 2021–2023 |
|---|---:|---:|---:|
| Site-years / sites / geographic cells | 194 / 25 / 6 | 160 / 62 / 34 | 42 / 19 / 6 |
| Pooled development median date | 10.37 | 13.20 | 9.22 |
| Heat alone | 11.79 | 10.64 | 11.31 |
| Heat with fixed chill adjustment | 11.84 | 10.94 | 11.35 |
| Heat gated by triangular chilling | 11.06 | 10.32 | 10.54 |
| Heat gated by day length | 6.62 | 5.94 | 6.52 |
| Retained model with both gates | 6.63 | 5.94 | 6.46 |

![Locations, observed and predicted dates, and reductions in absolute error](transfer.png)

Panel A locates cameras by sampling group. Panel B compares predictions with observed dates
in the joint holdout. The dashed line marks agreement. Each point represents a site-year,
and points can overlap. Panel C shows paired reductions in error. Bars span the 2.5th and
97.5th percentiles of 2,000 geographic cell resamples. The intervals condition on one
parameter fit. Six reserved cells provide limited information about geographic uncertainty.

The exploratory comparison with day length alone gave the retained model a 0.053-day
advantage on joint transfer (0.000 to 0.300). Its error was slightly higher in each of the
other sets. Day length tracks date and latitude. Good predictions therefore do not
establish a physiological response to light.

## Would a warmer winter delay green-up?

Adding 2 °C only to the preceding 91 days moved the fixed chill model's joint predictions
0.83 days later on average. The retained model moved them 0.035 days earlier. Only two of
its 42 predictions changed. The perturbation covers roughly October through December and
leaves spring weather unchanged. These are model sensitivities. They do not settle the
causal question about winter warming.

## What the loop did

Codex proposed two hypotheses. Claude implemented each one. Antigravity independently
reviewed both changes. Seven research calls completed with no human ruling. The operator
defined the protocol, added the exploratory refits after seeing the first development
comparison, and scored transfer after committing the selected source in `9fd6e7a`.

1. **Accept the [joint model](lock/first.py).** Across three paired parameter searches,
   development error fell by 38.23% on average. The runtime interval was +28.98% to
   +47.49%. Chilling accumulates through the preceding day, including spring. Day length
   scales daily heat through a ramp between 10 and 14 hours.
2. **Decline the [simpler model](lock/second.py).** Dropping the chilling gate looked
   3.40% better against a stored score. Fresh paired references gave a mean change of
   −0.90% across two pairs, with an interval of −8.22% to +6.42%. Measurement stopped
   with an inconclusive statistical verdict. The loop retained the joint model. This
   decision provides no evidence that chilling is necessary.

The search intervals describe variation across scrambled parameter searches on reused
development observations. They use a per-look confidence level of 98.33%. The transfer
intervals above address a different source of uncertainty. All final refits used the same
4,096 draws at seed 12000. The archived first and selected models are identical. The
second candidate implements the same function as the day-length ablation.

## Compute and records

For the heat baseline, all CPU and GPU predictions agreed. Median time for the five-fold
parameter search fell from 6.38 s on two CPU threads to 0.228 s on one RTX 3070 Ti
([timings](timing.json)). This 28-fold ratio excludes startup, file reads and agent time.
The runtime recorded 23.0 GPU seconds for the search campaign. Transfer and timing runs
were separate.

The journal replaces the local interpreter path with `$TORCH_PYTHON`. The [study record](study.json)
contains fitted unit coordinates, source hashes, errors, signed biases, intervals and the
warming sensitivity. Raw downloads, per-observation predictions and full sessions stay in
the local experiment directory. The observations come from a changing provisional archive.
Check the processed hashes before comparing a new download with this run.

A useful next test would compare the day-length gate against an equally flexible
calendar-date gate on fresh locations. That would help separate seasonal timing from
additional information carried by latitude. Keep this campaign's transfer results closed
to further model selection.
