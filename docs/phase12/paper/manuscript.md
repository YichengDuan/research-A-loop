# Writing sample · Comparing spring green-up models on a small geographic holdout

> **Manuscript demonstration.** This example shows how to connect generated prose to run records. This sample has not undergone academic peer review. The joint holdout covers six geographic cells. The example illustrates how to evaluate predictions and cannot establish a biological mechanism.
>
> [English](../../use-cases/README.md#predict-spring-green-up) · [简体中文](../../use-cases/README_ZH.md#冷量能解释森林返青吗)

Run `phase12-20261203-211131-a22c` · Recorded status `stopped` · [Evidence](evidence.json)

Antigravity generated the initial draft using SCI-Skills. This edited version includes the transfer figure and clarifies uncertainty. It awaits author review. See the [protocol](../README.md), [data credits](../CREDITS.md) and [writing provenance](provenance.json).

## Abstract

Does winter temperature improve estimates of spring canopy green-up beyond accumulated heat? We paired camera observations with daily weather for 898 site-years in eastern North America. We reserved entire geographic cells and later years before comparing models. On the 42 site-years subject to both shifts, a prespecified chilling adjustment gave a mean absolute error of 11.35 days, compared with 11.31 days for heat alone. The estimated reduction was −0.04 days (95% geographic bootstrap interval −1.50 to 0.50). An independent search on development data identified a model that weighted heat by chilling and day length. Its error on the same holdout fell to 6.46 days, although predictions averaged 5.25 days early. Removing chilling and refitting changed only one prediction and raised error to 6.52 days. Day length captured most of the predictive improvement. With only six geographically reserved cells, the additional value of chilling remains uncertain. These observations cannot establish whether warmer winters delay green-up. [Evidence 1](#note-1)

## Introduction

A warm spell can advance spring development, but its effect may depend on how much cold a plant has experienced. European observations suggest that the sensitivity of leaf unfolding to warming has declined over time. Canopy photographs offer a way to investigate related patterns across landscapes. They measure changes in visible greenness across vegetation, which can occur at a different time from budburst in individual trees. [B1](#source-b1) [B2](#source-b2) [B3](#source-b3) [B4](#source-b4) [Evidence 2](#note-2)

We asked whether accounting for cold exposure improves estimates of spring green-up at unfamiliar locations in later years. We specified one comparison in advance and allowed an automated search to propose two further changes. We also examined how the fitted models responded when we increased temperatures in the preceding season while holding spring weather fixed. [Evidence 3](#note-3)

## Methods

We retrieved provisional PhenoCam records on 3 December 2026. We included deciduous broadleaf camera regions between 35° and 50° N and 65° and 100° W with records starting before 2021. We excluded Harvard, which we had inspected while developing the parser. For 2000–2023 we identified the date when daily mean green chromatic coordinate reached 25% of its seasonal rise. We required a transition in days 1–181 within reported bounds no more than 21 days apart. We kept region-years with one qualifying event and took the median across regions at each site. Daymet provided daily temperature extremes, precipitation and day length. We averaged the temperature extremes. We required complete observations for days 275–365 of the preceding year and days 1–181 of the current year. Daymet omits December 31 in leap years. [B2](#source-b2) [B3](#source-b3) [B4](#source-b4) [Evidence 4](#note-4)

We assigned two-degree geographic cells to groups by a fixed hash and separately reserved 2021–2023. Of 898 site-years at 108 sites, 502 entered development. Within development, each of five folds fitted parameters through 2017 outside the fold's cells and evaluated 2018–2020 inside them. This yielded 166 predictions at 63 sites. We averaged absolute errors within each site and then across sites with equal weights. The three disjoint transfer sets comprised new cells through 2020 (194 site-years), later years in development cells (160), and both shifts together (42 at 19 sites). The last set supplied the primary comparison. [Evidence 5](#note-5)

The baseline accumulated positive daily degrees above a fitted base temperature (−5 to 10 °C) from January 1. It predicted the first day the sum reached a fitted target (10–1,000 degree-days), or day 182 if the target remained unmet. The prespecified comparison multiplied the target by 1 + k(1 − f), where k ranged from 0 to 2 and f was the fraction of preceding-window days at 0–7.2 °C. Each fit evaluated 4,096 scrambled Sobol parameter vectors and kept the first minimum. During search, Codex proposed changes, Claude Code implemented them and Antigravity reviewed them. Promotion required passing checks, at least two matched searches, a mean error reduction of at least 2% and statistical support. We used the same scramble for each pair and adjusted the interval for up to three looks per candidate. [Evidence 6](#note-6)

We locked the retained source before scoring transfer. We refitted each model on all development observations with seed 12000. A constant reference predicted the pooled development median (day 124). After seeing the first development comparison, we added two exploratory refits, each disabling one of the two proposed controls on heat accumulation. We resampled whole geographic cells 2,000 times with replacement (seed 12012) and report paired 95% percentile intervals. In a separate sensitivity analysis we added 2 °C to the preceding 91 days only. [Evidence 7](#note-7)

## Results

The first proposal weighted each day's heat by accumulated chilling through the preceding day and by current day length. The chilling response peaked at 5 °C and fell linearly to zero at −5 and 15 °C. The day-length response rose linearly from 10 to 14 hours. Each response had a fitted strength. Across three paired searches, this model reduced development error by 38.23% on average (98.33% interval 28.98% to 47.49%). The reviewer approved the change and the loop retained revision `3fe2c2b9`. [Evidence 8](#note-8)

The second proposal removed chilling. Its first score appeared 3.40% better than a stored score for the retained model. Repeating both fits with matched seeds changed the interpretation. Across two pairs the estimated reduction was −0.90% (98.33% interval −8.22% to 6.42%, using pooled variance). Measurement stopped while the statistical verdict remained inconclusive. The reviewer opposed replacing the retained model. The loop reached its two-iteration limit after seven research calls without human adjudication. [Evidence 9](#note-9)

On the primary transfer set, the fixed chilling adjustment increased error by 0.04 days relative to heat alone. The interval for error reduction ranged from −1.50 to 0.50 days. The constant date predicted more accurately than either model on this set. All fitted models reached their thresholds within the evaluation window. [Evidence 10](#note-10)

The retained model reduced error relative to heat alone by 4.84 days on joint transfer (1.54 to 8.94). It still predicted green-up 5.25 days early on average (signed bias interval −8.76 to −2.00). Removing chilling changed only one of 42 predictions. The estimated advantage of retaining chilling was 0.053 days (0.000 to 0.300). The simpler model had slightly lower error in each of the other two transfer sets. [Evidence 11](#note-11)

When we warmed the preceding window in the model inputs, the fixed chilling adjustment moved joint predictions 0.83 days later on average (−0.09 to 2.36). The retained model moved them 0.035 days earlier (−0.273 to 0.067). Only two of its predictions changed. These shifts describe responses of the fitted equations to altered inputs. [Evidence 12](#note-12)

### Transfer errors

Mean absolute error in days, with equal weight per site. [Cell summaries](../cells.json) · [Fitted parameters](../study.json)

| Model | New cells | Later years | Both |
|---|---:|---:|---:|
| Constant median date | 10.37 | 13.20 | 9.22 |
| Heat | 11.79 | 10.64 | 11.31 |
| Heat with fixed chilling adjustment | 11.84 | 10.94 | 11.35 |
| Heat weighted by triangular chilling | 11.06 | 10.32 | 10.54 |
| Heat weighted by day length | 6.62 | 5.94 | 6.52 |
| Heat weighted by both | 6.63 | 5.94 | 6.46 |

![Camera locations, joint predictions and paired error reductions](../transfer.png)

**Figure 1.** A shows the geographic split. B compares observed and predicted dates for joint transfer against the line of equality. C shows paired reductions in site-balanced error. Horizontal bars span the central 95% of geographic bootstrap estimates.

### Development measurements

The search used 23.04 GPU seconds in total. In a separate [timing comparison](../timing.json), identical heat searches gave identical dates. Median elapsed time after warm-up was 6.38 seconds on two CPU threads and 0.228 seconds on one RTX 3070 Ti. This comparison excludes agent time and file reads. [Analysis](#source-analysis)

| ID | Trial | Level | Arm | Pair | Seed | mae_days | Elapsed s | Status |
|---|---|---|---|---:|---:|---:|---:|---|
| E1 | baseline | — | — | — | 12000 | 10.6508 | 2.10829 | succeeded |
| E3 | 1 | 4 | ref | 0 | 1824146698 | 10.6667 | 2.09884 | succeeded |
| E4 | 1 | 4 | cand | 0 | 1824146698 | 6.84656 | 2.10702 | succeeded |
| E5 | 1 | 4 | cand | 1 | 527740782 | 6.54497 | 2.07368 | succeeded |
| E6 | 1 | 4 | ref | 1 | 527740782 | 10.8175 | 2.09186 | succeeded |
| E7 | 1 | 4 | ref | 2 | 1054515689 | 10.7725 | 2.06662 | succeeded |
| E8 | 1 | 4 | cand | 2 | 1054515689 | 6.5291 | 2.0851 | succeeded |
| E10 | 2 | 4 | ref | 0 | 1160758514 | 6.45503 | 2.10175 | succeeded |
| E11 | 2 | 4 | cand | 0 | 1160758514 | 6.61376 | 2.10948 | succeeded |
| E12 | 2 | 4 | cand | 1 | 245485126 | 6.4418 | 2.0852 | succeeded |
| E13 | 2 | 4 | ref | 1 | 245485126 | 6.48413 | 2.11606 | succeeded |

Elapsed time includes evaluation and process overhead. Pair indices start at zero. A dash denotes a missing or inapplicable field.

## Discussion

The retained and day-length refits selected the same Sobol draw. In the retained model the fitted chilling weight was 0.120 and the day-length weight was 0.898. Their magnitudes depend on the chosen response functions. The close agreement after removing chilling is more informative about its limited predictive contribution here. Day length also tracks calendar date and latitude. A comparison with a flexible calendar term on fresh locations could help distinguish these explanations. [Evidence 13](#note-13)

The search illustrates why the choice of reference matters. The simplest candidate achieved the lowest individual development error in the second iteration. Matched comparisons gave insufficient evidence to replace the incumbent. Retaining the joint model under that rule does not show that vegetation requires the modeled chilling response. [Evidence 14](#note-14)

## Limitations

The analysis reconstructs green-up using observed weather through each predicted crossing. Forecast performance remains unknown. Some sites are urban, and requiring a single well-resolved rise favors clear seasonal signals. The provisional archive may change. The fixed chilling window covers roughly October through December and omits much of winter. The retained model also accumulates chilling into spring. Neither model identifies a causal warming effect. [B2](#source-b2) [B3](#source-b3) [B4](#source-b4) [Evidence 15](#note-15)

The transfer intervals condition on one fitted parameter search. Only six geographic cells contributed to the primary comparison, and neighboring cells can share weather. Repeated search seeds measure numerical variation on the same development observations. They add no independent biological observations. Removing the chilling gate reduced the number of active parameters from five to three, which also changed how thoroughly a fixed search budget covered the parameter space. [Evidence 16](#note-16)

## Conclusion

In this sample, weighting spring heat by day length improved estimates at new locations and in later years. The additional predictive contribution of chilling was small and inconsistent across transfer sets. Broader geographic replication and observations spanning the full dormant season would help test when winter conditions matter. [Evidence 17](#note-17)

## Data and review

We thank the PhenoCam Network, participating site teams and the Daymet team. The [credit index](../CREDITS.md) links the sites and acknowledgment requirements to check before submission. The [journal](../JOURNAL.md) records the review decisions. The reviewer could not rerun a local check during the second review. The evaluator ran the synthetic checks, and a subsequent CPU and CUDA check of both archived revisions passed.

## References

<a id="source-b1"></a>**B1** Fu YH et al. (2015). Declining global warming effects on the phenology of spring leaf unfolding. Nature 526, 104–107. [DOI](https://doi.org/10.1038/nature15402).

<a id="source-b2"></a>**B2** Young AM et al. (2025). Tracking vegetation phenology across diverse biomes using Version 3.0 of the PhenoCam Dataset. Earth System Science Data 17, 6531–6556. [DOI](https://doi.org/10.5194/essd-17-6531-2025). Network and methods background.

<a id="source-b3"></a>**B3** PhenoCam Network. [Public regions and provisional transition files](https://phenocam.nau.edu/api/roilists/). Snapshot retrieved 3 December 2026. Site URLs and file hashes are recorded in the study manifest.

<a id="source-b4"></a>**B4** Thornton MM et al. (2022). Daymet daily surface weather data for North America, Version 4 R1. ORNL DAAC. [DOI](https://doi.org/10.3334/ORNLDAAC/2129). [Single-pixel service](https://daymet.ornl.gov/single-pixel-tool-guide).

## Evidence index

The archived snapshot replaces local interpreter paths with a placeholder. See [evidence.json](evidence.json).

<a id="note-1"></a>**1** · Abstract · [METHODS](#source-methods) [I1](#source-i1) [I2](#source-i2) [ANALYSIS](#source-analysis)

<a id="note-2"></a>**2** · Introduction · [B1](#source-b1) [B2](#source-b2) [B3](#source-b3) [B4](#source-b4) [I1](#source-i1)

<a id="note-3"></a>**3** · Introduction · [PROTOCOL](#source-protocol) [METHODS](#source-methods)

<a id="note-4"></a>**4** · Methods · [METHODS](#source-methods) [B2](#source-b2) [B3](#source-b3) [B4](#source-b4)

<a id="note-5"></a>**5** · Methods · [PROTOCOL](#source-protocol) [METHODS](#source-methods) [E1](#source-e1) [ANALYSIS](#source-analysis)

<a id="note-6"></a>**6** · Methods · [PROTOCOL](#source-protocol) [METHODS](#source-methods) [RUN](#source-run)

<a id="note-7"></a>**7** · Methods · [METHODS](#source-methods) [ANALYSIS](#source-analysis)

<a id="note-8"></a>**8** · Results · [E3](#source-e3) [E4](#source-e4) [E5](#source-e5) [E6](#source-e6) [E7](#source-e7) [E8](#source-e8) · [RUN](#source-run) [E1](#source-e1) [I1](#source-i1) [D1](#source-d1)

<a id="note-9"></a>**9** · Results · [E10](#source-e10) [E11](#source-e11) [E13](#source-e13) · [I1](#source-i1) [I2](#source-i2) [D2](#source-d2) [E12](#source-e12)

<a id="note-10"></a>**10** · Results · [ANALYSIS](#source-analysis) [METHODS](#source-methods)

<a id="note-11"></a>**11** · Results · [ANALYSIS](#source-analysis) [METHODS](#source-methods)

<a id="note-12"></a>**12** · Results · [RUN](#source-run) [ANALYSIS](#source-analysis) [METHODS](#source-methods)

<a id="note-13"></a>**13** · Discussion · [METHODS](#source-methods) [I1](#source-i1) [I2](#source-i2) [ANALYSIS](#source-analysis) [B1](#source-b1)

<a id="note-14"></a>**14** · Discussion · [I2](#source-i2) [D2](#source-d2) [E12](#source-e12) [ANALYSIS](#source-analysis)

<a id="note-15"></a>**15** · Limitations · [METHODS](#source-methods) [B2](#source-b2) [B3](#source-b3) [B4](#source-b4)

<a id="note-16"></a>**16** · Limitations · [RUN](#source-run) [I1](#source-i1) [I2](#source-i2) [METHODS](#source-methods) [ANALYSIS](#source-analysis)

<a id="note-17"></a>**17** · Conclusion · [D1](#source-d1) [D2](#source-d2) [METHODS](#source-methods) [ANALYSIS](#source-analysis)

### Source records

<a id="source-run"></a>**RUN** Run status and selected revision

<a id="source-protocol"></a>**PROTOCOL** Recorded protocol

<a id="source-i1"></a>**I1** Iteration 1 · ACCEPT

<a id="source-i2"></a>**I2** Iteration 2 · REJECT

<a id="source-a1"></a>**A1** codex · hypothesize · succeeded

<a id="source-a2"></a>**A2** claude · implement · succeeded

<a id="source-a3"></a>**A3** antigravity · review · succeeded

<a id="source-a4"></a>**A4** codex · hypothesize · succeeded

<a id="source-a5"></a>**A5** claude · implement · succeeded

<a id="source-a6"></a>**A6** antigravity · review · succeeded

<a id="source-a7"></a>**A7** codex · decide · succeeded

<a id="source-d1"></a>**D1** Iteration 1 · ACCEPT → ACCEPT

<a id="source-d2"></a>**D2** Iteration 2 · REJECT → REJECT

<a id="source-e1"></a>**E1** phase12-20261203-211131-a22c-baseline · 49b66631ebcc69168818632cfe1dc009499ed496

<a id="source-e2"></a>**E2** phase12-20261203-211131-a22c-it1-val-interface · 3fe2c2b94ba4f08b03780e215b2db4a4c4c79d76

<a id="source-e3"></a>**E3** phase12-20261203-211131-a22c-it1-r0-L4-p0-ref · 49b66631ebcc69168818632cfe1dc009499ed496

<a id="source-e4"></a>**E4** phase12-20261203-211131-a22c-it1-r0 · 3fe2c2b94ba4f08b03780e215b2db4a4c4c79d76

<a id="source-e5"></a>**E5** phase12-20261203-211131-a22c-it1-r0-L4-p1-cand · 3fe2c2b94ba4f08b03780e215b2db4a4c4c79d76

<a id="source-e6"></a>**E6** phase12-20261203-211131-a22c-it1-r0-L4-p1-ref · 49b66631ebcc69168818632cfe1dc009499ed496

<a id="source-e7"></a>**E7** phase12-20261203-211131-a22c-it1-r0-L4-p2-ref · 49b66631ebcc69168818632cfe1dc009499ed496

<a id="source-e8"></a>**E8** phase12-20261203-211131-a22c-it1-r0-L4-p2-cand · 3fe2c2b94ba4f08b03780e215b2db4a4c4c79d76

<a id="source-e9"></a>**E9** phase12-20261203-211131-a22c-it2-val-interface · e4f66ad9b4ad1bfd6d4bf4ce70f1ff0abf594075

<a id="source-e10"></a>**E10** phase12-20261203-211131-a22c-it2-r0-L4-p0-ref · 3fe2c2b94ba4f08b03780e215b2db4a4c4c79d76

<a id="source-e11"></a>**E11** phase12-20261203-211131-a22c-it2-r0 · e4f66ad9b4ad1bfd6d4bf4ce70f1ff0abf594075

<a id="source-e12"></a>**E12** phase12-20261203-211131-a22c-it2-r0-L4-p1-cand · e4f66ad9b4ad1bfd6d4bf4ce70f1ff0abf594075

<a id="source-e13"></a>**E13** phase12-20261203-211131-a22c-it2-r0-L4-p1-ref · 3fe2c2b94ba4f08b03780e215b2db4a4c4c79d76

<a id="source-methods"></a>**METHODS** Operator-supplied methods

<a id="source-analysis"></a>**ANALYSIS** Operator-supplied analysis outside the search loop
