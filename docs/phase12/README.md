# Phase 12 · Demonstrating geographic and temporal holdouts with canopy data

> **Workflow demonstration.** The joint holdout covers six geographic cells. The example illustrates how to evaluate predictions and cannot establish a biological mechanism.
>
> [English](../use-cases/README.md#predict-spring-green-up) · [简体中文](../use-cases/README_ZH.md#冷量能解释森林返青吗)

[Results and figure](RESULTS.md) · [Run journal](JOURNAL.md) · [English writing sample](paper/manuscript.md) · [Data credits](CREDITS.md)

This observational pilot tests whether winter information improves predictions beyond
spring heat accumulation. It cannot identify a causal effect of warming. We use observed
daily weather through each predicted crossing, so this exercise measures retrospective
reconstruction accuracy. Operational forecasting would need weather forecasts.

## Protocol fixed before agent search

* **Observations.** Use the [public PhenoCam roster](https://phenocam.nau.edu/api/roilists/)
  and provisional one-day transition files, restricted to 2000–2023. These files change.
  The [v3 data paper](https://essd.copernicus.org/articles/17/6531/2025/) describes the
  network. The login-gated versioned download and the public snapshot can differ.
  Select DB regions starting before 2021 with transition links, 35–50° N and 65–100° W.
  Exclude Harvard, inspected during format discovery. DB describes the camera region.
  Some sites are urban. Do not infer species-level budburst.
* **Target.** Use the rising 25% transition of daily mean green chromatic coordinate.
  Require a date in days 1–181 inside its reported bounds with width at most 21 days.
  Keep one qualifying event per region-year, dropping ambiguous multiples. Take the
  median across available regions at each site-year. This favors clear seasonal signals.
* **Weather.** At the site pixel use [Daymet V4](https://doi.org/10.3334/ORNLDAAC/2129)
  daily mean of minimum and maximum temperature, precipitation and day length.
  Require complete prior days 275–365 and current days 1–181. Daymet omits December 31
  in leap years. All days are indexed by calendar day of year.
* **Partition.** Hash two-degree latitude/longitude cells with a fixed salt. Reserve
  one residue out of five for geographic transfer. Independently reserve 2021–2023.
  Development uses 502 site-years. The three disjoint tests cover reserved cells through
  2020 (194), later years in development cells (160), and both shifts (42). Adjacent
  cells can share weather. Temporal transfer need not imply a previously observed site.
  Store tests separately. Enforce the embargo by protocol and input selection, without
  claiming process isolation. Never use test scores to select or revise this campaign.
* **Selection.** Fit on years through 2017 outside each validation fold. Predict 2018–2020
  inside that fold. Pool predictions across five folds, average absolute error within
  each site, then average sites equally. The runner tries 4,096 scrambled Sobol vectors
  per fit and picks the first minimum. A missing crossing predicts day 182. Two hypotheses
  may change only the daily response model. Require at least two paired search seeds,
  a 2% mean improvement, the runtime statistical gate and independent review for promotion.
  Seed variation measures numerical search stability. It does not give biological replication.
* **Final comparison.** Lock the retained source before reading test outcomes. Refit each
  model on all development rows at seed 12000 with the same search budget. Primary contrast
  is fixed chill versus heat alone on joint transfer. Report the selected model separately.
  The chill model increases required heat as the fraction of prior days between 0 and 7.2 °C
  falls. This autumn to early winter window is a limited proxy for dormancy. Include the
  development median date as a simple reference. Report site-balanced MAE, signed bias
  and paired differences with descriptive 95% percentile intervals from 2,000 resamples
  of whole geographic cells (seed 12012). Only six cells contribute to joint transfer.
  As a sensitivity check add 2 °C to prior-window temperatures with spring weather held
  fixed. Report modeled date shifts separately from observed errors.
* **Compute.** Compare identical heat-model searches on two CPU threads and one GPU.
  Exclude one warm-up per device, alternate order and compare median elapsed time across
  three runs. Check paired predictions. Timings exclude file reading and agent calls.

## Reproduce

Use Python 3.11+, uv, Git and a separate CUDA PyTorch interpreter. Set TORCH_PYTHON and
GPU_UUID locally. The live loop uses Codex ACP for hypotheses, Claude Code for implementation
and a separate Antigravity session for review. Sign in to all three before dispatch.

```bash
root=$(mktemp -d "$HOME/rlbench12.XXXXXX")
python3 examples/phenology/bench/prepare.py "$root"
uv run python scripts/phase12_init.py "$root" --python "$TORCH_PYTHON" --gpu "$GPU_UUID"
cfg="$root/repo/researchloop.yaml"
uv run researchloop doctor -c "$cfg"
uv run researchloop run -c "$cfg"
```

Follow a live run from another terminal with the same root and configuration.

```bash
uv run researchloop journal -c "$cfg" --watch -o "$root/JOURNAL.md"
uv run researchloop report -c "$cfg" -o "$root/report.md"
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$TORCH_PYTHON" examples/phenology/bench/timing.py "$root/data/dev.json"
```

Keep the raw cache and manifest. Fresh downloads can change eligibility, dates and counts.
A reviewer should check timing, independence across sites, model interpretation and evidence
before promotion. Preserve unresolved concerns and the original pause in the journal.

## Secondary comparison added after the first development results

The first candidate jointly gates heat accumulation with chilling and day length.
Before opening any transfer results, add two exploratory refits of that exact revision.
Set column 3 of its unit input to zero to remove chilling, or column 4 to zero to remove
day length (zero-based indexing). Refit with the same seed and budget. Compare the joint
model with day length alone using paired cell resampling. These contrasts can distinguish
predictive contributions conditional on the fitted family and search budget. They cannot
identify a physiological mechanism. They have no role in agent selection.

## Lock and evaluate

After the run stops, export its retained Git source. For this particular first revision
only, append `--first-gates` to the lock command to reproduce the two exploratory refits.
A new autonomous run may implement completely different parameters. Verify the source
before importing it. Keep the lock under version control before evaluating transfer.

```bash
uv run python scripts/phase12_lock.py "$root" "$root/lock"
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$TORCH_PYTHON" -B examples/phenology/bench/final.py "$root" "$root/lock" "$root/transfer"
```

The evaluator checks the processed data and model hashes, saves fits, then reads the
transfer outcomes. It refuses to overwrite the output directory. To reproduce the
archived comparison on matching processed inputs, use the archived lock directory
instead. Run `python scripts/phase12_figure.py "$root" transfer.png` with Matplotlib and
NumPy for the figure from this campaign, which includes the day-length ablation.


## Drafting from a completed study

The optional `analysis` object in a study JSON file supplies results obtained outside the
search database. It appears as a separate `ANALYSIS` source in the paper evidence.
Use the archived [study file](study.json) only with this exact run. For a new campaign,
supply its own methods, references and verified transfer results. Inspect the preview
for private text before asking Antigravity to write. A live export takes a fresh snapshot
and uses ACP quota. See the [writing setup](../phase11/README.md#draft-from-recorded-evidence)
for the optional SCI-Skills guide.

```bash
uv run researchloop paper -c "$cfg" --study "$root/study.json" --prepare-only -o "$root/preview"
uv run researchloop paper -c "$cfg" --study "$root/study.json" -o "$root/paper"
```
