# Predict spring canopy green-up

Only edit and commit `model.py` in the assigned worktree. Propose an interpretable
ecological mechanism and state what would count against it. The target is the date when
camera greenness reaches 25% of its seasonal rise. This is a retrospective reconstruction
using observed weather. A fitted association alone cannot establish a physiological cause.

Implement `margin(x, u)` with deterministic vectorized PyTorch operations on CPU and CUDA.

* `x` is float32 [N, 272, 3]. Columns are daily mean temperature (°C), day length
  (hours) and precipitation (mm). Days 0–90 are prior-year Daymet days 275–365.
  The remaining 181 days start on January 1. Daymet omits day 366 in leap years.
* `u` is float32 [P, 6] in the unit cube. Map the columns you need to documented
  parameter ranges. Return finite margins [P, N, 181] on the input device.
  The first nonnegative day is the prediction (1–181). No crossing scores as day 182.
* Each margin may depend only on that observation's weather through that day and that
  parameter vector. No lookahead, mixing rows, fitting inside the model, file access,
  external data, mutable state or randomness. Avoid large intermediate tensors.
* The frozen evaluator fits 4,096 scrambled Sobol parameter vectors by site-balanced
  mean absolute error. Each validation fold holds out an entire set of two-degree cells
  and later years. Scores average errors within sites and then across sites. Search
  reuses validation. Paired seeds assess sensitivity to the parameter search.
* The initial model accumulates heat from January 1. A separate fixed comparator
  already scales its target with the fraction of prior days at 0–7.2 °C. Explore a
  distinct hypothesis or refine the representation with a clear rationale.
* Use only the synthetic CPU check with the supplied interpreter and `-B bench/check.py`.
  The runtime owns all data, fitting, GPU scheduling and evaluation. Leave everything
  outside the assigned worktree alone. Return empty tunable_params and English reports.
