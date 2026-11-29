"""PROTECTED benchmark harness (the runtime rejects candidates that modify bench/).

Reads params from $RL_PARAMS_FILE, imports the candidate from the cwd (the worktree), and
writes metrics to $RL_METRICS_FILE. Timing: warmup + repeats with time.perf_counter.
"""

import json
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.getcwd())
import kernel  # noqa: E402  (candidate under test)

params = json.load(open(os.environ["RL_PARAMS_FILE"])) if os.environ.get("RL_PARAMS_FILE") else {}
n = int(params.get("n", 200_000))
warmup, repeats = int(params.get("warmup", 1)), int(params.get("repeats", 5))
rng = random.Random(int(params.get("seed", 0)))
xs = [rng.random() for _ in range(n)]
ref = sum(x * x for x in xs)

out = None
for _ in range(warmup):
    kernel.sum_squares(xs)
samples = []
for _ in range(repeats):
    t0 = time.perf_counter()
    out = kernel.sum_squares(xs)
    samples.append(time.perf_counter() - t0)

err = abs(out - ref) / abs(ref)
metrics = {
    "seconds_per_step": statistics.median(samples),
    "seconds_per_step_samples": samples,
    "max_rel_error": err,
    "correctness_passed": err < 1e-9,
    "n": n,
}
with open(os.environ["RL_METRICS_FILE"], "w") as f:
    json.dump(metrics, f)
print(json.dumps(metrics))
