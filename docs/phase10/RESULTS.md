# Phase 10 · Evidence and budget pilot

> **Workflow demonstration.** Each setting ran once per task. Several settings changed together, so the example cannot isolate the effect of early stopping.
>
> [English](../use-cases/README.md#stop-a-search) · [简体中文](../use-cases/README_ZH.md#什么时候该停止搜索)

See the [protocol](PROTOCOL.md), [configuration and design](../ADR-0009-evidence-efficiency.md),
[scored records](pilot.json) and [CPU example](../../examples/toy-cpu/researchloop-acp.yaml).

## Main comparison

Across two tasks the optimized policy kept both final scores while cutting combined elapsed
time from **449.55 to 282.21 seconds (37.2%)** and GPU time from **128.88 to 106.21 seconds
(17.6%)**. The training baseline paused for review. The comparison ends there.

| Task | Policy | Wall s | GPU s | First accept GPU s | Calls | Uncached tokens | Utility | AUC | End |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Attention | Baseline | 150.15 | 39.98 | 22.65 | 5 | 84,456 | 47.96 | 43.93 | Iteration cap |
| Attention | Optimized | 122.92 | 35.25 | 18.32 | 4 | 31,754 | 47.96 | 44.70 | Patience |
| Training | Baseline | 299.40 | 88.90 | 47.50 | 10 | 92,632 | 77.74 | 66.55 | Human review |
| Training | Optimized | 159.29 | 70.96 | 38.01 | 4 | 31,434 | 77.74 | 68.78 | Patience |

Each cell used the same RTX 3070 Ti and Codex ACP bridge (2.12.1), a four-iteration ceiling,
read-only roles and a fresh task repository. Both baselines ran before the optimized cells.
The baseline reproduces the effective Phase 9 policy on ACP with no shared research memory.
The optimized arm uses the main settings in ADR 0009, including patience two and a floor
of two own pairs. Both use the corrected final-message parser. Reviewer turns are independent
sessions on the same underlying agent family.

For similar parameter searches, start with coordinator continuation and a two-pair minimum.
Use patience two when later proposals are expensive and check what it would have cut from
your own history. Skip the first screen only when small runs are costly. All policy changes
remain opt-in. The strong-effect shortcut and exploration prompt below were separate tests.

Utility is from the archived Phase 9 full-fidelity measurements on the same task and device.
AUC averages the accepted utility over the contract's GPU budget, carrying the last accepted
value forward after stopping. GPU seconds include the initial baseline. Wall time ends when
the driver returns, including a return for human review. No human waiting time is imputed.
Token counts use the bridge's prompt response fields. Here input plus output excludes cache
reads. Dollar costs were unavailable.

* Both policies accepted the same first proposal in each task. Attention used packed KV, a
  512-row tile, FP16 inputs and FP32 accumulation, matching the best archived score. Training
  used FP32 AdamW, learning rate 0.008 and weight decay 0.3. Its score trails the archived
  best of 83.87. The archive flagged zero false accepts and zero constraint violations.
* The first acceptance arrived only slightly earlier in elapsed time (71.0 to 70.9 seconds
  and 97.1 to 92.1 seconds). Most of the elapsed savings came later. Both optimized runs
  stopped after two rejections. The training baseline retried iteration two, then paused on
  a proposed acceptance with reviewer concerns at iteration three. We left the gate intact.
* All four requested coordinator continuations succeeded. Calls fell from 15 to 8. Uncached
  input plus output fell from 177,088 to 63,188 tokens (64.3%). Including cached reads the
  totals were 1,111,744 and 562,644. Session reuse, prompt caching, proposals and call counts
  all varied. The data cannot assign the savings to a single change.
* Neither optimized run triggered statistical follow-up or directed grace. Their behavior
  under interruption, limits and review is covered by [offline tests](../../tests/test_phase10.py).
  The absence of a human pause here provides no live evidence for the follow-up mechanism.

## Separate first-iteration check

With the strong-effect shortcut enabled, both first proposals matched the optimized runs.
Both reached the shortcut after **two** full pairs instead of three, passed constraints and
received independent approval. This check stopped after one iteration by design.

| Task | First GPU s, optimized → shortcut | First wall s, optimized → shortcut | Utility |
|---|---:|---:|---:|
| Attention | 18.32 → 13.09 | 70.9 → 55.4 | 47.96 |
| Training | 38.01 → 28.13 | 92.1 → 85.6 | 77.74 |

First wall times use database timestamps from run creation to the acceptance decision.
Total wall times use the driver's monotonic clock starting just after creation. They can
differ by hundredths of a second even when the first decision ends the run. Both effects
were large. These two cases say little about near ties or false acceptance rates under noise.

## Separate exploration check

We enabled only `research.diversify_before_stop` on top of the optimized arm. Both coordinators
received the suggestion on iteration three, verified from stored requests. Each had accepted
its first proposal and rejected its second. Neither received oracle information.

| Task with hint | Wall s | GPU s | Calls | Uncached tokens | Utility | AUC | End |
|---|---:|---:|---:|---:|---:|---:|---|
| Attention | 112.67 | 35.71 | 4 | 28,107 | 47.96 | 44.60 | Patience |
| Training | 244.29 | 88.73 | 8 | 79,394 | 83.87 | 73.00 | Iteration cap |

Attention repeated the same proposal sequence as the optimized arm, ending with a 256-row
tile. Its shorter elapsed time came with essentially unchanged GPU use and no score gain.

Training switched jointly to momentum SGD, learning rate 0.03 and zero weight decay in FP32.
Two full pairs and a fresh reviewer supported acceptance. The archived score rose from
77.735 to **83.871**, within 0.002 points of the archived best. The acceptance reset patience.
A fourth proposal changed weight decay and was rejected. Compared with the optimized arm,
the gain cost **85.00 more wall seconds**, 17.77 more GPU seconds and four more calls.

This option looks useful when a run keeps changing one parameter in a coupled search space
and the extra time is affordable. It remains experimental. We designed it after seeing the
main runs, and proposals can differ even with identical prompts. Across all eight cells,
every accepted candidate passed the recorded constraints and review. The archive flagged
no false acceptance. Only the training baseline required human input.

## What the earlier data suggested

The [timings](timings.json) cover six Phase 8 and four Phase 9 runs. Truncating after two
non-improving iterations would remove 5.3% and 38.8% of aggregate wall time respectively,
without losing an observed acceptance. One iteration would have cut off a successful Phase 8
branch. This retrospective calculation holds earlier decisions fixed, omits shutdown costs
and uses plain patience. The live pilot additionally allows one directed follow-up.

The historical audit also found that the RSI merge filtered the requested strong-effect
override and routing trigger list. See the [Phase 9 correction](../phase9/RESULTS.md).
The old driver now checks that declared overrides survive configuration construction.

## Deviations and limits

An initial attention baseline exposed a bridge integration error. Progress text and final JSON
were concatenated, causing a failed call and a retry. We stopped that setup run after 77.1 wall
seconds, 25.4 GPU seconds and two calls, retained it separately, fixed parsing and repeated from
a fresh directory. Two setup attempts for the optimized configuration stopped before dispatch
because optional YAML sections were absent. Configuration construction now has offline tests
for every arm on all four tasks. No completed comparison cell was discarded.

One run per cell, known tasks, an archived oracle, a fixed order and several simultaneous
changes limit interpretation. GPU noise and different proposals can change both results and
cost. CPU examples, offline tests and a separate cross-harness check also ran on this machine
during parts of the pilot. The study cannot establish general superiority or isolate the
effect of session reuse. The next comparison
should randomize order, repeat across seeds and devices, and vary one switch at a time.

## Integration checks

The offline suite passed 277 tests, with eight Python multiprocessing warnings. The 13
Trace Viewer tests, real GPU scheduling test, 15 task contracts and 38 local Phase 8 file
hashes passed. The live CPU example completed three iterations with two coordinator resumes.

In a separate CPU handoff test, Antigravity proposed a change but the DeepSeek ACP profile
reported insufficient balance at implementation. A fresh run with Codex coordinating and
Antigravity implementing passed the handoff test. Neither run contributes to the GPU tables.
The live Orca integration test was outside this ACP pilot.

## Reproduction

The historical patience replay needs only Python and the checked-in timings.

```bash
python3 scripts/phase10_patience.py
```

The live cross-harness check also consumes quota. To repeat the successful pairing, run

```bash
RL_REAL_HARNESS=1 RL_COORD_CMD=codex-acp RL_ENG_CMD='agy acp' \
  uv run pytest -q tests/test_real_harness.py
```

Live cells consume ACP quota and GPU time. Set `RL_BENCH_PYTHON` to a Python interpreter with
PyTorch and CUDA. Install and sign in to `codex-acp`. Use a fresh root for repetitions. The driver
refuses to reuse an existing cell directory. A run that pauses for a human writes its result
and exits nonzero. Retain that outcome in the comparison.

```bash
root=$(mktemp -d "$HOME/rlbench10-comparison.XXXXXX")
for arm in baseline optimized strong-first diverse; do
  for task in epistatic-tiled-attn stochastic-gpu-train; do
    uv run python scripts/phase10_pilot.py "$task" "$arm" --root "$root" ||
      test -s "$root/rtx3070ti/$task/$arm/result.json" || exit 1
  done
done
uv run python scripts/phase10_score.py "$root/rtx3070ti" > pilot-local.json
```

Scoring requires the matching `oracle-s1-<task>.json` files under
`~/rlbench9/rlbench2/rtx3070ti/`. The [Phase 9 instructions](../phase9/RESULTS.md) describe
how to collect a new oracle. Recollection can change scores. Only aggregate timing, settings,
decisions, metrics and usage are published. Raw sessions and state databases remain local.
