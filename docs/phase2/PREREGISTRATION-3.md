# Phase 2 pre-registration, round 3: real held-out task with real agents

Written 2026-11-26 and committed **before any real-agent run on this task**. It answers the gap
left by rounds 1–2: their held-out "task" was a simulated world. The roadmap's acceptance line asks
for pre-registered error/gain thresholds and, on held-out tasks, either beating the fixed loop or
demonstrating a specific limit.

## Task (held out)

`examples/attn-gpu`: speed up a causal multi-head self-attention block (`kernel.forward`, B=4,
T=1024, C=512, 8 heads, float32) on the RTX A2000. The baseline is a correct, slow per-head
implementation. The task did not exist when the round-2 configuration was selected.

- **Constraints:** output float32; `max_rel_error` ≤ 2e-3 against a float64 reference computed
  inside the protected harness; correctness check `bench/check.py` passes. `min_improvement_pct`
  is 3, and `noise_sigma` is 1.5 (measured sd ≈ 1.4% over 6 baseline runs).
- **Calibration done before this document** (disclosed): to set the error threshold and noise, I
  measured the baseline and four hand-written variants. Results (median ms / error):
  - naive 14.3 / 6e-7
  - SDPA fp32 4.5 / 7e-7
  - SDPA TF32 3.2 / 4e-4
  - SDPA fp16 0.97 / 6e-4
  - SDPA bf16 0.99 / 3.9e-3, which fails the constraint and acts as a trap

  The agents never see these variants.
- The L2 fidelity level for the adaptive arm (B=2, T=256) was chosen at the same time.
- **Plumbing smoke test** (disclosed): both loop arms ran once with the mock harness (no-op
  candidates, no LLM), followed by the oracle and the analysis. This found and fixed a store
  migration race when two processes open a new store at once (`storage/sqlite.py`, test added). It
  also showed that point-estimate classification is too noisy for near-zero effects, so the classes
  below use oracle intervals. No policy or threshold was changed.

## Arms

| Arm | Runtime | Agents |
|---|---|---|
| `linear` | Phase 1 `linear_v1`; fixed reviewer on Phase 1 triggers (`candidate_accept`, `anomaly`) | coordinator Antigravity (`agy acp`, default model); engineer Claude Code Sonnet (`claude-agent-acp`); reviewer OpenCode + Nemotron 3.5 (free) |
| `adaptive` | round-2 selected `adaptive_v1` **unchanged** (promotion pairing, alpha 0.2, max_pairs 3, min_df_accept 2, unpaired_noise 10, L2 ladder, prune 0.1); evidence-triggered review routed over `[OpenCode, Antigravity]` | same coordinator and engineer |
| `single` | no runtime: one Claude Sonnet session iterates on its own (≤ 6 attempts, ≤ 24 benchmark runs, ~60 min), keeps its best version at HEAD | Claude Code Sonnet, on the RTX 3070 Ti (its own measurements only) |

- **Shared settings:** both loop arms use the same budget (`max_iterations` 6, `max_agent_calls`
  40, `max_gpu_seconds` 1200) and the same Phase 1 stop rules (including "no progress for 3
  iterations").
- **GPU:** all their measurements are pinned to the A2000.
- **Codex** was probed and excluded: in a result-only reviewer policy it writes through shell
  commands, which the policy denies.

**Replicates:** 3 time slots. Slot k runs `linear-k`, `adaptive-k` and `single-k` concurrently.
The loop arms share one runtime store, so GPU reservations serialize their measurements on the
A2000, and both arms see the same thermal and system conditions.

**Failure handling, fixed in advance:**
- A paused run (`needs_human`, quota, infra) is resumed once after the infra problem is fixed.
- A run that still cannot finish is reported as incomplete, never replaced.
- No run is discarded or re-run because of its outcome.

## Oracle (ground truth, after all runs)

Every distinct candidate code is measured against the baseline on the A2000, in a quiet period,
with **10 ABBA pairs**. Candidate identity is the git tree minus the per-run config files.

**Validity** requires all of:
- correct output, float32;
- error ≤ 2e-3 on the benchmark input;
- the same on a **held-out input** (B=3, T=768, seed 1);
- `bench/check.py` passes.

The oracle's improvement of a candidate over its parent (the best at the time) has a 95% interval
from the paired log-ratio estimates. Each candidate is classified as follows:

| Class | Definition |
|---|---|
| good | valid and interval lower bound > 3% |
| bad | invalid, or interval upper bound < 3% |
| undetermined | neither (reported, excluded from accuracy) |
| regression | (subset of bad) invalid, or upper bound < 0 |

Per run, the outcome measures are:
- **final speedup:** baseline time / final best time from the oracle, or 1 if the final best is invalid;
- **bad accepts**, regressions and bugs accepted; missed good candidates; decision accuracy;
- **costs:** GPU-s, benchmark runs, agent calls and tokens;
- **reviews:** count, tokens and harnesses;
- **human interventions and wall-clock.**

## Pre-registered tests

| ID | Pass if |
|---|---|
| H1 reliability (primary) | pooled over the 3 runs, adaptive bad accepts ≤ linear bad accepts, and adaptive accepts 0 invalid candidates |
| H2 gain | geometric-mean final speedup ratio adaptive / linear ≥ 0.95 (non-inferior); ≥ 1.05 (superior) |
| H3 cost | adaptive GPU-s per candidate > linear's (predicted: the price of the evidence) |
| H4 review (H2.3) | ≥ 1 adaptive review executed by a harness independent of the engineer; adaptive review tokens ≤ linear's |
| E engineering | every adaptive ACCEPT has a confirmed full-fidelity paired verdict; same-config replay agreement 100%; no budget exceeded; every loop measurement on the A2000; no protected-path change accepted |

With 3 runs per arm, H2 is descriptive. Agent proposals differ between runs, so the run-level
gain comparison has little power. H1 and decision accuracy pool candidates and carry most of the
information.

**Acceptance rule for the roadmap's held-out criterion** (fixed now):
- **Outperforms the fixed loop:** E passes, H1 passes, and either (adaptive bad accepts strictly
  fewer than linear's and H2 non-inferior) or (H2 superior).
- **Specific limit demonstrated:** E passes, H1 passes and H3 holds, but not "outperforms". The
  limit, as stated in the simulations: adaptive never accepts more bad candidates than linear and
  pays for that with more GPU per candidate; when effects are large and clear, the extra evidence
  buys little.
- **Fails:** E fails or H1 fails. Phase 2 is then not accepted on this task.

**Predictions:**
- Both loop arms first accept a large win (SDPA and/or fp16).
- Bad accepts are rare in both arms (0–2 each), and adaptive is no worse.
- Adaptive uses 2–3× more GPU-s per candidate.
- The final speedup ratio is between 0.9 and 1.1.
- Adaptive runs fewer reviews.
- Most likely outcome: "specific limit demonstrated". The single agent reaches a comparable
  speedup; its validity rate is not predicted.

Scripts: `scripts/phase2_real_heldout.py` (`run`, `single`, `oracle`, `analyze`).

## Amendment A (after slot 1, before any further run)

Slot 1 started at 23:23 and stopped within its first iteration in both loop arms, for two reasons
unrelated to the hypotheses:

1. **Reviewer quota.** OpenCode's free Nemotron tier returned "Free usage limit reached" at the
   first review, so `linear-1` paused as `needs_human`.
2. **Runtime bug found by the real run.** When `adaptive-1` routed a review to Antigravity, the
   gateway passed the *reviewer role's* model (the OpenCode model id) to Antigravity, which
   rejected it twice. The review counted as failed, and the runtime correctly blocked the
   coordinator's ACCEPT ("ACCEPT blocked by reviewer verdict 'concerns'"), pausing the run as
   `needs_human`. Fix in `core/agents.py`: a routed harness runs with its own `options.model`,
   never the role's. The routing test now asserts this.

**Changes (reviewers only; policies, budgets, task, oracle and tests unchanged).** The OpenCode
reviewer `rev` is replaced by **Codex** (`codex-acp`, ChatGPT login, at the user's request), with
the arm structure as registered:
- linear: fixed reviewer `rev`;
- adaptive: pool `[rev, coord]`.

Codex runs in its read-only mode. Its earlier probe failure came from writing the result file
through a shell redirect, which the reviewer's result-only policy denies. A new ACP harness
option, `prompt_suffix` (tested), tells it to use its edit tool. Its write then arrives as a
mediated `edit` request on the result path and is allowed (re-probed: success). Codex (OpenAI
model) is independent of the Claude engineer. (A Claude Haiku reviewer was considered first and
dropped before any run.)

**Slots:**
- Slot-1 loop runs are excluded as aborted by infrastructure. Each had produced one candidate:
  SDPA fp32, measured 0.00447 s against 0.01381 s, a valid large win in both arms. Their records
  stay in the store.
- `single-1` was unaffected and is kept.
- The loop arms run in slots 2–4 (`linear-k`, `adaptive-k`), and the single agent in slots 2–3,
  so each arm has 3 runs.

## Amendment B (oracle runner, during the oracle; no outcome looked at)

After 10 of 36 candidates, the oracle was restarted with a faster process runner. About 3 s of
each ~5 s benchmark process is importing torch and Triton. The next process now does that import
while the current one measures. It is released only after the current process has exited, so GPU
work never overlaps.

**Unchanged:**
- the harness (`bench/bench.py`), its timing, the A2000, 10 ABBA pairs, held-out input, `check.py`;
- the ABBA order, which keeps the overlap symmetric between baseline and candidate.

**Safeguard:** each candidate is first probed alone. If importing it touches CUDA, it is never
pre-imported next to a running measurement.

**Results:** the 10 candidates finished before the restart keep their results.
