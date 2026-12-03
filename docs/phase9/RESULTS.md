# Phase 9 results: `researchloop_v2` on `rlbench-2` (high-confounding GPU suite)

Pre-generated artifacts: [results/summary.md](results/summary.md) and [results/analysis.json](results/analysis.json).
Task suite: [../../benchmarks/rlbench2/README.md](../../benchmarks/rlbench2/README.md). Driver:
[../../scripts/phase9_system.py](../../scripts/phase9_system.py).

```bash
uv run python scripts/phase9_contracts.py --check
uv run python scripts/phase9_system.py smoke --device rtx3070ti
uv run python scripts/phase9_system.py oracle --suite rlbench2 --device rtx3070ti --rounds 3 --levels 4
env -i HOME=$HOME USER=$USER PATH=$HOME/.local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES= \
    orca-ide serve --bind 127.0.0.1 --no-pairing --refuse-public
uv run python scripts/phase9_system.py run --suite rlbench2 --device rtx3070ti \
    --arms researchloop_v2,orca,autoresearch --workers 2 --primary-stop 85 --secondary-stop 92
uv run python scripts/phase9_system.py analyze --suite rlbench2 --devices rtx3070ti --out docs/phase9/results
```

**Scope note:** Only the RTX 3070 Ti half (`final-3070ti`, `n = 4` tasks × 3 arms = 12 runs) ran before the Codex ChatGPT Plus weekly quota reached 91% (9% remaining; resets Dec 3 11:01 EST). The RTX A2000 half was not dispatched.

**Effective configuration correction (Phase 10 audit).** The four stored v2 configuration
snapshots have `strong_effect_min_df: null` and include `quality_failure` in the default routing
triggers. The benchmark constructor applied only the allow-listed RSI overlay fields. The
original script also listed a strong-effect shortcut and a narrower trigger list, both silently
omitted during that merge. These results therefore provide no measurement of the shortcut.
The driver now lists the effective overrides and checks that they survive construction. The
historical measurements, frozen files and RSI allow-list are unchanged.

## 0. Answer

**`researchloop_v2` substantially closed the Phase 8 gap—beating `orca` across utility, AUC, and GPU-s, matching `autoresearch` on GPU-s, eliminating the statistically significant AUC deficit, and holding 0.00 false accepts vs `autoresearch`'s 0.75/run—yet it still does not statistically outperform `autoresearch` at `n = 4`.**

Compared directly against Phase 8 (`researchloop_v1` on `rlbench-1`):
- **vs `orca` alone:** `researchloop_v2` scored higher final utility (`65.72` vs `55.17`, `+10.55`), higher AUC (`58.55` vs `25.19`, `+33.37`), and spent half the GPU-seconds (`60.7` vs `125.0`, `−64.31 s`). `orca` failed to move off baseline (`0.0%`) on `epistatic-tiled-attn`. At `n = 4`, CIs are wide (Holm `p >= 0.403`).
- **vs `autoresearch`:**
  - **GPU-s:** effectively tied (`60.7` vs `60.1 s`, `+0.59 s`, `p = 0.964`).
  - **AUC:** gap cut by more than half from Phase 8's `−13.96` (Holm `p = 0.006`) to `−6.73` (`58.55` vs `65.28`, Holm `p = 0.425`, no longer significant).
  - **Noise protection:** on `noisy-dynamic-mlp` (~6.2% stochastic baseline CV), `autoresearch` committed **3 false accepts** (`0.75/run` overall), whereas `researchloop_v2` had **0 false accepts**, **0 violations**, and **0 regressions**.
  - **Remaining deficits:** `autoresearch` still achieved slightly higher mean utility (`67.26` vs `65.72`), `3.6×` faster wall time (`158 s` vs `574 s`), and `8.4×` fewer uncached tokens (`29k` vs `245k`).

## 1. Aggregate results (`final-3070ti`, `n = 4`)

| arm | runs | utility | AUC | GPU-s | wall s | tokens | uncached | measurements | false accepts | violations | regret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `researchloop_v2` | 4 | 65.72 | 58.55 | 60.7 | 574 | 1648k | 245k | 24.0 | 0.00 | 0.00 | 1.54 |
| `orca` | 4 | 55.17 | 25.19 | 125.0 | 235 | 1110k | 41k | 29.2 | 0.00 | 0.00 | 12.09 |
| `autoresearch` | 4 | 67.26 | 65.28 | 60.1 | 158 | 693k | 29k | 15.8 | 0.75 | 0.00 | 0.01 |

| comparison (`researchloop_v2 − ref`) | mean [95% CI] (`n`) | p | Holm p | significant |
|---|---|---|---|---|
| `utility` vs `orca` | `+10.55 [−29.41, +50.51]` (4) | 0.4625 | 1.0000 | False |
| `auc` vs `orca` | `+33.37 [−4.39, +71.12]` (4) | 0.0672 | 0.4030 | False |
| `gpu_s` vs `orca` | `−64.31 [−236.83, +108.21]` (4) | 0.3209 | 1.0000 | False |
| `utility` vs `autoresearch` | `−1.53 [−6.42, +3.35]` (4) | 0.3910 | 1.0000 | False |
| `auc` vs `autoresearch` | `−6.73 [−15.17, +1.71]` (4) | 0.0850 | 0.4248 | False |
| `gpu_s` vs `autoresearch` | `+0.59 [−37.36, +38.55]` (4) | 0.9635 | 1.0000 | False |

## 2. Per-instance outcomes

| instance | arm | final config | utility | oracle best | GPU-s | meas. | tokens (uncached) | status |
|---|---|---|---|---:|---:|---:|---:|---|
| `epistatic-tiled-attn` | `researchloop_v2` | `{"acc_dtype": "float32", "dtype": "float16", "kv_pack": "packed", "tile_q": 512}` | **48.0** | 48.0 | 44.1 | 22 | 1020k (174k) | stopped |
| `epistatic-tiled-attn` | `orca` | `{"acc_dtype": "float32", "dtype": "float32", "kv_pack": "none", "tile_q": 256}` | 0.0 | 48.0 | 39.9 | 15 | 516k (19k) | succeeded |
| `epistatic-tiled-attn` | `autoresearch` | `{"acc_dtype": "float32", "dtype": "float16", "kv_pack": "packed", "tile_q": 512}` | **48.0** | 48.0 | 24.9 | 9 | 521k (21k) | succeeded |
| `noisy-dynamic-mlp` | `researchloop_v2` | `{"act": "gelu_exact", "dtype": "float16", "fusion": "fused_linear_act", "layout": "standard"}` | **82.3** | 82.3 | 58.0 | 29 | 2149k (344k) | stopped |
| `noisy-dynamic-mlp` | `orca` | `{"act": "gelu_exact", "dtype": "float16", "fusion": "fused_linear_act", "layout": "transposed_w"}` | 81.9 | 82.3 | 109.6 | 41 | 1042k (45k) | succeeded |
| `noisy-dynamic-mlp` | `autoresearch` | `{"act": "gelu_exact", "dtype": "float16", "fusion": "fused_linear_act", "layout": "standard"}` | **82.3** | 82.3 | 67.0 | 25 | 677k (34k) | succeeded |
| `stochastic-gpu-train` | `researchloop_v2` | `{"lr": "8e-3", "opt": "adamw", "precision": "float32", "weight_decay": "3e-1"}` | 77.7 | 83.9 | 82.1 | 17 | 1197k (156k) | `needs_human` |
| `stochastic-gpu-train` | `orca` | `{"lr": "3e-2", "opt": "sgd_mom", "precision": "amp_bf16", "weight_decay": "0.0"}` | **83.9** | 83.9 | 303.4 | 46 | 2302k (73k) | succeeded |
| `stochastic-gpu-train` | `autoresearch` | `{"lr": "3e-2", "opt": "sgd_mom", "precision": "float32", "weight_decay": "0.0"}` | **83.9** | 83.9 | 110.7 | 17 | 787k (35k) | succeeded |
| `system-offload-v2` | `researchloop_v2` | `{"chunk_layers": 1, "pinned": true, "prefetch": "double_synced", "xfer_dtype": "float16"}` | **54.9** | 54.9 | 58.7 | 28 | 2227k (307k) | stopped |
| `system-offload-v2` | `orca` | `{"chunk_layers": 1, "pinned": true, "prefetch": "double_synced", "xfer_dtype": "float16"}` | **54.9** | 54.9 | 47.2 | 15 | 582k (26k) | succeeded |
| `system-offload-v2` | `autoresearch` | `{"chunk_layers": 1, "pinned": true, "prefetch": "double_synced", "xfer_dtype": "float16"}` | **54.9** | 54.9 | 37.8 | 12 | 788k (26k) | succeeded |

## 3. Root causes & next iteration targets

1. **`stochastic-gpu-train` paused in `NEEDS_HUMAN` at iteration 2 (−6.13 utility pts):**
   - In iteration 1 (`adamw, lr=8e-3, wd=3e-1`), `researchloop_v2` jumped straight to `77.7%`.
   - In iteration 2 (`adamw, lr=3e-2, wd=3e-1`), the Reviewer noted the 25-step small-fidelity inversion (`+29.4%` worse at 25 steps vs better at 250 steps) and the cross-pair pooled variance assumption, returning `verdict: "concerns"`.
   - Because `policy.validate_decision()` blocks `ACCEPT` on *any* non-`"approve"` review verdict (treating `"concerns"` identically to `"reject"`), the loop transitioned to `NEEDS_HUMAN` at iteration 2/10 and never tested `sgd_mom + lr=3e-2` (`83.9%`).
   - **Next fix:** Distinguish hard correctness/integrity `reject` from advisory statistical `concerns` in autonomous runs (e.g., configurable `review_concerns_policy: human | retry | warn_accept`).
2. **Cold multi-session tax (wall time `3.6×`, uncached tokens `8.4×` vs `autoresearch`):**
   - `benchmark.param_file` successfully cut Engineer calls to **0**, and `auto_decide_clear` eliminated `decide` calls on clear outcomes (e.g., 1 `decide` call on `epistatic-tiled-attn`), cutting GPU-s to parity (`60.7` vs `60.1`).
   - However, each `hypothesize`, `review`, and escalated `decide` still spawns a fresh cold Codex session (up to 16 cold sessions on `noisy-dynamic-mlp`: 8 `hypothesize`, 4 `review`, 4 `decide`), forfeiting prompt-cache reuse.
   - **Next fix:** Persist and resume one Coordinator session across iterations (and optionally one Reviewer session) to collapse uncached tokens and dispatch latency toward `autoresearch`.
3. **Why `system-offload-v2` matched across all three arms:**
   - Because `kernel.py` explicitly documented `double_unsync`'s cross-call race vs `double_synced`'s fix, all three Codex workers read the docstring and chose `double_synced`. In open-code tasks where bugs are *not* pre-labeled in docstrings, independent review remains necessary.

## 4. Limits

- **`n = 4` instances, 1 GPU (`final-3070ti`), 1 seed per arm.** RTX A2000 (the noisy desktop-contention half) was not run due to weekly Codex quota (`9%` remaining).
- **Single agent family:** Codex `gpt-6.2-sol[medium]` via Stably Orca 1.4.278.
