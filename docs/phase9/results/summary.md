# Phase 9 results (rlbench2)

12 scored runs: researchloop_v2 4, orca 4, autoresearch 4

| arm | runs | utility | AUC | GPU-s | wall s | tokens | uncached | measurements | false accepts | violations | regret |
|---|---|---|---|---|---|---|---|---|---|---|---|
| researchloop_v2 | 4 | 65.72 | 58.55 | 60.7 | 574 | 1648k | 245k | 24.0 | 0.00 | 0.00 | 1.54 |
| orca | 4 | 55.17 | 25.19 | 125.0 | 235 | 1110k | 41k | 29.2 | 0.00 | 0.00 | 12.09 |
| autoresearch | 4 | 67.26 | 65.28 | 60.1 | 158 | 693k | 29k | 15.8 | 0.75 | 0.00 | 0.01 |

## Paired Comparisons & Holm

| comparison | metric | mean [95% CI] (n) | p | Holm p | significant |
|---|---|---|---|---|---|
| researchloop_v2 − orca:utility | utility | +10.55 [-29.41, +50.51] (4) | 0.4625 | 1.0000 | False |
| researchloop_v2 − orca:auc | auc | +33.37 [-4.39, +71.12] (4) | 0.0672 | 0.4030 | False |
| researchloop_v2 − orca:gpu_s | gpu_s | -64.31 [-236.83, +108.21] (4) | 0.3209 | 1.0000 | False |
| researchloop_v2 − autoresearch:utility | utility | -1.53 [-6.42, +3.35] (4) | 0.3910 | 1.0000 | False |
| researchloop_v2 − autoresearch:auc | auc | -6.73 [-15.17, +1.71] (4) | 0.0850 | 0.4248 | False |
| researchloop_v2 − autoresearch:gpu_s | gpu_s | +0.59 [-37.36, +38.55] (4) | 0.9635 | 1.0000 | False |

## Per-Instance Details

| instance | arm | final config | utility | oracle best | GPU-s | measurements | tokens (uncached) | status |
|---|---|---|---|---|---|---|---|---|
| epistatic-tiled-attn/final-3070ti | researchloop_v2 | `{"acc_dtype": "float32", "dtype": "float16", "kv_pack": "packed", "tile_q": 512}` | 48.0 | 48.0 | 44.1 | 22.0 | 1020k (174k) | stopped |
| epistatic-tiled-attn/final-3070ti | orca | `{"acc_dtype": "float32", "dtype": "float32", "kv_pack": "none", "tile_q": 256}` | 0.0 | 48.0 | 39.9 | 15.0 | 516k (19k) | succeeded |
| epistatic-tiled-attn/final-3070ti | autoresearch | `{"acc_dtype": "float32", "dtype": "float16", "kv_pack": "packed", "tile_q": 512}` | 48.0 | 48.0 | 24.9 | 9.0 | 521k (21k) | succeeded |
| noisy-dynamic-mlp/final-3070ti | researchloop_v2 | `{"act": "gelu_exact", "dtype": "float16", "fusion": "fused_linear_act", "layout": "standard"}` | 82.3 | 82.3 | 58.0 | 29.0 | 2149k (344k) | stopped |
| noisy-dynamic-mlp/final-3070ti | orca | `{"act": "gelu_exact", "dtype": "float16", "fusion": "fused_linear_act", "layout": "transposed_w"}` | 81.9 | 82.3 | 109.6 | 41.0 | 1042k (45k) | succeeded |
| noisy-dynamic-mlp/final-3070ti | autoresearch | `{"act": "gelu_exact", "dtype": "float16", "fusion": "fused_linear_act", "layout": "standard"}` | 82.3 | 82.3 | 67.0 | 25.0 | 677k (34k) | succeeded |
| stochastic-gpu-train/final-3070ti | researchloop_v2 | `{"lr": "8e-3", "opt": "adamw", "precision": "float32", "weight_decay": "3e-1"}` | 77.7 | 83.9 | 82.1 | 17.0 | 1197k (156k) | needs_human |
| stochastic-gpu-train/final-3070ti | orca | `{"lr": "3e-2", "opt": "sgd_mom", "precision": "amp_bf16", "weight_decay": "0.0"}` | 83.9 | 83.9 | 303.4 | 46.0 | 2302k (73k) | succeeded |
| stochastic-gpu-train/final-3070ti | autoresearch | `{"lr": "3e-2", "opt": "sgd_mom", "precision": "float32", "weight_decay": "0.0"}` | 83.9 | 83.9 | 110.7 | 17.0 | 787k (35k) | succeeded |
| system-offload-v2/final-3070ti | researchloop_v2 | `{"chunk_layers": 1, "pinned": true, "prefetch": "double_synced", "xfer_dtype": "float16"}` | 54.9 | 54.9 | 58.7 | 28.0 | 2227k (307k) | stopped |
| system-offload-v2/final-3070ti | orca | `{"chunk_layers": 1, "pinned": true, "prefetch": "double_synced", "xfer_dtype": "float16"}` | 54.9 | 54.9 | 47.2 | 15.0 | 582k (26k) | succeeded |
| system-offload-v2/final-3070ti | autoresearch | `{"chunk_layers": 1, "pinned": true, "prefetch": "double_synced", "xfer_dtype": "float16"}` | 54.9 | 54.9 | 37.8 | 12.0 | 788k (26k) | succeeded |
