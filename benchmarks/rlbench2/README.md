# rlbench-2: High-Confounding Real GPU Benchmark Suite (Phase 9)

`rlbench-2` complements [rlbench-1](../rlbench1/README.md) by moving out of the small-space / high-SNR
regime where a single-shot greedy loop (`autoresearch`, `orca`) solves every task trivially.

Every task freezes `bench/` and `contract.yaml`, uses `rlbench-contract-1`, and evaluates on real GPUs.

| task | configs | category | objective | confounding mechanisms |
|---|---:|---|---|---|
| `noisy-dynamic-mlp` | 36 | kernel | min `seconds_per_step` (`max_rel_error <= 2.5e-3`) | Dynamic batch sizes cause ~3–4% run-to-run variance; near-tied decoys (`gelu_tanh`, `transposed_w`) trap single-shot greedy keeps; `bfloat16` & `silu_approx` fail quality |
| `epistatic-tiled-attn` | 32 | architecture | min `seconds_per_step` (`rel_fro_error <= 0.015`) | 3-way epistatic interaction (`kv_pack="packed"` only helps with `float16` + mid `tile_q`); scale-dependent `acc_dtype="float16"` passes small fidelity (`seq=256`) and fails full (`seq=4096`) |
| `stochastic-gpu-train` | 36 | architecture | min `val_loss` (`train_seconds <= 4.0`) | Genuine stochastic train/val subset + minibatch variance (~2–4%), strong `opt × lr × weight_decay` interactions, and short-horizon small-fidelity bias (`steps=25` vs `250`); unsolvable by reading `kernel.py` |
| `system-offload-v2` | 24 | system | min `seconds_per_step` (`max_rel_error <= 5e-3`) | Production requires back-to-back `forward()` accuracy (`double_unsync` passes fast `bench.py` but corrupts back-to-back outputs; `double_synced` fixes the race; `chunk_layers=2` interacts with `pinned` & `prefetch`) |
