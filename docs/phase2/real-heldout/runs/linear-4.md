# ResearchLoop report: `attn-linear-4-20261127-022712-ad53`

- **Status:** stopped (state STOP)
- **Stop reason:** no significant progress for 3 iterations
- **Goal:** Reduce seconds_per_step of kernel.forward (a causal multi-head self-attention block) on the GPU, keeping the output float32 with max_rel_error <= 2e-3 against the float64 reference.
- **Objective:** minimize `seconds_per_step` (min improvement 3.0%)
- **Baseline commit:** `f4b43ae2f222b6ec81d5b72f817da4bccc9784be` → seconds_per_step = 0.0136428
- **Best commit:** `93cd502cb87bcf20357d0dc7fb248e2dbdd5a447` (iteration 2) → seconds_per_step = 0.000970752
- **Budget used:** 20 agent calls, GPU 30.7s, cost $0.0000 (+20 calls with cost **unavailable**)
- **Created:** 2026-11-27 02:27:12
- **Config hash:** `37c35ce5bccd74fa`

## Environment (frozen at baseline)

- NVIDIA RTX A2000 Laptop GPU `GPU-4a0036d6-e688-1855-305d-d79937ae735c` (8192 MiB)
- NVIDIA GeForce RTX 3070 Ti `GPU-50906442-4da9-44a7-4825-4f4f88288a00` (8192 MiB)

## Iterations

| # | hypothesis | params | commit | experiment | seconds_per_step | Δ vs best | decision | note |
|---|---|---|---|---|---|---|---|---|
| 1 | h-batched-sdpa-fp32 | {} | `dd18cdec1c` | attn-linear-4-20261127-022712-ad53-it1-r0 (succeeded) | 0.00448101 | +67.15% | ACCEPT | Candidate dd18cdec1cd1a1abb094470c3a02e65a50a25376 (h-batched-sdpa-fp32) is marked acceptable by the evaluator and appro |
| 2 | h-fp16-flash-sdpa | {} | `93cd502cb8` | attn-linear-4-20261127-022712-ad53-it2-r0 (succeeded) | 0.000970752 | +78.34% | ACCEPT | Candidate 93cd502cb87bcf20357d0dc7fb248e2dbdd5a447 (h-fp16-flash-sdpa) is marked acceptable by the evaluator and approve |
| 3 | h-triton-fused-cast-gemms | {} | `4e745d5dd9` | attn-linear-4-20261127-022712-ad53-it3-r0 (succeeded) | 0.000922624 | +4.96% | REVISE | Candidate 4e745d5dd9f4b8abe5d9c2cad96a6c80140a1760 (h-triton-fused-cast-gemms) is promising and passes all evaluator met |
| 4 | h-triton-fused-cast-gemms | {} | `01ebadef1c` | attn-linear-4-20261127-022712-ad53-it4-r0 (succeeded) | 0.000921952 | +5.03% | REVISE | Candidate 01ebadef1ceb14948e8861eb67037949f2fa5d12 (h-triton-fused-cast-gemms) passes all evaluator metrics and constrai |
| 5 | h-triton-fused-cast-gemms | {} | `b21be300d4` | attn-linear-4-20261127-022712-ad53-it5-r0 (succeeded) | 0.000918 | +5.43% | REVISE | Candidate b21be300d45388d947111eb4356f2040db582d3a (h-triton-fused-cast-gemms) is marked acceptable by the evaluator and |

## Decisions (proposed → final)

- `attn-linear-4-20261127-022712-ad53-it1`: ACCEPT → **ACCEPT**
- `attn-linear-4-20261127-022712-ad53-it2`: ACCEPT → **ACCEPT**
- `attn-linear-4-20261127-022712-ad53-it3`: REVISE → **REVISE**
- `attn-linear-4-20261127-022712-ad53-it4`: REVISE → **REVISE**
- `attn-linear-4-20261127-022712-ad53-it5`: REVISE → **REVISE**

## Evidence

Each experiment's spec, result, stdout/stderr and metrics are under the state directory:
`researchloop experiment inspect <experiment_id>`.
