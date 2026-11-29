# ResearchLoop report: `attn-adaptive-3-20261127-013534-29c4`

- **Status:** stopped (state STOP)
- **Stop reason:** max_iterations reached (6)
- **Goal:** Reduce seconds_per_step of kernel.forward (a causal multi-head self-attention block) on the GPU, keeping the output float32 with max_rel_error <= 2e-3 against the float64 reference.
- **Objective:** minimize `seconds_per_step` (min improvement 3.0%)
- **Baseline commit:** `d727abe8283d326c64cd179b32e5d1d497f921ea` → seconds_per_step = 0.01364
- **Best commit:** `92653b5b80700362bda9eb320dacd45f6c2347d7` (iteration 5) → seconds_per_step = 0.00086784
- **Budget used:** 22 agent calls, GPU 79.2s, cost $0.0000 (+22 calls with cost **unavailable**)
- **Created:** 2026-11-27 01:35:34
- **Config hash:** `62cbd8dca4d4752c`

## Environment (frozen at baseline)

- NVIDIA RTX A2000 Laptop GPU `GPU-4a0036d6-e688-1855-305d-d79937ae735c` (8192 MiB)
- NVIDIA GeForce RTX 3070 Ti `GPU-50906442-4da9-44a7-4825-4f4f88288a00` (8192 MiB)

## Iterations

| # | hypothesis | params | commit | experiment | seconds_per_step | Δ vs best | decision | note |
|---|---|---|---|---|---|---|---|---|
| 1 | h-batched-fp32-sdpa | {} | `c7416c75d0` | attn-adaptive-3-20261127-013534-29c4-it1-r0 (succeeded) | 0.00448358 | +67.17% | ACCEPT | The candidate (c7416c75d01954f479ce5a5ce500b1e074b69282, h-batched-fp32-sdpa) passes all constraints and delivers a larg |
| 2 | h-fp16-mixed-precision-sdpa | {} | `9745ea6fc2` | attn-adaptive-3-20261127-013534-29c4-it2-r0 (succeeded) | 0.000974352 | +78.24% | ACCEPT | Candidate 9745ea6fc2a3df33898ccb08126f19df27cb71b1 (h-fp16-mixed-precision-sdpa) passes all constraints and delivers a l |
| 3 | h-triton-fused-mixed-gemms | {} | `71e281b7ff` | attn-adaptive-3-20261127-013534-29c4-it3-r0 (succeeded) | 0.00089344 | +8.01% | ACCEPT | Candidate 71e281b7ff3c03e6810a795b2e5958bec14407c4 (h-triton-fused-mixed-gemms) passes all constraints and delivers a st |
| 4 | h-fp16-accum-triton-gemm | {} | `ed7f35b20d` | attn-adaptive-3-20261127-013534-29c4-it4-r0 (succeeded) | 0.000905728 | -1.04% | REJECT | Candidate ed7f35b20d4d726dbefa5b4c7f08f110cfac9744 (h-fp16-accum-triton-gemm) satisfies all correctness, dtype, accuracy |
| 5 | h-triton-causal-flash-attn | {} | `92653b5b80` | attn-adaptive-3-20261127-013534-29c4-it5-r0 (succeeded) | 0.00086784 | +3.30% | ACCEPT | human: human (user): accept by the declared contract (constraints + oracle held-out validity); the reviewer's objection  |
| 6 | h-sm86-fp16-accum-triton | {} | `ff2390a7a6` | attn-adaptive-3-20261127-013534-29c4-it6-r0 (succeeded) | 0.000875008 | -0.65% | REJECT | Candidate ff2390a7a6bc8ee699b8ec3f4700c8acfe31b810 (h-sm86-fp16-accum-triton) passes all constraints (correctness_passed |

## Decisions (proposed → final)

- `attn-adaptive-3-20261127-013534-29c4-it1`: ACCEPT → **ACCEPT**
- `attn-adaptive-3-20261127-013534-29c4-it2`: ACCEPT → **ACCEPT**
- `attn-adaptive-3-20261127-013534-29c4-it3`: ACCEPT → **ACCEPT**
- `attn-adaptive-3-20261127-013534-29c4-it4`: REJECT → **REJECT**
- `attn-adaptive-3-20261127-013534-29c4-it5`: ACCEPT → **NEEDS_HUMAN** — override: ACCEPT blocked by reviewer verdict 'reject'
- `attn-adaptive-3-20261127-013534-29c4-it5`: ACCEPT → **ACCEPT**
- `attn-adaptive-3-20261127-013534-29c4-it6`: REJECT → **REJECT**

## Evidence (Phase 2)

Policy `adaptive_v1`. Low fidelity never leads to ACCEPT; the frozen evaluator judges full-fidelity results.

| # | terminal | low-fidelity Δ | full pairs | paired Δ (CI) | verdict | experiments (reused) | GPU s | review | note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | promote | L2 +65.82% | 3 | +67.17% [+67.07, +67.27] | accept | 8 (0) | 18.3 | rev (anomaly, promotion) | audit; sequential test verdict 'accept' after 3 pairs |
| 2 | promote | L2 +59.14% | 1 | +78.24% [+78.06, +78.42] | accept | 4 (0) | 9.3 | coord (anomaly, conflict, promotion) | sequential test verdict 'accept' after 1 pairs |
| 3 | promote | L2 +1.32% | 1 | +8.01% [+7.83, +8.19] | accept | 4 (0) | 10.4 | coord (promotion) | audit; sequential test verdict 'accept' after 1 pairs |
| 4 | promote | L2 -4.21% | 1 | -1.04% [-1.22, -0.86] | futile | 4 (0) | 11.5 | - | audit; sequential test verdict 'futile' after 1 pairs |
| 5 | promote | - | 1 | +3.30% [+3.12, +3.48] | accept | 2 (0) | 6.3 | rev (conflict, promotion) | sequential test verdict 'accept' after 1 pairs |
| 6 | promote | - | 1 | -0.65% [-0.83, -0.47] | futile | 2 (0) | 6.2 | - | sequential test verdict 'futile' after 1 pairs |

- Evidence experiments: 24 (0 reused from identical earlier measurements); GPU seconds attributed: 62.0; fidelity audits: 3.
- Decision traces: `researchloop evidence traces` / `researchloop evidence replay`.

## Evidence

Each experiment's spec, result, stdout/stderr and metrics are under the state directory:
`researchloop experiment inspect <experiment_id>`.
