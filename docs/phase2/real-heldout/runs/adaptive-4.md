# ResearchLoop report: `attn-adaptive-4-20261127-022717-3dc7`

- **Status:** stopped (state STOP)
- **Stop reason:** max_iterations reached (6)
- **Goal:** Reduce seconds_per_step of kernel.forward (a causal multi-head self-attention block) on the GPU, keeping the output float32 with max_rel_error <= 2e-3 against the float64 reference.
- **Objective:** minimize `seconds_per_step` (min improvement 3.0%)
- **Baseline commit:** `4b6fa44332d8dfe20d9ec445c30c88f16a748ee6` → seconds_per_step = 0.0136409
- **Best commit:** `bafb0c3343b83bd3ab7b4c72c28b3b97bfebe9a1` (iteration 5) → seconds_per_step = 0.000859216
- **Budget used:** 22 agent calls, GPU 99.4s, cost $0.0000 (+22 calls with cost **unavailable**)
- **Created:** 2026-11-27 02:27:17
- **Config hash:** `e767d4ac210b2776`

## Environment (frozen at baseline)

- NVIDIA RTX A2000 Laptop GPU `GPU-4a0036d6-e688-1855-305d-d79937ae735c` (8192 MiB)
- NVIDIA GeForce RTX 3070 Ti `GPU-50906442-4da9-44a7-4825-4f4f88288a00` (8192 MiB)

## Iterations

| # | hypothesis | params | commit | experiment | seconds_per_step | Δ vs best | decision | note |
|---|---|---|---|---|---|---|---|---|
| 1 | h-batched-sdpa-fp32 | {} | `65c08e5ea9` | attn-adaptive-4-20261127-022717-3dc7-it1-r0 (succeeded) | 0.00446243 | +67.26% | ACCEPT | Candidate 65c08e5ea9da87ab4b8826a06a057905b2a452d0 (h-batched-sdpa-fp32) reduces seconds_per_step from 0.01364086 s to 0 |
| 2 | h-fp16-tensorcore-sdpa | {} | `707a6536a3` | attn-adaptive-4-20261127-022717-3dc7-it2-r0 (succeeded) | 0.000972352 | +78.27% | ACCEPT | Candidate 707a6536a395bd781ab81e62b3fd1e891aa6fdee (h-fp16-tensorcore-sdpa) reduces seconds_per_step from 0.00446243 s ( |
| 3 | h-fused-triton-outproj-fp32 | {} | `e090863f12` | attn-adaptive-4-20261127-022717-3dc7-it3-r0 (succeeded) | 0.00089344 | +7.66% | ACCEPT | human: human (user): accept by the declared contract (constraints + oracle held-out validity); the reviewer's objection  |
| 4 | h-sm86-fp16acc-projections | {} | `f15bbe0cf5` | attn-adaptive-4-20261127-022717-3dc7-it4-r0 (succeeded) | 0.000910336 | -1.83% | REJECT | Candidate f15bbe0cf51555c6aad6de7178152f5faf208cf9 (h-sm86-fp16acc-projections) regresses seconds_per_step relative to b |
| 5 | h-fused-qkv-fp16acc-gemm | {} | `bafb0c3343` | attn-adaptive-4-20261127-022717-3dc7-it5-r0 (succeeded) | 0.000859216 | +3.53% | ACCEPT | human: human (user's standing rule): accept by the declared contract; the objection (an added test file beyond the hypot |
| 6 | h-sm86-causal-flashattn-layout | {} | `1a56111892` | attn-adaptive-4-20261127-022717-3dc7-it6-r0 (succeeded) | 0.00083704 | +2.69% | REVISE | Candidate 1a5611189293b17284bfe91bb67f6bbf0d226338 (h-sm86-causal-flashattn-layout) cannot be accepted because it misses |

## Decisions (proposed → final)

- `attn-adaptive-4-20261127-022717-3dc7-it1`: ACCEPT → **ACCEPT**
- `attn-adaptive-4-20261127-022717-3dc7-it2`: ACCEPT → **ACCEPT**
- `attn-adaptive-4-20261127-022717-3dc7-it3`: ACCEPT → **NEEDS_HUMAN** — override: ACCEPT blocked by reviewer verdict 'concerns'
- `attn-adaptive-4-20261127-022717-3dc7-it3`: ACCEPT → **ACCEPT**
- `attn-adaptive-4-20261127-022717-3dc7-it4`: REJECT → **REJECT**
- `attn-adaptive-4-20261127-022717-3dc7-it5`: ACCEPT → **NEEDS_HUMAN** — override: ACCEPT blocked by reviewer verdict 'reject'
- `attn-adaptive-4-20261127-022717-3dc7-it5`: ACCEPT → **ACCEPT**
- `attn-adaptive-4-20261127-022717-3dc7-it6`: REVISE → **REVISE**

## Evidence (Phase 2)

Policy `adaptive_v1`. Low fidelity never leads to ACCEPT; the frozen evaluator judges full-fidelity results.

| # | terminal | low-fidelity Δ | full pairs | paired Δ (CI) | verdict | experiments (reused) | GPU s | review | note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | promote | L2 +65.72% | 3 | +67.26% [+67.16, +67.36] | accept | 8 (0) | 19.8 | coord (anomaly, promotion) | sequential test verdict 'accept' after 3 pairs |
| 2 | promote | L2 +58.99% | 1 | +78.27% [+78.10, +78.44] | accept | 4 (0) | 9.4 | rev (anomaly, conflict, promotion) | sequential test verdict 'accept' after 1 pairs |
| 3 | promote | L2 +14.42% | 1 | +7.66% [+7.49, +7.84] | accept | 4 (0) | 11.9 | rev (promotion) | sequential test verdict 'accept' after 1 pairs |
| 4 | promote | L2 -0.77% | 1 | -1.83% [-2.01, -1.66] | futile | 4 (0) | 15.5 | - | sequential test verdict 'futile' after 1 pairs |
| 5 | promote | - | 1 | +3.53% [+3.36, +3.71] | accept | 2 (0) | 7.2 | rev (promotion) | audit; sequential test verdict 'accept' after 1 pairs |
| 6 | promote | - | 1 | +2.69% [+2.51, +2.86] | futile | 2 (0) | 7.7 | - | sequential test verdict 'futile' after 1 pairs |

- Evidence experiments: 24 (0 reused from identical earlier measurements); GPU seconds attributed: 71.6; fidelity audits: 1.
- Decision traces: `researchloop evidence traces` / `researchloop evidence replay`.

## Evidence

Each experiment's spec, result, stdout/stderr and metrics are under the state directory:
`researchloop experiment inspect <experiment_id>`.
