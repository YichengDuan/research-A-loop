# ResearchLoop report: `attn-adaptive-2-20261126-233153-5115`

- **Status:** stopped (state STOP)
- **Stop reason:** max_iterations reached (6)
- **Goal:** Reduce seconds_per_step of kernel.forward (a causal multi-head self-attention block) on the GPU, keeping the output float32 with max_rel_error <= 2e-3 against the float64 reference.
- **Objective:** minimize `seconds_per_step` (min improvement 3.0%)
- **Baseline commit:** `1fa8398c8d6a246fb5a49f778b959539e84dacb2` → seconds_per_step = 0.0139013
- **Best commit:** `4d881a6a7e841acdf831a3c080b88754b4d507ae` (iteration 5) → seconds_per_step = 0.000918528
- **Budget used:** 21 agent calls, GPU 77.9s, cost $0.0000 (+21 calls with cost **unavailable**)
- **Created:** 2026-11-26 23:31:53
- **Config hash:** `161b84a8491715c9`

## Environment (frozen at baseline)

- NVIDIA RTX A2000 Laptop GPU `GPU-4a0036d6-e688-1855-305d-d79937ae735c` (8192 MiB)
- NVIDIA GeForce RTX 3070 Ti `GPU-50906442-4da9-44a7-4825-4f4f88288a00` (8192 MiB)

## Iterations

| # | hypothesis | params | commit | experiment | seconds_per_step | Δ vs best | decision | note |
|---|---|---|---|---|---|---|---|---|
| 1 | h-batched-sdpa-fp32 | {} | `f737aa32dc` | attn-adaptive-2-20261126-233153-5115-it1-r0 (succeeded) | 0.0044835 | +67.16% | ACCEPT | Candidate commit f737aa32dc59c1bf79235a7a8ed0a2704c4ba582 (h-batched-sdpa-fp32) reduces seconds_per_step from 0.0139013s |
| 2 | h-full-block-fp16-flash-sdpa | {} | `0cd4ba69fa` | attn-adaptive-2-20261126-233153-5115-it2-r0 (succeeded) | 0.000971104 | +78.29% | ACCEPT | Candidate commit 0cd4ba69faad2b9a7b60cdc8b9eff8a967abc543 (h-full-block-fp16-flash-sdpa) reduces seconds_per_step from 0 |
| 3 | h-fused-triton-cast-gemms | {} | `6a20ed90a1` | attn-adaptive-2-20261126-233153-5115-it3-r0 (succeeded) | 0.000954768 | +1.74% | REJECT | Candidate commit 6a20ed90a195c47afa0c6a209cd00d5d968308fe (h-fused-triton-cast-gemms) passes all constraints (correctnes |
| 4 | h-fp16-accum-cublas-gemm | {} | `c7a2d6bb7e` | attn-adaptive-2-20261126-233153-5115-it4-r0 (succeeded) | 0.000965472 | +0.65% | REJECT | Candidate commit c7a2d6bb7e86f8983b86b2dd6262f13ceab57ade (h-fp16-accum-cublas-gemm) passes all constraints (correctness |
| 5 | h-cublas-fp32out-fused-incast | {} | `4d881a6a7e` | attn-adaptive-2-20261126-233153-5115-it5-r0 (succeeded) | 0.000918528 | +5.48% | ACCEPT | Candidate commit 4d881a6a7e841acdf831a3c080b88754b4d507ae (h-cublas-fp32out-fused-incast) reduces median seconds_per_ste |
| 6 | h-causal-sdpa-sm86-opt | {} | `` | - | None | - | REJECT | runtime: engineer task failed: ACP error: session/prompt: Internal error: You've hit your 5-hour limit · resets 1:30am ( |

## Decisions (proposed → final)

- `attn-adaptive-2-20261126-233153-5115-it1`: ACCEPT → **ACCEPT**
- `attn-adaptive-2-20261126-233153-5115-it2`: ACCEPT → **ACCEPT**
- `attn-adaptive-2-20261126-233153-5115-it3`: REJECT → **REJECT**
- `attn-adaptive-2-20261126-233153-5115-it4`: REJECT → **REJECT**
- `attn-adaptive-2-20261126-233153-5115-it5`: ACCEPT → **ACCEPT**
- `attn-adaptive-2-20261126-233153-5115-it6`: REJECT → **REJECT** — override: runtime: engineer task failed: ACP error: session/prompt: Internal error: You've hit your 5-hour limit · resets 1:30am (America/New_York)

## Evidence (Phase 2)

Policy `adaptive_v1`. Low fidelity never leads to ACCEPT; the frozen evaluator judges full-fidelity results.

| # | terminal | low-fidelity Δ | full pairs | paired Δ (CI) | verdict | experiments (reused) | GPU s | review | note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | promote | L2 +65.93% | 3 | +67.16% [+67.07, +67.25] | accept | 8 (0) | 19.9 | rev (anomaly, promotion) | sequential test verdict 'accept' after 3 pairs |
| 2 | promote | L2 +59.00% | 1 | +78.29% [+78.14, +78.44] | accept | 4 (0) | 9.4 | rev (anomaly, conflict, promotion) | sequential test verdict 'accept' after 1 pairs |
| 3 | promote | L2 -0.72% | 1 | +1.74% [+1.58, +1.89] | futile | 4 (0) | 15.0 | - | audit; sequential test verdict 'futile' after 1 pairs |
| 4 | promote | L2 -7.21% | 1 | +0.65% [+0.50, +0.80] | futile | 4 (1) | 9.4 | - | sequential test verdict 'futile' after 1 pairs |
| 5 | promote | - | 1 | +5.48% [+5.33, +5.63] | accept | 2 (0) | 5.2 | coord (high_risk, promotion) | sequential test verdict 'accept' after 1 pairs |

- Evidence experiments: 22 (1 reused from identical earlier measurements); GPU seconds attributed: 58.8; fidelity audits: 1.
- Decision traces: `researchloop evidence traces` / `researchloop evidence replay`.

## Evidence

Each experiment's spec, result, stdout/stderr and metrics are under the state directory:
`researchloop experiment inspect <experiment_id>`.
