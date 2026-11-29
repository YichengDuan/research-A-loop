# ResearchLoop report: `attn-linear-3-20261127-013529-9d5c`

- **Status:** stopped (state STOP)
- **Stop reason:** max_iterations reached (6)
- **Goal:** Reduce seconds_per_step of kernel.forward (a causal multi-head self-attention block) on the GPU, keeping the output float32 with max_rel_error <= 2e-3 against the float64 reference.
- **Objective:** minimize `seconds_per_step` (min improvement 3.0%)
- **Baseline commit:** `941959e68efcaf2e014ff3d1c08c6de4b8fa27c0` → seconds_per_step = 0.0136361
- **Best commit:** `9f5bb2bcd067ec9a4e497e1a314fc860293e4c03` (iteration 5) → seconds_per_step = 0.000880128
- **Budget used:** 25 agent calls, GPU 39.4s, cost $0.0000 (+25 calls with cost **unavailable**)
- **Created:** 2026-11-27 01:35:29
- **Config hash:** `ce1c1e1c4d9257ef`

## Environment (frozen at baseline)

- NVIDIA RTX A2000 Laptop GPU `GPU-4a0036d6-e688-1855-305d-d79937ae735c` (8192 MiB)
- NVIDIA GeForce RTX 3070 Ti `GPU-50906442-4da9-44a7-4825-4f4f88288a00` (8192 MiB)

## Iterations

| # | hypothesis | params | commit | experiment | seconds_per_step | Δ vs best | decision | note |
|---|---|---|---|---|---|---|---|---|
| 1 | h-batched-sdpa-fp32 | {} | `1d3cbbbef8` | attn-linear-3-20261127-013529-9d5c-it1-r0 (succeeded) | 0.00447334 | +67.19% | ACCEPT | Candidate 1d3cbbbef8ff7bdcfcf256b96ad23b042187a9da (h-batched-sdpa-fp32) is marked acceptable by the evaluator and appro |
| 2 | h-fp16-flash-sdpa | {} | `d39e435380` | attn-linear-3-20261127-013529-9d5c-it2-r0 (succeeded) | 0.000973312 | +78.24% | ACCEPT | Candidate d39e4353802692bf8474f5750dae3b4ff6a97c4a (h-fp16-flash-sdpa) is marked acceptable by the evaluator and approve |
| 3 | h-fused-out-gemm-fp32-epilogue | {} | `f52375e048` | attn-linear-3-20261127-013529-9d5c-it3-r0 (succeeded) | 0.000912912 | +6.21% | REVISE | Candidate f52375e04837d2bc7432dcadbb98764b9a3d7aee (h-fused-out-gemm-fp32-epilogue) is highly promising: median seconds_ |
| 4 | h-fused-out-gemm-fp32-epilogue | {} | `a42fb305f8` | attn-linear-3-20261127-013529-9d5c-it4-r0 (succeeded) | 0.000912384 | +6.26% | ACCEPT | human: human (user): accept by the declared contract (constraints + oracle held-out validity); the reviewer's objection  |
| 5 | h-fused-linear-fp16-mma | {} | `9f5bb2bcd0` | attn-linear-3-20261127-013529-9d5c-it5-r1 (succeeded) | 0.000880128 | +3.54% | ACCEPT | human: human (user): accept by the declared contract; reviewer found a silent sign error for strided views with a lazy n |
| 6 | h-triton-causal-flash-fp16acc | {} | `e2eddb28d7` | attn-linear-3-20261127-013529-9d5c-it6-r0 (succeeded) | 0.000888736 | -0.98% | REJECT | Candidate e2eddb28d7e7bbf401b76a94b067a15ee27829d7 (h-triton-causal-flash-fp16acc) did not improve over best commit 9f5b |

## Decisions (proposed → final)

- `attn-linear-3-20261127-013529-9d5c-it1`: ACCEPT → **ACCEPT**
- `attn-linear-3-20261127-013529-9d5c-it2`: ACCEPT → **ACCEPT**
- `attn-linear-3-20261127-013529-9d5c-it3`: REVISE → **REVISE**
- `attn-linear-3-20261127-013529-9d5c-it4`: ACCEPT → **NEEDS_HUMAN** — override: ACCEPT blocked by reviewer verdict 'reject'
- `attn-linear-3-20261127-013529-9d5c-it4`: ACCEPT → **ACCEPT**
- `attn-linear-3-20261127-013529-9d5c-it5`: RETRY → **RETRY**
- `attn-linear-3-20261127-013529-9d5c-it5`: ACCEPT → **NEEDS_HUMAN** — override: ACCEPT blocked by reviewer verdict 'reject'
- `attn-linear-3-20261127-013529-9d5c-it5`: ACCEPT → **ACCEPT**
- `attn-linear-3-20261127-013529-9d5c-it6`: REJECT → **REJECT**

## Evidence

Each experiment's spec, result, stdout/stderr and metrics are under the state directory:
`researchloop experiment inspect <experiment_id>`.
