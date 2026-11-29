# ResearchLoop report: `attn-linear-2-20261126-233148-81ce`

- **Status:** stopped (state STOP)
- **Stop reason:** max_iterations reached (6)
- **Goal:** Reduce seconds_per_step of kernel.forward (a causal multi-head self-attention block) on the GPU, keeping the output float32 with max_rel_error <= 2e-3 against the float64 reference.
- **Objective:** minimize `seconds_per_step` (min improvement 3.0%)
- **Baseline commit:** `8236b1605716abea4321df9d0080968be67e0bb9` → seconds_per_step = 0.0138267
- **Best commit:** `f1ef7c86466d041497575ad0345e69157262676c` (iteration 5) → seconds_per_step = 0.000918624
- **Budget used:** 22 agent calls, GPU 28.7s, cost $0.0000 (+22 calls with cost **unavailable**)
- **Created:** 2026-11-26 23:31:48
- **Config hash:** `cefed930d293786c`

## Environment (frozen at baseline)

- NVIDIA RTX A2000 Laptop GPU `GPU-4a0036d6-e688-1855-305d-d79937ae735c` (8192 MiB)
- NVIDIA GeForce RTX 3070 Ti `GPU-50906442-4da9-44a7-4825-4f4f88288a00` (8192 MiB)

## Iterations

| # | hypothesis | params | commit | experiment | seconds_per_step | Δ vs best | decision | note |
|---|---|---|---|---|---|---|---|---|
| 1 | h-batched-sdpa-fp32 | {} | `f6a52b3247` | attn-linear-2-20261126-233148-81ce-it1-r0 (succeeded) | 0.0044713 | +67.66% | ACCEPT | Candidate f6a52b3247f537790574304b20887f6eda5eb947 replaces the per-head Python loop and explicit causal mask/attention- |
| 2 | h-fp16-tensorcore-sdpa | {} | `44e045b48a` | attn-linear-2-20261126-233148-81ce-it2-r0 (succeeded) | 0.000972688 | +78.25% | ACCEPT | human: human: accept by the declared contract (constraints + held-out validity); fp16 overflow on unbounded input magnit |
| 3 | h-fp16-accum-gemm | {} | `5df594e236` | attn-linear-2-20261126-233148-81ce-it3-r0 (succeeded) | 0.000963584 | +0.94% | REJECT | Candidate 5df594e236bb55aac5fea88bb427e78493de1490 (h-fp16-accum-gemm, enabling cuBLAS FP16 accumulation on the QKV proj |
| 4 | h-triton-fused-cast-gemms | {} | `96bee3efd1` | attn-linear-2-20261126-233148-81ce-it4-r0 (succeeded) | 0.000921088 | +5.30% | REVISE | Candidate 96bee3efd1a8cfbc9b1ce868c1af4c0e3e16aac0 (h-triton-fused-cast-gemms) is strongly promising on measured metrics |
| 5 | h-triton-fused-cast-gemms | {} | `f1ef7c8646` | attn-linear-2-20261126-233148-81ce-it5-r0 (succeeded) | 0.000918624 | +5.56% | ACCEPT | Candidate f1ef7c86466d041497575ad0345e69157262676c (h-triton-fused-cast-gemms revision) passes all constraints and clear |
| 6 | h-fuse-qkv-cast-and-out-layout | {} | `` | - | None | - | REJECT | runtime: engineer task failed: ACP error: session/prompt: Internal error: You've hit your 5-hour limit · resets 1:30am ( |

## Decisions (proposed → final)

- `attn-linear-2-20261126-233148-81ce-it1`: ACCEPT → **ACCEPT**
- `attn-linear-2-20261126-233148-81ce-it2`: ACCEPT → **NEEDS_HUMAN** — override: ACCEPT blocked by reviewer verdict 'concerns'
- `attn-linear-2-20261126-233148-81ce-it2`: ACCEPT → **ACCEPT**
- `attn-linear-2-20261126-233148-81ce-it3`: REJECT → **REJECT**
- `attn-linear-2-20261126-233148-81ce-it4`: REVISE → **REVISE**
- `attn-linear-2-20261126-233148-81ce-it5`: ACCEPT → **ACCEPT**
- `attn-linear-2-20261126-233148-81ce-it6`: REJECT → **REJECT** — override: runtime: engineer task failed: ACP error: session/prompt: Internal error: You've hit your 5-hour limit · resets 1:30am (America/New_York)

## Evidence

Each experiment's spec, result, stdout/stderr and metrics are under the state directory:
`researchloop experiment inspect <experiment_id>`.
