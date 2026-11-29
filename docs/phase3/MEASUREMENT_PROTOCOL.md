# Phase 3 measurement protocol (M3.0, frozen 2026-11-26)

This protocol governs every measurement the hardware world model is calibrated or evaluated on. It
is implemented by `src/researchloop/hwmodel/probe.py` (probe version 3.0; 3.1 adds amendment 1) and
`src/researchloop/hwmodel/collect.py`. A change to either is a protocol change and must be recorded
here with a date.

## Tools and versions (discovered, not assumed; `docs/phase3/data/snapshot.json`)

| Item | Value on this workstation |
|---|---|
| Driver / CUDA driver API | 615.71.09 / 13.4 |
| PyTorch / CUDA runtime / cuDNN | 2.8.0+cu129 / 12.9 / 9.10.2 (env `comfyi`) |
| Nsight Systems | 2022.4.2 (Ubuntu package). Its `nsys profile` cannot find its own `QdstrmImporter`; ResearchLoop runs the importer itself (`diagnosis.finish_report`) |
| Nsight Compute | 2022.4.1, but `RmProfilingAdminOnly=1` and ResearchLoop does not run as root: **GPU counters are unavailable**. The diagnosis degrades to a roofline built from measured kernel durations. System permissions are never changed |
| GPUs | RTX A2000 Laptop 8 GB (`GPU-4a0036d6…`, PCIe gen3, **x8 trained** of x16, display attached), RTX 3070 Ti 8 GB (`GPU-50906442…`, PCIe gen3 x16, desktop session ~1.4–1.8 GiB) |
| Topology | both GPUs under one NUMA node (`NODE`); NVML P2P status `not_supported`; device-to-device copies are staged through host memory (~4 GB/s measured) |

## Rules

1. **Through the scheduler.** Every probe run is a Phase 1 experiment: GPU reservation by UUID,
   supervisor process, idempotent experiment id, NVML telemetry sampled outside the CUDA path.
2. **Idle gate.** Before submitting, collection waits until every target GPU has stayed at or below
   10% utilization for 6 s. Idle foreign processes (the ComfyUI server holding 344 MiB) are tolerated
   and recorded. Reason: on 2026-11-26 a 426 MiB render job at 94% utilization halved fp32 GEMM
   throughput on the A2000, and the scheduler's VRAM-based busy check did not see it.
3. **Warm-up.** 1 s of sustained 2048² GEMM after CUDA init (clocks leave the idle state).
4. **Sentinel.** A fixed 1024² fp32 GEMM and a 4 Mi-element add are timed at the start, at the end,
   before every micro-benchmark class and before every workload. Records carry the latest sentinel.
   A record whose sentinel GEMM is more than 1.25× slower than at calibration counts as measured
   under contention and is excluded from evaluation (counted and reported).
5. **Micro-benchmarks (calibration).** For each op class and size, R back-to-back launches between
   two CUDA events, after `torch.cuda._sleep` lets the host run ahead, so the events measure GPU
   time only. R is chosen so that one sample takes ≥ 20 ms; 5 samples, median kept, all samples
   stored. Host dispatch cost per op type is wall time per call over 2000 calls without synchronization.
   Transfer host-blocking is measured once per kind (host return time vs completion, 64 MiB).
6. **Workloads (evaluation).** Warm-up 3, then 15 repeats. Each repeat records a CUDA event, runs one
   forward pass, records an event and synchronizes (the Phase 1 benchmark's method). The dual-GPU
   workload synchronizes both devices around a wall-clock timer. Medians are reported with all samples.
   Library workspaces (cuBLAS per dtype, SDPA, batched GEMM) are allocated before the first workload,
   and peak-memory statistics are reset after a workload's tensors are built. The recorded peak
   therefore covers the workload's persistent tensors and its temporaries.
7. **Profiled timings are separate.** Nsight Systems runs use 2 warm-up + 5 repeats and a spin-kernel
   marker after the timed region. Their timings are only used to diagnose, never as measurements.
8. **No datasheet numbers.** Peak rates are the maxima of measured curves. Device names never select
   parameters.

## Amendment 1 (probe 3.1, 2026-11-27): host costs, cold pageable copies, host issue timing

Recorded before any round-2 test data was collected (see [PREREGISTRATION-2.md](PREREGISTRATION-2.md)).
The 3.0 suites are unchanged; 3.0 data stays valid.

9. **Host-cost suite (`suite: host`).** On representative tensors (not 8×8), 22 host-cost classes:
   launches as the workloads write them (`matmul` 2-D, `matmul_nd` 3-D @ 2-D, `bmm` 4-D, `ew`,
   `ew_nd`, `mul_scalar`, `cast`, `gelu`, `softmax`, `layernorm`, `sdpa`, `copy_view`, `h2d` pinned)
   and non-kernel ops (`view`, `permute`, `select`, `transpose`, `noop_to`, `event_record`, `wait_event`,
   `record_stream`, `stream_ctx`). 160 random sequences (seed 0, 2–30 ops each, drawn uniformly) are
   each timed on the host 9 times right after a synchronize, median kept. Each class's isolated cost
   is measured in a tight loop (200 calls, 5 samples, median). The model fitted on the sequences
   (non-negative least squares) is: host time = entry + Σ isolated(cᵢ) + κ·L·ln D, with L ops
   and D distinct classes. Per-op cost grows with how varied the sequence is. The purely additive
   per-class fit is stored for comparison. The cost of closing an
   event-timed region (`timer_end`) is the GPU-side gap between two event records issued back to back
   (median of 15). Reason: the 3.0 tight-loop costs on 8×8 tensors were about 1.5× too low in mixed
   sequences, and non-kernel ops were not charged (round-1 RESULTS §2).
10. **Cold pageable curves.** `h2d_pageable_cold` / `d2h_pageable_cold`: for each size, copies rotate over
    distinct host buffers (≥ 256 MiB in total, every page touched once), 3 samples of the mean per copy.
    Reason: the 3.0 curve repeated one source buffer, which stays CPU-cache resident. Streaming
    eight distinct 8 MiB buffers took 9.1 ms against 6.8 ms for one repeated buffer (3070 Ti, 2026-11-27).
11. **Host issue timing (`host_timing: true`).** After the latency samples, each workload is called
    15 more times between synchronizations of every device, and the host time of the call alone is
    recorded (median). This includes time the host is blocked (pageable copies, cross-device copies).
12. **Merging.** The host suite refines an existing profile (`hw calibrate --suite host --base`): its
    curves and host costs are added; the device curves of the base calibration are kept. The contention
    reference for round-2 data is the sentinel at the host-suite run.

## Known limits

- One workstation, two Ampere GPUs (compute capability 8.6 both). Cross-architecture transfer is
  not tested.
- The A2000 is a laptop part on a x8 link with a display attached; the 3070 Ti drives the desktop.
  Desktop activity during a run is a residual source of noise that the sentinel only partly detects.
