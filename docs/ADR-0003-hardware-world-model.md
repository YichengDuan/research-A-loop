# ADR-0003: Phase 3 hardware world model

Status: accepted (2026-11-26); amended 2026-11-27 (hwm-3.1, decisions 11–15). Builds on ADR-0001 and ADR-0002 without changing them. Roadmap:
[docs/roadmap/03_phase3_hardware_world_model.md](roadmap/03_phase3_hardware_world_model.md). Baseline:
[phase3/M3.0-baseline.md](phase3/M3.0-baseline.md). Protocol:
[phase3/MEASUREMENT_PROTOCOL.md](phase3/MEASUREMENT_PROTOCOL.md). Pre-registration:
[phase3/PREREGISTRATION.md](phase3/PREREGISTRATION.md). Results: [phase3/RESULTS.md](phase3/RESULTS.md).

## Context

Phase 2 chooses which evidence to acquire, but its only model of how a candidate behaves at full
fidelity is a per-run regression from low-fidelity screens, with an identity prior ("a screen's
effect transfers"). The real Phase 2 GPU run showed how that fails: fp16 looked like +2% on a 1024³
screen and was +35% at 4096³. Phase 3 asks whether a calibrated, cross-layer performance model can
predict such effects, with honest uncertainty, before GPU time is spent, and whether profiling can be
chosen as an action instead of run blindly.

## Decisions

1. **A separate, optional plugin (`researchloop.hwmodel`).** It implements the roadmap contract
   `observe / predict / diagnose / calibrate` (`HardwareModel`) and the suggested schemas
   (`HardwareSnapshot`, `ExecutionGraph`, `ProfileObservation`, `Intervention`, `Prediction`,
   `CalibrationRecord`). The Phase 1 loop is untouched. Phase 2 gets one optional evidence source
   (decision 8). The runtime never imports torch; the probe runs in the project's own torch env as an
   ordinary experiment.

2. **Measured capability only.** A `DeviceProfile` holds efficiency curves measured by the probe's
   micro suite: GEMM/BMM/SDPA per dtype (FLOPs → s), elementwise/cast/copy/softmax/layernorm (bytes →
   s), H2D/D2H pinned and pageable, device-to-device per GPU pair, host dispatch cost per op type,
   minimum kernel time, and whether each transfer kind blocks the issuing host thread. Curves are
   interpolated log-log. Small sizes keep their measured fixed cost, and large sizes extrapolate the
   last rate. Datasheet peaks and device names are never used.

3. **Resource-constrained schedule in program order.** A workload is a DAG of kernels, transfers,
   host work and synchronizations in host issue order, mirroring the eager PyTorch code op for op.
   The simulation charges the host each launch's dispatch cost. A node starts when it has been
   issued, its stream predecessor and explicit dependencies are done, and its resources (`gpuN.sm`,
   `gpuN.h2d`, `gpuN.d2h`, both links for a staged device-to-device copy, `host.cpu`) are free.
   Host-blocking nodes hold the host thread. Overlap is therefore never assumed: it happens only
   where streams, dependencies, resources and host blocking allow it. A node's time is the roofline of
   its compute curve and the copy curve: `t = max(T_c(F), T_m(B))`. Documented simplifications:
   kernels on one GPU never overlap each other, allocation is in issue order without backfilling.

4. **Residual, intervals, out-of-distribution.** `T̂ = T_schedule · exp(g(φ))`, where g is a Bayesian
   linear regression (Normal-Inverse-Gamma prior centred on zero) over 8 schedule-derived features
   (log time, host-issue share, transfer share, memory-bound share, kernel count, multi-device, fp32
   share). The predictive t distribution gives multiplicative intervals. A leave-one-out correction
   inflates the scale until the training points reach nominal coverage. Effect (ratio) intervals get
   their own inflation from same-family training pairs. A query whose leverage exceeds twice the
   training maximum, or whose features fall outside the training range by more than 25%, is flagged
   OOD and its interval doubled. An OOD prediction may never prune a candidate.

5. **VRAM from tensor lifetimes.** Every node declares its allocation and which outputs it releases.
   Peak = max over issue order of persistent + live bytes, rounded to the caching allocator's 512 B.
   A per-device linear calibration absorbs library effects, and its largest residual becomes the
   safety margin. OOM risk = upper bound > free memory at start.

6. **Counterfactuals are parameter deltas.** An `Intervention` changes workload parameters (dtype,
   TF32, attention implementation, offload mode/pinning, split ratio, microbatches). The graph is
   rebuilt and both configurations are scheduled. The effect interval comes from the residual's
   difference distribution with an assumed noise correlation (ρ = 0.5) and the pair-calibrated
   inflation. A prediction reports both bottlenecks, assumptions, an OOD flag and a recommended
   measurement. INT4 and 2:4 sparsity are not modelled here, because nothing on this machine could
   verify them. `Intervention.verified_mechanism=False` exists for such cases.

7. **Diagnosis is an action chosen by value of information.** Causes: pcie / launch / memory /
   compute. The prior comes from the model's simulated time shares. Actions have measured costs, an
   availability check and an observation model. The policy runs the action with the best expected
   entropy reduction per second, and stops when the posterior is confident (≥ 0.9), the budget is
   spent or no action is worth it. The Nsight Systems timeline is parsed into kernel/copy/gap shares.
   Kernel time is split into compute and memory by comparing each kernel's duration with the measured
   curves at its size, which gives a counter-free roofline. Nsight Compute counters need root here
   (`RmProfilingAdminOnly=1`), so that action is reported unavailable and degrades to the timeline
   roofline. Permissions are never changed. Profiled timings are flagged and never used as
   measurements.

8. **Phase 2 integration through hooks, never past the evaluator.** `evidence.hardware_model`
   (disabled by default; ablation `hardware_model`):
   - the predicted full-fidelity effect replaces the generic prior belief (only if not OOD);
   - after a low-fidelity screen, the model's prediction is fused with the fidelity model's by
     precision. If the screen lands more than `conflict_sigma` predictive sd away from the model's
     own prediction for that level, the model is disabled for that candidate;
   - with `allow_prune: true` only, a prediction may prune, once ≥ `min_checks` earlier candidates of
     this run show interval coverage ≥ `coverage_floor`. Audits still apply.
   A prediction is never a measurement and can never lead to ACCEPT: the frozen Phase 1 evaluator and
   the paired test judge full-fidelity runs, as before. Predictions are persisted (`hw_predictions`)
   with model version and hardware fingerprint, and later joined to the measured effect. The model
   file is a protected path in the example config, so an Engineer cannot edit the model that judges
   its candidates.

9. **Measurement goes through the scheduler, behind an idle gate.** Probe and profiler runs are Phase 1
   experiments (GPU locks, supervisor, idempotent ids). Collection waits for ≤ 10% utilization,
   because a compute-heavy foreign job with little VRAM is invisible to the VRAM-based busy check
   (observed). Every record carries a sentinel kernel time so that contention can be detected and
   excluded afterwards.

10. **The model is a JSON document.** Profiles, residual, VRAM calibration, options, version and the
    calibration range. Each `Prediction` carries the model version, hardware fingerprint, training
    provenance and calibration range. There is no cross-project memory: a model is built from this
    machine's measurements and can be thrown away.

## Amendment (2026-11-27): hwm-3.1

Round 1 found that the residual hurt (RESULTS §2), because host work went unmodelled, and that the
pageable curve was measured warm. Round 2 changes the model structurally. Pre-registration:
[phase3/PREREGISTRATION-2.md](phase3/PREREGISTRATION-2.md). Results: [phase3/RESULTS.md](phase3/RESULTS.md) §12.

11. **Host cost is measured in context, and non-kernel ops count.** Probe 3.1's `host` suite measures
    22 host classes on representative tensors, as the workloads write them. They are launches
    (`matmul` 2-D vs `matmul_nd` 3-D, `bmm`, `ew` vs `ew_nd`, …) and non-kernel ops (`view`,
    `permute`, `select`, `transpose`, events, stream switches). A node costs its isolated cost plus
    κ·ln D, where D is the number of distinct host classes in the graph, and a sequence pays `entry`
    once. κ and `entry` come from 160 random sequences, never from workloads. The builders emit
    every non-kernel op of the code they mirror (`Node.host`). The 3.0 dispatch model stays available
    (`host_model: false`) and is what a profile without `host_s` gets.
12. **Pageable copies use a cold-source curve** (`h2d_pageable_cold`, distinct rotating buffers ≥ 256 MiB)
    when the profile has one (`cold_pageable`).
13. **Extrapolation is out of distribution.** A node whose work exceeds its curve's largest measured
    point by more than 4× flags the prediction as OOD. The interval doubles, as for a residual flag,
    and the prediction never prunes. The same rule applies to an intervention's candidate.
14. **Backward compatible by construction.** Every 3.1 feature is inactive with a 3.0 profile, so the
    round-1 analysis reproduces byte for byte with the 3.1 code. Profiles are refined, not replaced:
    `hw calibrate --suite host --base DIR` merges the host suite into existing device curves.

15. **Residual off by default (owner decision after round 2).** `hw fit` writes `residual: false`, and
    `--residual` restores it. The residual is still fitted and stored. Reason: in round 2 it added no
    accuracy over the structural schedule (7.1% both) and still biased host-bound chains. Intervals then
    come from the prior noise. They still covered 95.3% on test2, at 35% more width. The library default
    stays on, so the frozen analyses reproduce (RESULTS §12.6).

## Consequences

- Building a graph needs a workload description. The builders cover the probe's workloads, and the
  example maps benchmark params to one with a template. Arbitrary code needs a builder or a
  timeline-derived graph (the timeline parser is the starting point; not done here).
- The schedule's quality is bounded by the curves' coverage: shapes or op classes the probe never
  measured fall back to the nearest class and are likely OOD.
- One workstation, two GPUs of the same architecture: cross-device transfer is tested, cross-
  architecture transfer is not.
- Rollback: `evidence.hardware_model.enabled: false` (the default), or `ablate: [hardware_model]`.
  Migration 003 is additive.
