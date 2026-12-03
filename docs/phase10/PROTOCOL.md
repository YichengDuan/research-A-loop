# Phase 10 pilot protocol

Recorded before dispatch. Phase 8/9 records have already informed the design.
This is an exploratory engineering comparison on known tasks, with no significance claim.

Compare the Phase 9 v2 configuration with the combined opt-in settings on epistatic-tiled-attn
and stochastic-gpu-train. Use the same Codex ACP bridge, read-only roles, RTX 3070 Ti,
four iteration cap per arm and task, one run per cell. Use isolated output, no shared research
memory. Record failures, interruptions and retry attempts. The harness and shorter budgets
differ from Phase 9. Treat those published results only as context.

Expect less GPU time to first acceptance when skipping the initial screen, fewer fresh
coordinator sessions when continuation works, and less wall time when patience triggers.
Report observed session reuse, actual wall and GPU seconds, accepted configurations, terminal
status and constraints. Check configurations against archived full-fidelity oracle measurements
where available. Missing usage stays unknown. Any failed correctness check on an accepted
candidate blocks rollout. Keep changes opt-in pending repeated, counterbalanced runs on fresh
tasks and separate ablations. Check statistical escalation, recovery and exhausted budgets
deterministically with simulated experiments, since spontaneous review concerns are rare.
