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

## Exploratory follow-up, added during the pilot

The historical configuration audit found that the strong-effect shortcut was absent from
all four saved Phase 9 configurations. Keep it off in both main arms. Separately run a
one-iteration `strong-first` cell for each of the same tasks after the main comparison.
Set `strong_effect_min_df=1` and `strong_effect_sigma=8` on top of the optimized settings.
Record whether the shortcut actually fires, candidate identity, first acceptance cost,
constraint status and archived utility. Compare only first decisions. Different candidates
or measurement noise can confound even this comparison. Keep all outcomes.

## Exploratory search follow-up, added after both main arms finished

Both optimized runs stopped after two rejected proposals. In training, those proposals changed
one value at a time within the same optimizer family. Test one additional, general intervention
on both tasks. With one non-improving iteration left before the patience limit, give the coordinator
a compact list of declared values absent from measured candidates and ask for a different mechanism,
including interacting changes when justified. Supply no oracle information, task-specific hints,
additional iterations or relaxed acceptance criteria. Hold other optimized settings fixed, including
the disabled strong-effect shortcut. Compare final utility, proposals, total cost and interruptions.
These tasks informed the intervention. Any gain is exploratory and needs fresh validation.
