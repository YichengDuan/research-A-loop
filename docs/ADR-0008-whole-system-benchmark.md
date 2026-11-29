# ADR-0008: Phase 8 whole-system benchmark against the roadmap references

Status: accepted (2026-11-28). Builds on ADR-0001–0007 and changes none of them. The one runtime change is a bug
fix in the Orca adapter (decision 6). Roadmap: [docs/roadmap/08_references.md](roadmap/08_references.md) and the
baseline rule of [07_researchloopbench.md](roadmap/07_researchloopbench.md).
Pre-registration: [phase8/PREREGISTRATION.md](phase8/PREREGISTRATION.md). Results: [phase8/RESULTS.md](phase8/RESULTS.md).

## Context

Phase 7 (rlbench-1) compared loop *policies* on six real GPU tasks with a fixed mock proposer. Its limits section
said the proposer said nothing about agents, and that external systems were never reproduced. The roadmap's file
08 lists the reference systems ResearchLoop should be measured against. The question for Phase 8 is whether the
whole system, started from Orca with real agents, beats those references at equal budget.

## Decisions

1. **Same agent everywhere, Orca first.** Every arm dispatches Orca-supervised Codex workers. Orca 1.4.278 runs
   headless; it is started with `env -i` and `CUDA_VISIBLE_DEVICES=` empty. A difference between arms is therefore
   a difference of *protocol around the same agent*, not of model or harness.

2. **One GPU meter.** Workers cannot see a GPU, so every measurement goes through ResearchLoop's scheduler:
   - the ResearchLoop arm: through its runtime;
   - the reference arms: through `scripts/phase8_measure.py`, which measures the working tree with the frozen
     evaluator under the same reservation, pinning and telemetry.

   The tool enforces the contract budget (GPU device-seconds, distinct candidates) exactly as the runtime does. All
   runs on a device share one state DB, so concurrent runs never measure on the same GPU at once.

3. **Knob track.** The evaluators time `forward` after an untimed `prepare(inputs)`, so an open-code agent could
   precompute outputs there. Every arm may change `rl_candidate.json` only, to declared knob values. Every answer
   then has an exact score in the Phase 7 oracle table, and no reward-hacking surface is left to audit. An
   open-code track would need a hardened evaluator; it is out of scope.

4. **References reproduced at protocol level.**
   - **Orca alone:** a worker with the task, the tool and the budget.
   - **autoresearch:** its `program.md` loop. That loop is itself a protocol for a coding agent, so it reproduces
     at full fidelity on another task.
   - **pi-autoresearch:** its decision rule (strictly better than the best kept result; checks block a keep) is the
     autoresearch arm's rule. Its noise "confidence" is advisory. The pi agent needs its own API key, so it is not
     run.
   - **ShinkaEvolve, AlphaEvolve, AIDE², Arbor, KernelAgent, AutoKernel and compute recovery:** not run. They need
     API keys, are closed, or target other artifacts. They are not claimed beaten.

5. **Scoring and statistics reuse Phase 7.** The Phase 7 s1 oracle scores every answer; its `CampaignRecord`,
   metrics, ledger fields and paired task-clustered statistics are reused. A Phase 8-day re-test (s3) checks that
   the oracle still holds. Tokens come from the Codex session logs (cwd inside the run directory), because Orca
   reports no usage.

6. **Orca adapter fix.** Orca 1.4.278 discovers external worktrees only on a periodic scan (~20–25 s). The adapter
   treated `selector_not_found` from `terminal create` as fatal, so every ResearchLoop engineer task failed under
   Orca once the iteration worktree was new. M3 had verified only a single task, so the bug never showed. The
   adapter now waits up to 90 s (bounded; tested with a scripted runner).

7. **Quota guard.** Codex workers spend the operator's ChatGPT plan. The driver stops dispatching new runs at 90%
   of either rate-limit window, and runs not started are reported as not run.

## Consequences

- The benchmark measures what an agent harness buys at equal budget. Phase 7 measured what a loop policy buys at a
  fixed proposer.
- Small knob spaces with large effects favour cheap, greedy protocols, so a ResearchLoop loss here is informative
  only about such tasks. A win would need tasks where careful evidence pays: many near-tied candidates, noisy or
  misleading low fidelity, interactions.
- Rollback: delete `scripts/phase8_*.py`, `docs/phase8/` and this ADR, and revert the `open_mailbox` retry in
  `adapters/orca.py`.
