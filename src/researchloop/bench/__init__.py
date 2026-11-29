"""ResearchLoopBench (Phase 7): one protocol for comparing research-loop policies (ADR-0007).

The benchmark is external to the research runtime. Nothing in ``core/`` imports it, and it changes no
runtime behaviour. It provides:

- ``contract``  frozen task contracts (baseline, scope, environment, budgets, objective, hard constraints,
                measurement rules, fidelities, splits) and a conformance check against a project config;
- ``ledger``    a resource ledger where an unknown cost is *missing*, never zero, read from real run DBs
                and from simulated campaigns;
- ``record``    one uniform record per campaign (utility trajectory, reliability, ledger, provenance);
- ``metrics``   budget-to-utility curves and AUC, censored time-to-target (Kaplan-Meier, restricted mean),
                Pareto fronts and pre-declared composite scores;
- ``stats``     paired, task-clustered comparisons, effect sizes, Holm correction, sample size,
                pre-declared sequential looks;
- ``leakage``   split-isolation checks (ids, similar variants, memory, meta final sets);
- ``sims``      adapters that run the Phase 2/4/5/6 simulators as benchmark tasks;
- ``real``      real GPU tasks: oracle tables, independent re-tests, loop runs scored against the oracle.
"""

from __future__ import annotations

BENCH_VERSION = "rlbench-1"
