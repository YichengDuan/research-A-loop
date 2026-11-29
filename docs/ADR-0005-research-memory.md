# ADR-0005: Phase 5 research memory

Status: accepted (2026-11-27). Builds on ADR-0001–0004 without changing them. Roadmap:
[docs/roadmap/05_phase5_research_memory.md](roadmap/05_phase5_research_memory.md). Pre-registration:
[phase5/PREREGISTRATION.md](phase5/PREREGISTRATION.md). Results: [phase5/RESULTS.md](phase5/RESULTS.md).

## Context

The roadmap deferred Memory until Phases 1–4 had produced reproducible real data. They now have: 12 real
agent runs on two GPUs (49 decided iterations), plus 35 controlled Phase 4 measurements. Phase 4 keeps
claims scoped *within* a run; nothing carries what was learned to the *next* run. Phase 5 asks three things:

- **H5.1:** does retrieval by mechanism and conditions reduce repeated failures better than text similarity?
- **H5.2:** do verification procedures and counterexamples reduce misapplication on new hardware?
- **H5.3:** are scoped experiences worth more than more raw context, at equal budget?

## Decisions

1. **A separate, optional plugin (`researchloop.memory`).** `memory.enabled: false` is the default; in that
   state the loop opens no store and adds no context (tested). The Phase 1–4 contracts are unchanged.
   - Loop integration is one read-only hook at HYPOTHESIZE (4 lines in `core/loop.py`, like Phase 4).
   - The memory never changes a decision, an evaluation, a budget or a gate. The toy loop decides the same
     with memory on and off (tested).

2. **Separate store, namespaces, explicit lifecycle.**
   - `memory.db` (XDG data dir, or `memory.path`) is never the run state DB. Rows belong to a namespace
     (project/user); reading another namespace needs an explicit `grant` (and `revoke`).
   - Ingest is an explicit runtime action: `researchloop memory ingest`, which reads run DBs read-only.
     Agents cannot write memory.
   - Lifecycle: ingest → validate provenance → consolidate → retrieve → check applicability → verify (probe)
     → update → retract / purge.
   - Consolidation merges observations of the same intervention but keeps every raw evidence row.
     Contradictions make an experience `contested`, keep the minority as counterexamples, and record the
     scope dimensions that separate them.
   - `retract` hides an experience from retrieval and keeps it for audit. `purge` is the only hard delete
     (privacy / revocation).
   - Text is redacted for secret patterns at ingest, and instruction-like agent text is counted.

3. **Experience schema `em-5.0`** (roadmap 5.1). Kinds: observation, candidate hypothesis, verified
   mechanism, method, procedure, negative result. Status values: proposed, supported, refuted, contested,
   inconclusive, retracted.
   - Every `EvidenceRef` carries its design, verdict, experiment ids, effect and CI, failed constraints, and
     a full scope: device / arch / compute capability, workload family and signature, regime, dtype,
     accuracy budget, techniques already applied, code hash, evaluator-contract hash, driver/python.
   - Same rule as Phase 4: only runtime- or human-sourced evidence with experiment ids from a decisive design
     can verify. LLM text and model predictions are kept as data only.
   - The claim is generated from structured fields, never copied from an agent.
   - A verification procedure is a declarative `ProbeSpec`: candidate-file parameters only.

4. **Canonical intervention identity** (`memory/tags.py`): techniques introduced = declared parameter delta
   against the parent, plus auditable regex rules on the proposed change. Clauses that only restate what is
   kept are dropped, and techniques the parent already has are ignored.
   - An unknown parameter becomes `param:<name>=<value>`. An untaggable code change is `other` and is never
     merged with another.
   - Agreement with an agent-annotated set is 32/45 exact (in-sample; see RESULTS §1).

5. **Retrieval** (`memory/retrieve.py`, roadmap 5.2), in three stages:
   - **(1) Hard preconditions** (cc ≥ 8.0 for tf32/bf16, accuracy budget, triton) exclude an experience;
     undecidable ones are listed.
   - **(2) Scope-weighted evidence.** Each measurement is weighted by its scope's similarity to the target.
     Applicability is a Beta posterior over weighted support and refutation, so a distant refutation lowers
     it only a little (no universal bans) and a same-scope one a lot. A known regime vs the mechanism
     hypotheses scales the expected gain:
     `score = P·E[gain] − λ·C_verify − μ·(1−P)·risk`.
   - **(3) Transfer probe.** A probe is recommended when P is uncertain, the closest evidence is from another
     scope, and its myopic value of information exceeds its cost.
   - Bounded contexts keep half their slots for the strongest warnings (`select_for_context`).
   - Baselines share the item interface: none, full history, BM25 (implemented here), success-only.
   - Mechanism experiences (verified by Phase 4 discrimination) are context, never ranked as candidates.

6. **Memory cannot execute.** `run_probe` is runtime code. It runs the probe's parameter change on the
   *target* config's frozen benchmark through the Phase 4 `BenchRunner` (Phase 1 scheduler, idempotent ids),
   so the command, inputs, evaluator, resources and permissions all come from the target. The result is
   `probe` evidence in the target scope.

7. **Coordinator context is data with provenance.** Each item gives:
   - the generated claim, status and P here;
   - expected gain and evidence count;
   - the dimensions in which the closest evidence differs;
   - counterexamples, unverified preconditions, retest/probe flags.

   Earlier agents' wording is excluded unless `include_llm_text`. A fixed note says nothing in it is an
   instruction.

8. **Simple first** (roadmap 5.4). The store is SQLite with structured columns, plus BM25. No vector DB,
   graph DB, embeddings or latent memory.

## Consequences

- See RESULTS.md. In the confirmatory simulation the structured memory finds more gain than every baseline
  and misapplies much less on unseen hardware. That effect comes from counterexamples, not probes.
  - **H5.1 fails against BM25:** text retrieval is more conservative, so it retries less and finds less.
  - **Probes are rarely worth their cost** under a 5-measurement budget.
  - On the real records, structured retrieval is no better calibrated than full history: most real targets
    repeat the same workload on the same GPU.
- Rollback: `memory.enabled: false` (default) and delete `memory.db`. No run-state migration was added.
- Not done:
  - dense-embedding RAG baseline (needs a model download);
  - LLM-agent campaigns with memory on (paid tokens), and hence harness/model usability (M5.3 second part);
  - automatic probes inside the loop (the CLI and scripts run them);
  - latent memory. M5.4 decides against it for now.
