# ADR-0001: ResearchLoop Phase 1 architecture

Status: accepted (2026-11-26)

## Context

ResearchLoop drives an iterative research loop (baseline → hypothesis → implement →
validate → experiment → evaluate → decide) across agent harnesses. The loop has to be
deterministic, budgeted and recoverable, and its conclusions must rest on measured
results. M0 discovery on the target workstation found:

| Finding | Consequence |
|---|---|
| (update, M3) Stably Orca 1.4.278 was later installed from the official release (`orca-server-linux-x64.tar.gz`, checksum verified) as `~/.local/bin/orca-ide`, with a headless `orca-ide serve`. | OrcaAdapter re-built against the real CLI; see decision 11. |
| `/usr/bin/orca` is the **GNOME Orca screen reader** (Debian package `orca`), not Stably Orca. Running `orca status --json` would start a screen reader. | The adapter never invokes a bare `orca` without checking what it is. It looks for `orca-ide` (the documented Linux CLI name), then `orca`, and rejects binaries that identify as the GNOME screen reader. |
| Stably Orca (`orca-ide`) is **not installed**. | OrcaAdapter is built from the official docs and tested only against a fake CLI. Real Orca integration is **UNVERIFIED**. |
| DeepSeek Harness `dsh` 0.2.1-rc.5 ships an ACP server (`dsh --profile acp`). Antigravity `agy` 1.5.14 has `agy acp`. The OpenCode desktop bundles `opencode-cli acp` (2.4.1). All three answer an ACP v1 `initialize`. | One generic **ACP adapter** reaches all of them (see decision 10). |
| Claude Code 2.1.319 is installed but has no ACP server of its own (it needs the `claude-agent-acp` bridge, not installed). Codex is not installed. | Claude/Codex are reachable through ACP once a bridge is installed, or through Orca. |
| Two heterogeneous 8 GB GPUs (RTX A2000 Laptop, RTX 3070 Ti), driver 615.71, NVML available. Conda envs with torch 2.8 + CUDA 12.9 exist. | The scheduler discovers GPUs by UUID through NVML. The example benchmark uses an existing torch env selected in config, so the runtime does not depend on torch. |

## Decisions

1. **Synchronous, step-checkpointed state machine instead of asyncio.** Inside one
   iteration every step depends on the one before it, and Phase 1 runs one GPU
   experiment at a time. Each state transition is committed to SQLite before the next
   step runs, so a restart resumes from the last committed state. Long-running work
   (experiments, agent CLIs) runs in separate OS processes whose PIDs are persisted.
   asyncio would add complexity without adding concurrency. The adapter and scheduler
   interfaces are plain functions, so a later async driver can wrap them.

2. **Experiments run under a detached supervisor process**
   (`python -m researchloop.scheduler.supervisor`). The supervisor starts in its own
   session. It launches the experiment in its own process group, enforces the
   timeout, samples peak RAM (psutil process tree) and peak VRAM (NVML per-process),
   and writes `result.json` atomically. If the runtime crashes, the experiment keeps
   running and its result still lands on disk. Recovery reads the result, or kills
   the orphaned process group if the supervisor died, and releases the GPU
   reservation only after it has confirmed that no process in the group is alive.

3. **GPU reservation is all-or-nothing inside one SQLite `BEGIN IMMEDIATE`
   transaction.** A multi-GPU request either reserves every UUID it needs or none of
   them. Nothing holds one GPU while waiting for another, so a deadlock cannot occur.
   Reservations also check NVML free memory, so a GPU that another process is using
   (for example the desktop session on GPU 1) is not treated as free.

4. **The runtime builds ExperimentSpecs from a frozen config, not the Engineer.**
   The benchmark argv, metrics, constraints and protected paths come from the config
   snapshot stored at run creation. The Engineer contributes a git commit and values
   for declared `tunable_params`. Validation rejects any candidate whose diff from
   the baseline touches a protected path (benchmark, evaluator, test data), so the
   Engineer cannot change how the candidate is measured.

5. **Agents return structured results that are schema-validated.** Each role call
   returns a Pydantic model (Hypothesis, ImplementationReport, DecisionProposal,
   ReviewReport). CLI adapters use native structured output where it exists
   (`claude --json-schema`), or a result file named in the prompt, and validate the
   JSON. Free text or a terminal's last line is never accepted as a result.

6. **Roles are configuration.** `roles.<name>.harness` names an adapter instance.
   The loop calls `adapter.run_task(AgentTask)` and never branches on harness type.

7. **Decisions are proposals.** The Coordinator proposes one of
   ACCEPT/REJECT/RETRY/REVISE/BRANCH/STOP/NEEDS_HUMAN. Policy checks it against the
   evaluator verdict, budgets and retry limits, and may override it (for example, an
   ACCEPT is forced to REJECT when the evaluator found a failed constraint). Every
   override is recorded as an event.

8. **Persistence is SQLite WAL for run state, the filesystem for logs and artifacts.**
   This is run tracking, not memory. There is no RAG, vector store or cross-project
   retrieval.

9. **Dependencies: Python ≥ 3.11, pydantic, typer, pyyaml, psutil, nvidia-ml-py,
   pytest, uv.** There is no Redis, Celery, Ray or service database. Logging is
   structured JSON lines (stdlib `logging` with a JSON formatter), which keeps the
   dependency count low.

10. **ACP is the single standalone harness protocol** (requested by the user during M3).
    Instead of one CLI adapter per harness (`claude -p`, `dsh headless`, …), one
    `AcpAdapter` speaks ACP v1 (JSON-RPC over the agent's stdio) to any ACP agent. The
    runtime is the ACP *client*. It answers `session/request_permission` with a per-role
    policy, serves `fs/*` only inside allowed roots, and never advertises a terminal. A harness
    is therefore a config entry (`command: [agy, acp]`), not code. Orca remains a separate,
    optional adapter for supervised workers. Codex is reached through the official
    `codex-acp` bridge with `mode: read-only`. Commands Codex runs without asking execute in
    its own read-only OS sandbox. That sandbox was verified directly, so they are recorded as
    sandboxed (`harness_sandbox`), not trusted blindly.

11. **Orca workers are driven from a ResearchLoop-owned mailbox terminal.** Real Orca
    refuses orchestration commands that do not come from a live Orca terminal
    (`no_active_sender_terminal`). Each agent task therefore opens an Orca terminal running
    `sleep infinity` in the task worktree and passes `--from <handle>`. It gets its own Run,
    reads mail with a non-consuming `check --peek --wait`, persists each message id, and only
    then runs a consuming `check`. Orca 1.4.278 returns no delivery id, and a consuming check is
    the ack. ResearchLoop's worktrees are not Orca-managed, so the adapter registers the main
    checkout and sets `--external-worktree-visibility show`. Orca workers run with the agent
    CLI's own approval settings. ResearchLoop's ACP permission policy does not reach them; the
    main-checkout guard, protected-path diff and frozen benchmark still do.

## Consequences

- A process that calls `setsid()` itself can escape process-group termination. The
  supervisor also kills every descendant it has seen in the process tree. Full
  containment needs cgroups (`systemd-run --user --scope`), which is a documented
  future option.
- `CUDA_VISIBLE_DEVICES` selects devices but does not isolate memory. Exclusivity
  depends on every GPU job going through the scheduler.
- Orca behaviour is pinned to what 1.4.278 returned. Escalation stop reasons were not observed
  live and are still read through tolerant accessors (`adapters/orca.py::_pick`).
