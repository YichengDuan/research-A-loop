# Compatibility matrix (verified 2026-11-26 on the target workstation)

Legend: **✓ verified** = exercised against the real binary on this machine ·
**✗** = tested and does not work / not available · **untested** = not exercised ·
**fake** = only tested against a fake implementation (not proof of compatibility).

## Harnesses: ACP only (Agent Client Protocol, JSON-RPC over stdio)

Antigravity is driven **exclusively over ACP**. The Orca adapter refuses `agent: antigravity`.

| Capability | Antigravity `agy acp` 1.5.14 | OpenCode `opencode-cli acp` 2.4.1 | DeepSeek Harness `dsh --profile acp` 0.2.1-rc.5 | Claude Code 2.1.319 via `claude-agent-acp` 0.113.0 | Codex via `codex-acp` 2.12.1 (codex-cli 0.172.0) |
|---|---|---|---|---|---|
| `initialize` handshake | ✓ v1 | ✓ v1 | ✓ v1 | ✓ v1 (`@agentclientprotocol/claude-agent-acp`, Node 24) | ✓ v1 (`@agentclientprotocol/codex-acp`, Node 24); auth `chat-gpt` (existing `~/.codex` login) |
| `session/new` in task cwd (`$PWD` set) | ✓ | ✓ | ✓ | ✓ (probe) | ✓ |
| Model selection over ACP | `model` config option (e.g. `gemini-4-neon`); not exercised | ✓ `model` → `opencode/nemotron-3.5-super-vl-free` (free NVIDIA) | `model` config option (documented) | ✓ `model` → `sonnet` (also `default`/`opus`/`haiku`/`claude-fable-5-2[1m]`) | `model` option (`gpt-6.2-sol` default, …); harness default used, not exercised |
| Session mode over ACP | ✓ `mode: default` pinned via `session_config` | `mode` option (build/plan); not used | – | bridge default is **`auto`** (inherits Claude settings) → ✓ `mode: default` ("Manual") pinned via `session_config` | bridge default is **`agent`** (auto review) and the global config says `approval_policy = never`, `danger-full-access` → ✓ `mode: read-only` pinned via `session_config` |
| Task injection + result handback (schema-validated file) | ✓ hypothesize / implement / decide | ✓ implement | ✗ provider: **Insufficient Balance** | ✓ implement (needs `claude auth login`; the desktop app's login is not shared) | ✓ implement |
| Real code change + git commit in worktree | ✓ | ✓ | ✗ (balance) | ✓ | ✓ |
| Tool calls routed through `session/request_permission` | ✓ commands. ✗ **its own result-file write is not asked** (in scope, recorded as `unmediated_in_scope`) | ✓ all edits and commands, **only with the injected project config** (`inject_files: opencode.json` with ask). Without it, OpenCode's global config auto-approves everything (✗ verified) | untested | ✓ edits and commands. ✗ **read-only commands it classifies itself are not asked** (even in Manual mode); counted in scope only if ResearchLoop's own `is_readonly_command` agrees and the policy allows read-only execute | ✓ every write (file edit, `git commit`, its result file) asked. ✗ commands it runs inside its **own read-only OS sandbox** are not asked: verified that sandbox has a read-only filesystem (cwd, /tmp) and no network (`codex sandbox`), so they are recorded as `unmediated_sandboxed` (`harness_sandbox: read-only`), not as violations |
| Agent ends turn after a denial | ends with `end_turn` | ends with `stopReason: cancelled`; handled with a same-session reminder | – | untested (no denial occurred) | untested (no denial occurred) |
| Token usage | ✓ from `session/prompt` response | ✓ from `session/prompt` response | – | ✓ from `session/prompt` response (input excludes cached tokens, so it reads very low) | ✓ from `session/prompt` response |
| Cost (USD) | unavailable | unavailable | unavailable | unavailable | unavailable |
| Session resume | advertised (`resume`, `load`); not exercised | advertised; not exercised | advertised (`resume`); not exercised | advertised (`resume`, `load`, `fork`); not exercised | advertised (`resume`, `load`, `fork`); not exercised |
| Cancel / crash recovery | fake only | fake only | fake only | fake only | fake only |

**Real handoffs (`tests/test_real_harness.py`):**

| Coordinator → Engineer | Result |
|---|---|
| Antigravity → **OpenCode (NVIDIA Nemotron 3.5 Super, free)** | ✓ **real cross-harness iteration passed**: hypothesis → OpenCode edit/test/commit in the worktree (every tool call mediated) → validation → benchmark → Antigravity decision. 0 out-of-scope unmediated tool calls. |
| Antigravity → Antigravity (separate sessions) | ✓ passed |
| Antigravity → DeepSeek Harness | handoff reaches DSH, then the provider returns `Insufficient Balance`. The runtime pauses the run as `needs_human` (no retry, hypothesis not blamed). |
| Antigravity → **Claude Code (Sonnet, `claude-agent-acp`)** | ✓ **real cross-harness iteration passed**: hypothesis → Claude edit/test/commit in the worktree (edits and commands mediated; one self-approved read-only command, in scope) → validation → benchmark → Antigravity ACCEPT. 0 out-of-scope unmediated tool calls. The agent's env drops `CLAUDECODE`, `CLAUDE_CODE_*`, `CLAUDE_AGENT_SDK_*`, `ANTHROPIC_BASE_URL` (`env_unset`) so a run started inside Claude Code doesn't reuse the host session |
| Antigravity → **Codex (`codex-acp`, ChatGPT login)** | ✓ **real cross-harness iteration passed**: hypothesis → Codex edit/test/commit in the worktree (all 4 writes asked and allowed by policy; 4 read/test commands ran in Codex's read-only sandbox) → validation → benchmark → Antigravity decision. 0 out-of-scope unmediated tool calls. |
| Antigravity → OpenCode default model (`strata/…`, LAN server 192.168.0.44) | ✗ `ECONNREFUSED`: the server was unreachable |

**Harness-independent guards** (they hold even when a harness skips permission requests):
the main checkout's HEAD and status must be unchanged after every agent task, or the
result is refused (`repo_modified_by_agent`). Candidates are validated only from their
commit, protected paths are diff-checked, and the benchmark comes from the frozen config.

## Orca (stablyai/orca)

Installed from the official release: `orca-server-linux-x64.tar.gz` v1.4.278 (sha256 checked against
`orca-server-sha256sums.txt`), unpacked to `~/.local/opt/orca-server-1.4.278-linux-x64` and linked as
`~/.local/bin/orca-ide`. The runtime is the headless `orca-ide serve --bind 127.0.0.1 --no-pairing
--refuse-public`, started with a clean `env -i` environment so workers don't inherit a host
Claude Code session. `/usr/bin/orca` (GNOME screen reader) is still detected and never invoked.

| Item | Status |
|---|---|
| `status`, `agent installed` | ✓ runtime `ready`, app 1.4.278. Agents found: `claude`, `claude-agent-teams`, `codex` (bundled `codex-cli` 0.172.0 linked as `~/.local/bin/codex`), `antigravity` |
| Orchestration needs a sender terminal | ✓ verified: without one, `no_active_sender_terminal`. The adapter opens a `sleep infinity` **mailbox terminal** per task and passes `--from` |
| ResearchLoop worktrees | ✓ hidden from Orca by default (`selector_not_found`). The adapter registers the main checkout (`repo add`; `repo show` says `repo_not_found` first) and sets `--external-worktree-visibility show` |
| New ResearchLoop worktrees are discovered late | ✓ found by a real Phase 8 run (2026-11-28): Orca finds an external worktree only on a periodic scan, ~20–25 s after `git worktree add` (no command forces it). Until then `terminal create --worktree path:<new worktree>` gives `selector_not_found`, which failed every engineer task. The adapter now retries for up to 90 s (`worktree_discovery_timeout_s`); every engineer dispatch into a fresh worktree pays that wait |
| run-create / task-create / worker-start `--worktree current --agent codex` | ✓ `result.runId` / `taskId` / `dispatchId` (worker ready in ~5 s) |
| Result handback | ✓ `check --peek --wait --types worker_done,escalation,question` → `result.messages[]` (`id`, `type`, `subject`, `body`, `payload.{taskId,dispatchId,outcome,filesModified,reportPath}`); worker also wrote the schema-validated result file |
| Ack semantics | ✓ a consuming `check` marks the batch handled. There's no `deliveryId`, and `--ack <message id>` gives `stale_delivery`. The adapter persists each message id, then consumes |
| worker-show / worker-release / terminal close | ✓ (`state: succeeded`, `stage: settled`; release → `closed_agent_terminal`; mailbox closed, no terminals left) |
| Real ResearchLoop iteration (`tests/test_real_orca.py`) | ✓ **Antigravity (ACP) → Orca-supervised Codex worker → benchmark → Antigravity ACCEPT**: candidate committed in the worktree, 1 `worker_done` persisted |
| Dedup after a crash between persist and consume | fake (protocol shapes copied from the real CLI) |
| `question` / `escalation` messages, worker-stop, recovery of a live dispatch | fake only (not triggered live; escalation `stopReason` field name unobserved) |
| Permission policy for Orca workers | **not enforced by ResearchLoop**: the worker runs with the agent CLI's own settings (here Codex's global `approval_policy = never`, `danger-full-access`). Main-checkout guard, protected-path diff and frozen benchmark still apply |
| Antigravity via Orca | refused by design (ACP-only), even though Orca lists it |

## GPUs / NVML

| Item | Status |
|---|---|
| NVML discovery by UUID (driver 615.71.09) | ✓ RTX A2000 Laptop `GPU-4a0036d6-…`, RTX 3070 Ti `GPU-50906442-…` |
| Busy-GPU detection | ✓ GPUs held by ComfyUI were skipped |
| Real GPU experiment | ✓ torch-gpu example on the idle A2000, selected by UUID while the 3070 Ti was busy. CUDA-event timing. NVML per-process peak VRAM 168 MB (torch allocator self-report 44 MB). TF32 candidate 0.31 ms vs 0.60 ms baseline, error 3e-4 ≤ 2e-3 → accepted |
| Atomic multi-GPU reservation | fake NVML (logic tested); not run on both real GPUs at once |

## Phase 2 evidence layer (`evidence.policy: adaptive_v1`)

| Item | Status |
|---|---|
| Mock loop, simulated executor | ✓ tests: paired evidence, pruning, audits, routing, anti-thrash, reuse, crash mid-acquisition, replay |
| toy-cpu example, real subprocesses | ✓ `linear_v1` and `adaptive_v1` runs; same accept decisions. On iteration 3, linear needed 2 RETRYs (3 runs); adaptive took 1 paired block and returned verdict "futile" (`docs/phase2/real-runs/`) |
| torch-gpu example, real GPU (RTX A2000 Laptop) | ✓ both policies make identical decisions (TF32 accept, fp16 accept, bf16 reject). GPU-s: linear 17.1, adaptive 68.9. L2 (1024³) under-predicted the fp16 gain (+3.9% vs +35% full), which fired the conflict trigger. Replay agreement 100% |
| Real ACP reviewer routing | ✓ round 3: evidence-triggered reviews routed to Codex (`codex-acp`, read-only mode + `prompt_suffix`) and Antigravity, independent of the Claude engineer; 11 real routed reviews. Orca reviewers untested |
| Concurrent runs, one store | ✓ round 3: 2 loop runs per slot shared a store; GPU measurements never overlapped (all on the A2000) |
| Provider limits | OpenCode free tier: "Free usage limit reached" → quota pause ✓. Claude "hit your 5-hour limit" was misclassified as a failure → fixed (quota pause) |
| Device pinning (round 2) | ✓ real: an unpinned run straddled the RTX A2000 and RTX 3070 Ti after the A2000 became busy, which is invalid for pairing. Adaptive runs now pin to the baseline GPU. Pinned comparison on the A2000: linear 17.0, round 1 73.0, round-2 selected 55.9 GPU-s, identical decisions |

## Phase 3 hardware world model (`researchloop hw …`, `evidence.hardware_model`)

| Item | Status |
|---|---|
| Discovery (NVML) | ✓ PCIe gen/width max and current, P2P status, common ancestor, NUMA, clocks, power limit, compute capability, cores, bus width. **A2000 link trained at gen3 x8** (of x16); 3070 Ti gen3 x16. P2P `not_supported`; GPUs share a NUMA node |
| Busy detection by utilization | ✓ needed: a 426 MiB render job at 94% utilization halved A2000 GEMM throughput and passed the VRAM-based busy check. `hw` collection waits for ≤ 10% utilization; probe records carry a sentinel kernel |
| Probe (micro + workloads) through the scheduler | ✓ both GPUs, dual-GPU workloads in both device orders; torch 2.8.0+cu129 env |
| Transfer semantics (measured) | ✓ pinned H2D non-blocking; pageable H2D blocks the host; device-to-device (staged via host, ~4 GB/s) non-blocking |
| Nsight Systems 2022.4.2 (Ubuntu package) | ✓ with a workaround: `nsys profile` cannot find its `QdstrmImporter`; ResearchLoop runs `/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter` itself, then `nsys stats --report gputrace` |
| Nsight Compute counters | ✗ `RmProfilingAdminOnly=1`, not root. Reported unavailable; the diagnosis degrades to a timeline roofline. Permissions are not changed |
| Real loop with the model (torch-gpu, A2000) | see `docs/phase3/RESULTS.md` |
| Probe 3.1 host suite (2026-11-27) | ✓ both GPUs: 22 host classes, 160 random sequences; host cost = isolated + κ·ln D (κ 1.6 µs A2000, 1.4 µs 3070 Ti; R² 0.97). Mixed-sequence launch costs are ~1.5× the 3.0 tight-loop values; view/permute/select cost 1–7 µs each |
| Pageable copies, cold vs warm source | ✓ measured: streaming distinct buffers is ~25% slower per copy than repeating one cache-resident buffer (CPU L3 19.3 MiB). The 3.1 cold curve is used for pageable copies |
| Pageable copy speed run-to-run | ⚠ varied about ±15% between runs on one day (CPU/memory state); the GPU idle gate does not see CPU load |
| CPU contention during host-bound measurements | ⚠ another session's jobs (≈ 250% CPU) were running during exploration on 2026-11-27; formal runs waited for them to finish. Host timings depend on CPU frequency scaling (HWP) |

## Phase 4 causal hypothesis graph (`researchloop graph …`, `hypothesis_graph`)

| Item | Status |
|---|---|
| Graph inside the loop | ✓ real agents (2026-11-27): Antigravity coordinator, Claude Code engineer, Antigravity / Codex reviewer; 3 runs, 11 iterations on examples/torch-gpu with adaptive_v1 and the Phase 3 model (RESULTS §7) |
| ACP read-only classifier: `git -C <path> …` | ✓ fixed 2026-11-27 (was denied; the reviewer lost its diff access). `git -c …` still denied |
| Antigravity reliability | ⚠ one `session/new` failure (retried), one review that ended without its result file |
| `graph discriminate` / factorial runner through the scheduler | ✓ RTX 3070 Ti (2026-11-27): 3 bottleneck cases (examples/bottleneck-gpu) + 2 factorials, each cell a commit, idle gate |
| A2000 | ⚠ measured with the idle gate off (`--no-idle-gate`): the desktop (Xorg, GNOME Shell, Firefox) drew 23–33% on it, and ComfyUI rendered at ~97% on the 3070 Ti. The transfer case was invalid under that contention |
| `busy_vram_threshold_mb` with an idle model server | ⚠ the desktop plus an idle ComfyUI server hold 2.3 GiB on the 3070 Ti (> the examples' 2048). `scripts/phase4_real.py --busy-vram-mb 3000` overrides it in memory; the utilization idle gate still applies |
| Run-to-run noise of single benchmark runs | ⚠ up to ~10% on the A2000 pilot; the real checks use warmup 10, 30 steps, paired order-alternated replicates |


## Phase 5 research memory (`researchloop memory …`, `memory`)

| Item | Status |
|---|---|
| Ingest from real run state DBs (Phases 1–4) | ✓ 12 runs / 49 decided iterations + 35 Phase 4 controlled observations → 31 experiences (2026-11-27). Run DBs opened read-only |
| `memory probe` / `scripts/phase5_probe.py` through the scheduler | ✓ A2000 and RTX 3070 Ti (2026-11-27), idle gate passed on both: 6 probes, each arm a commit on the target's own base |
| Memory context in the loop | ✓ mock harness only. ⚠ no real LLM agent has run with `memory.enabled: true` yet |
| torch version in experiment environments | ✗ not recorded; staleness checks use the driver and python version only |


## Phase 6 meta loop (`researchloop rsi …`)

| Item | Status |
|---|---|
| Meta loop, trusted kernel, sealed final test, audit chain | ✓ simulated campaigns only (Phase 2 simulator + runtime evidence controller), 80 confirmatory meta runs (2026-11-28) |
| Promoted overlay in the real runtime | ✓ `rsi export --merge-into` → torch-gpu example on the RTX 3070 Ti (pinned, idle), mock agents, 6 runs; same decisions as v0 |
| Offline replay on real decision states | ✓ 8 real adaptive runs (127 states), DBs copied before opening. ⚠ blind to `stats.*` and fidelity-model knobs (they act through statistics stored in the state) |
| LLM proposer over ACP | ✓ OpenCode `opencode-cli acp` with `opencode/nemotron-3.5-super-vl-free`, read-only permission policy, 3 generations, 16–19 k tokens each, 0 refusals. Other harnesses: untested as proposers |
| Isolation of mutable code | ✗ not applicable: code is not on the mutable surface (the roadmap requires OS isolation first) |

## Phase 7 ResearchLoopBench (`researchloop bench …`, `benchmarks/rlbench1/`)

| Item | Status |
|---|---|
| Real tasks (GEMM, attention, LayerNorm, low-rank, offload, sliding window) with torch 2.8.0+cu129, CUDA 12.9, driver 615.71.09 | ✓ RTX 3070 Ti (idle) and RTX A2000 Laptop. The A2000 is the display GPU: its idle gate is 70%, and it had ≤ 34% desktop load at round starts. 1300 oracle measurements, 0 failed (2026-11-28) |
| Oracle collection through the runtime scheduler (GPU lock, NVML telemetry, idempotent ids) | ✓ both GPUs at once, one task per GPU. ⚠ the 0.5 s NVML sampler can miss the boost clock in ~2 s processes (2 of 650 runs per GPU) |
| Real loop runs generated from contracts (mock proposer, pinned GPU, fresh repo per run) | ✓ 192 runs (`linear_v1`, `adaptive_v1`, the Phase 6 overlay, the Phase 2 manual config), all conforming, all exit 0 |
| Ledger from real run DBs | ✓ GPU-s, wall, experiments, calls, tokens, VRAM/RAM peaks, failures. ✗ CPU time: not recorded by the Phase 1 supervisor, so reported missing |
| Simulated tasks (Phase 2/4/5/6 simulators, unmodified) | ✓ deterministic, independent of the worker count; 62 k campaigns in 3.4 min on 18 processes |
| Leakage checks against Phase 6 registries | ✓ all 80 confirmatory registries, read from copies: final sets opened once, audit chains intact |
| Multi-GPU tasks, H3 video, real LLM agents on the suite | untested (not run) |
