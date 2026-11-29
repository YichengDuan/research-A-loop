# Phase N1 · Trace Viewer (non-system)

Status: implemented and tested (2026-11-28). Code: [`tools/traceview/`](../../tools/traceview/).

This is a **non-system phase**. It adds no runtime behaviour, changes no Phase 1 file, adds no dependency
and makes no research claim. It only makes the record that a run already leaves behind readable.
It does not belong to the P1→P6 dependency chain, so it needs no pre-registration or ablation. It does
not block any phase, and any phase branch can take it or drop it.

## Goal

Let a person look at **one research loop** and see, without reading SQLite rows or JSONL logs:

1. **The loop:** which state the run is in, how far it got and why it stopped.
2. **How each harness worked:**
   - which agent ran behind each harness name, in which session mode;
   - what each role asked it to do;
   - how long it took and how many tokens it used;
   - which tool calls it asked permission for, and what the runtime's policy answered;
   - what it did without asking.
3. **The trace:** a timeline of every agent task and GPU experiment, including idle gaps such as a run
   waiting for a human. Each task opens on its condensed ACP transcript (prompt, thoughts, tool calls,
   permission requests, file writes, end of turn).
4. **The results:**
   - the measured objective per iteration against the baseline and the best so far;
   - the deterministic evaluation with its constraints, the review, and the decision history (proposed →
     final, overrides, human gates);
   - the experiments with their metrics and log tails.

## Isolation contract ("does not contaminate the system")

| Rule | How it is enforced | Test |
|---|---|---|
| Lives outside the runtime package | `tools/traceview/` (no file in `src/` changes, and none references it). Its tests live next to it, so `uv run pytest` (the runtime suite) is unchanged. | `test_stdlib_only_and_not_imported_by_the_runtime` |
| No new dependency, no build toolchain | Python standard library only. One HTML file with inline CSS/JS: no npm, no CDN, no web fonts, no network requests. | same test (AST import check, no `http(s)://` in the page) |
| Never writes runtime state | SQLite opened with URI `mode=ro` plus `PRAGMA query_only=ON`, one short-lived connection per request | `test_viewer_never_writes_the_db` (DB + WAL bytes hashed before/after a full serve/export pass; a write raises) |
| Reads only files the run recorded | Transcript and log paths come from the DB, never from the browser. They are served only if they resolve to a file under that DB's state directory. | `test_files_are_confined_to_the_state_dir` |
| Agent text is untrusted | Every value is HTML-escaped before display. The export escapes `</` so agent output cannot close the embedded data `<script>`. | `test_export_is_self_contained_and_escaped` |
| Local only | Binds to `127.0.0.1` by default. Any other host prints a warning, because transcripts contain prompts and local paths. | n/a |
| Read-only UI | No pause/resume/stop/decision controls. The CLI stays the only way to act on a run. | n/a |

Rollback: delete `tools/traceview/` and this file. Nothing else refers to them.

## Usage

```bash
python3 tools/traceview/traceview.py runs                       # list runs in ~/.local/state/researchloop/*/state.db
python3 tools/traceview/traceview.py serve                      # http://127.0.0.1:8765/ (all discovered DBs)
python3 tools/traceview/traceview.py serve --db /path/to/state  # a specific state dir or state.db (repeatable)
python3 tools/traceview/traceview.py export --db /path/to/state --run RUN_ID -o trace.html
```

`export` is the "build": it writes one self-contained HTML file with the run, every condensed transcript
and the log tails of failed experiments embedded. The file opens offline and can be attached to a
report. The URL hash (`#db=0&run=…`) makes a view linkable. Esc closes the detail drawer.

## What the page shows, and where each part comes from

| Section | Source (read-only) |
|---|---|
| Header tiles: status, stop reason, goal, objective (baseline → best, %), iterations / budget, agent calls, tokens, GPU time, wall time, cost (or *unavailable*) | `runs` (incl. the frozen `config_json`), `agent_tasks.usage_json` |
| Loop strip (current state highlighted) | `runs.state` / `status` |
| Objective per iteration: best-so-far step line, candidates coloured by decision, baseline dashed, log scale when the range exceeds 8×, hover/focus tooltips | `iterations.evaluation_json`, falling back to the last benchmark experiment's metric |
| Harness cards: agent name/version (from the ACP `initialize` reply), session mode, sandbox, roles served, tasks ok/failed, busy time, tokens, cost, permissions allowed/denied, tool calls, unasked calls (in scope / sandboxed / unmediated) | `config_json.harnesses`, `agent_tasks.external_json` |
| Harness flow (schematic, top-down, metro-map style): the **system** (the ResearchLoop runtime; a quiet grey line under a high-contrast SYSTEM label) and each harness are lines rooted at the top with their agent name, plus the GPU runner, a human line when a gate occurred, and a **best** line. Time runs down, one row per station: an agent task, a GPU batch, an evaluation, a human gate. A dashed arrow from the system line to each station is the job the system sent, labelled with its channel: `ACP` / `Orca` to a harness, `queue` to the GPU runner, `pause` to a human. The system's own deterministic evaluations sit on its line. Data handoffs are smooth curves in the source line's colour, each with an arrowhead at its midpoint pointing along the curve; a handoff that stays on one line gets a down-arrow on that line. A decide fed by several lines (evaluation + reviewer) is an interchange that their curves fan into. An accepted try merges into the best line, and every iteration departs from the best line, so a rejected try ends as a dead end. Every station opens its task, experiment or iteration. Rows are 46 px tall with two-line labels; the lines spread to fit the card's width (100–260 px apart) and re-fit when the window is resized; below that it scrolls sideways. | `agent_tasks`, `experiments`, `events.evaluated`, `decisions`, `iterations`, `config_json.harnesses` (channel) |
| Memory and RSI pins (above the Harness flow, always shown): **memory** on/off with namespace(s), method, top-k and in how many iterations it recalled; **RSI** "n/a" (no evidence layer), "none" (all RSI-tunable knobs at the Phase 2 defaults), or each tuned knob with its default. In the flow, a violet **memory** line gets a "recall n" station per iteration (the system's dashed `recall` job; hover lists the experience ids and `p_applicable`), which feeds the coordinator's hypothesize, so that step becomes an interchange. A magenta **RSI** pin marks the steps a tuned knob acts on: `stats.*` → evaluate, `fidelity.*`/`scoring.*` → the GPU batch, `routing.*` → review, `anti_thrash.*` → hypothesize. | `config_json.memory`, `config_json.evidence`, `events.memory_context` |
| Timeline: one lane per role plus the GPU runner, bars coloured by harness, failed bars hatched, iteration bands. Idle gaps longer than max(10 min, 8 % of the run) are compressed into a labelled break whose tooltip names the last event before it (e.g. `decision NEEDS_HUMAN`). | `agent_tasks`, `experiments`, `events` |
| Iteration cards: hypothesis, Δ vs best, decision (with `proposed → final` when overridden), and the step flow in time order: hypothesize › implement › validate › GPU ×n › EVAL › review › decide, plus a HUMAN step showing how long it waited | `iterations`, `hypotheses`, `decisions`, `events.evaluated` |
| Task drawer: status, agent, model, session, timing, tokens, cost, prompt size, stop reason, ACP update counts, the contract output, every permission request with the runtime's reason, unmediated calls, final message tail, **condensed ACP transcript** | `agent_tasks`, the transcript file named in `external_json` |
| Experiment drawer: command, commit, GPUs, exit code, failure reason, metrics, sibling experiments of the iteration, stdout/stderr tail | `experiments`, `spec_json.artifact_dir` |
| Iteration drawer: hypothesis, cheap validation, evaluation (with constraint table), review, decision history, rationale, next direction, and `evidence_json` when a later phase added it | `iterations`, `decisions` |
| Events: the raw `events` table, filterable, rendered only when opened | `events` |

### Condensed ACP transcript

The ACP adapter logs every JSON-RPC message of a task to `acp_logs/<task>.transcript.jsonl`. These files
are 100 KB–1 MB of chunks. The viewer folds them into steps:

| Step | Built from |
|---|---|
| `ACP` | `initialize`, `session/new`, `session/set_*`, agent requests |
| `PROMPT` | `session/prompt` |
| `THINKS` / `SAYS` | merged `agent_thought_chunk` / `agent_message_chunk` |
| `TOOL` | `tool_call`, with status and duration taken from `tool_call_update` |
| `ASKS` | `session/request_permission`. It is resolved by the selected option's *kind*, not its id, because agents name options freely (`allow-once`, `yes`, …). |
| `FILE` | `fs/*` requests and the runtime's answer |
| `END` / `ERROR` | the prompt's `stopReason`, or JSON-RPC errors |

A transcript holds at most 600 steps and 1,200 characters per step. Agent notifications that carry no
trace value (auth status pings) are only counted.

## Resource footprint (measured on this machine)

| | |
|---|---|
| Files | `traceview.py` 28 KB, `index.html` 59 KB (uncompressed, no assets) |
| Server | about 25 MB RSS idle. One read-only connection per request. No background threads or caches. Request logging is off. |
| Load one real run (6 iterations, 22 agent tasks, 31 experiments, 191 events) | 16 ms; 286 KB JSON (prompts are never sent, only their length; long strings are clipped) |
| Condense one real transcript (22 tasks of that run) | median 1.4 ms, max 2.8 ms; 4–19 KB JSON |
| `export` of the same run with all transcripts | 0.11 s, 29 MB max RSS, 498 KB HTML |
| Browser | no polling for finished runs. A run whose status is `running` refreshes every 3 s, only while the tab is visible. |

## Verification

- `uv run pytest tools/traceview -q`: **13 passed.** A real two-iteration loop runs over two fake ACP agent
  processes (no tokens, no GPU), plus a mock-harness loop. The tests cover:
  - payload counts against the DB;
  - harness/role attribution;
  - the transcript ↔ permission record agreement (including a denied out-of-scope `fs/write_text_file`);
  - garbage and over-long transcripts;
  - the read-only and file-confinement guarantees;
  - the HTTP API, with 404s for unknown ids;
  - export escaping;
  - the CLI.
- `uv run pytest -q` (the runtime suite, untouched): 81 passed, 3 skipped (the opt-in real-harness/GPU tests).
- Every run in the four real state DBs (`attn-heldout`, `bottleneck-gpu`, `torch-gpu`, `torch-gpu-p4real`;
  12 runs) loads, and all of their transcripts condense without error. These DBs include Phase 2 tables
  and the `iterations.evidence_json` column, so the Phase 1 schema subset is enough.
- Memory and RSI on real data: in the Phase 8 pilot DB (`~/rlbench8/pilot/rtx3070ti/state`), run
  `…researchloop-0-20261128-115202-2fd4` shows memory on (`rlb8` + `prior`, structured, top 6, recalled in
  4 of 4 iterations, 3 experiences excluded by preconditions each time) and one RSI pin, `stats.alpha=0.075`
  (default 0.05), the Phase 6 promoted overlay that Phase 8 applied. Its single `orca` line serves all three
  roles.
- Checked by eye in a browser, dark and light: run `attn-adaptive-4` (Antigravity coordinator, Claude Agent
  engineer, Codex reviewer) shows its 7 h 14 m NEEDS_HUMAN wait in iteration 3 as a compressed gap and a
  HUMAN step. On its harness flow the human line merges iteration 3 into best after the wait. Iteration 4
  ends at a rejected decide, iteration 5 departs again from the best line, and its decide is an
  interchange of the evaluator and Codex reviewer tracks. The
  harness cards show Codex's 24 unasked in-scope/sandboxed calls and the engineer's 1
  unmediated call.

## Non-goals and known limitations

- **One run at a time.** No cross-run comparison. That belongs to ResearchLoopBench (roadmap 07), not to
  a viewer.
- **Phase 1 tables only.** Later-phase tables (`decision_traces`, `evidence_observations`, hypothesis
  graphs) and the memory store itself are not read. The viewer uses only what the run's own state DB records
  about them: `iterations.evidence_json` (shown raw), `memory_context` events, and the `memory:` and `evidence:`
  blocks of the frozen config.
- **RSI provenance is not recorded by the runtime.** A Phase 6 policy reaches a run only as values merged
  into its `evidence:` block (`researchloop rsi export`). The viewer therefore pins RSI-*tunable* knobs whose
  value differs from the Phase 2 default (table copied from `rsi-surface-1` into `traceview.py`); it cannot tell
  an RSI export from a hand-set value. Example: the Phase 2 run `attn-adaptive-4` shows five `stats.*` pins
  that were set by hand before Phase 6 existed. If the surface changes, update `RSI_KNOB_DEFAULTS`.
- **Orca tasks show only their recorded refs** (`orca_*` ids, mailbox). Orca workers have no ACP
  transcript in the runtime's state dir.
- **Nothing beyond what the runtime records.** Token counts and cost appear only when the harness
  reported them, and are shown as *unavailable* otherwise, never estimated. The ACP adapter records a
  tool call's terminal output only as its status, so the viewer shows the status, not the output.
- **No authentication.** Do not expose `serve` beyond localhost.
- **Live view is polling.** Updates arrive up to 3 s late. There is no push channel, on purpose.
