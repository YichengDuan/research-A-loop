# ResearchLoop use cases

[English](README.md) · [简体中文](README_ZH.md) · [Project](../../README.md)

Choose the decision you want to make. Each case starts with something you can check locally.
Run commands from the repository root. The Python examples use only the standard library.
For CLI commands, install Git, Python 3.11+ and uv, then run `uv sync --frozen`.

| Question | Try without a GPU or agent | Live requirements |
|---|---|---|
| [When should a search stop?](#stop-a-search) | Replay ten previous runs | Codex ACP for the CPU example |
| [Should I keep this training change?](#compare-training-code) | Recompute two decisions from paired measurements | CUDA, PyTorch, WikiText-103, Codex ACP and Antigravity |
| [Can I trace a draft back to its measurements?](#draft-a-paper) | Export a journal and evidence from a mock run | Antigravity for drafting, optional SCI-Skills guide |
| [Does chilling help predict spring green-up?](#predict-spring-green-up) | Inspect held-out errors and uncertainty | Daymet, PhenoCam, CUDA, Codex ACP, Claude Code and Antigravity |

## Stop a search

A tuning loop often finds a useful setting early and spends the rest of its budget on small
variations. Before enabling early stopping, count the improvements you would have missed.

```bash
python3 scripts/phase10_patience.py
```

Read `lost` alongside the time saved. Stopping after one unsuccessful iteration would have
missed an acceptance in Phase 8. Waiting for two preserved all observed acceptances across
the ten recorded runs. This replay holds the earlier proposals fixed.

**Try it on your task.** Start with the [CPU configuration](../../examples/toy-cpu/researchloop-acp.yaml).
Set a hard budget, choose `budget.no_progress_iterations` from your history and require fresh
paired evidence for promotion. The [live CPU walkthrough](../../README.md#try-phase-10-on-cpu-uses-acp-quota)
uses agent quota. Track total elapsed time, GPU time and final score separately.

**What happened.** In the [two-task GPU pilot](../phase10/RESULTS.md), a combination of
opt-in changes preserved both scores and cut combined elapsed time from 449.55 to 282.21
seconds. Each setting ran once per task. A separate exploration prompt found a better
training configuration at the cost of 85 extra seconds.

**Human decision.** The baseline paused when a proposed acceptance conflicted with review.
Its clock ends there. Inspect the concern before resuming. A statistical concern may justify
another pair within budget. A correctness concern needs an explanation or a fix.

## Compare training code

Give the agents an editable training file, a fixed evaluator and the same time per arm.
In the [WikiText-103 pilot](../phase11/RESULTS.md), Codex proposed changes, Antigravity
edited the code and a separate Codex session reviewed it. Recompute the mean relative
reduction in validation bits per byte (BPB) from the four full pairs.

```bash
python3 - <<'PY'
import json
from pathlib import Path
from statistics import mean

records = json.loads(Path("docs/phase11/paper/evidence.json").read_text())
for decision, pairs in [("D1", [("E5", "E6"), ("E8", "E7")]),
                        ("D2", [("E12", "E13"), ("E15", "E14")])]:
    gains = []
    for ref_id, cand_id in pairs:
        ref, cand = records[ref_id], records[cand_id]
        assert ref["arm"] == "ref" and cand["arm"] == "cand"
        assert ref["budget_seconds"] == cand["budget_seconds"] == 300
        a, b = ref["metrics"], cand["metrics"]
        assert a["seed"] == b["seed"]
        gains.append(100 * (1 - b["val_bpb"] / a["val_bpb"]))
    print(decision, records[decision]["final"], f"{mean(gains):+.2f}%")
PY
```

| Recorded decision | Mean reduction | Interpretation |
|---|---:|---|
| D1 · accept | 8.80% | The joint position and optimizer changes helped under this clock. Their individual contributions remain unknown. |
| D2 · reject | 0.20% | Against the retained revision, the estimate missed the 0.5% threshold and the interval included zero. The effect remains uncertain. |

**Try it on your task.** Follow the [training guide](../phase11/README.md#start-a-fresh-run)
to initialize a separate repository. Keep the metric, input data and evaluator fixed. Watch
`researchloop journal -c "$cfg" --watch -o JOURNAL.md` in another terminal with the same
configuration. Compare each candidate with its freshly trained reference. The published
[patches](../phase11/changes) let you inspect the exact edits even if a new agent proposes others.

**Human decision.** Neither iteration needed adjudication. If a future run pauses, check
the diff, constraints and reviewer findings before overriding a decision. These results
cover validation on one GPU and two full pairs per edit. Reserve unseen data for a later test.

## Draft a paper

Start with a local smoke run. This exercises the journal and evidence export without calling
a model. The mock run is useful for checking the files and carries no scientific claim.

```bash
demo=$(mktemp -d)
examples/setup_example.sh toy-cpu "$demo/repo"
cfg="$demo/repo/researchloop.yaml"
uv run researchloop run -c "$cfg"
uv run researchloop journal -c "$cfg" -o "$demo/JOURNAL.md"
uv run researchloop paper -c "$cfg" --prepare-only -o "$demo/preview"
ls "$demo/preview"
```

**Use a real study.** Set `cfg` to your actual run configuration and repeat the preview in
a new directory. Inspect the selected text for private material. Supply your own methods
and verified references with `--study`. The [writing guide](../phase11/README.md#draft-from-recorded-evidence)
shows the optional pinned SCI-Skills setup. Removing `--prepare-only` takes a fresh snapshot,
sends selected records to Antigravity and consumes quota. A live run may have advanced.
The writer cannot promote a candidate or submit a paper.

**Human decision.** Check claims against the [evidence](../phase11/paper/evidence.json).
For example, D2 mentions a 9.57% throughput increase against an earlier checkpoint.
The matched pairs average only +0.90%. The [edited English draft](../phase11/paper/manuscript.md)
distinguishes those comparisons. Check citations, uncertainty and attribution before sharing.
[Provenance](../phase11/paper/provenance.json) identifies the writer inputs. It does not
certify subsequent edits or peer review.

## Predict spring green-up

Does adding winter chilling improve estimates of when a deciduous canopy turns green?
The [ecology pilot](../phase12/RESULTS.md) pairs camera observations with daily weather.
Codex proposed a hypothesis, Claude implemented it and Antigravity reviewed the evidence.
Read the [journal](../phase12/JOURNAL.md) to see why the loop kept the first change.

**Check the result offline.** Recompute site-balanced errors from the geographic cell summaries.
A positive gain means fewer days of absolute error than heat accumulation alone.

```bash
python3 - <<'PY'
import json
from pathlib import Path
cells = json.loads(Path("docs/phase12/cells.json").read_text())
joint = [c for c in cells if c["split"] == "joint"]
sites = sum(c["sites"] for c in joint)
mae = {m: sum(c["sites"] * c["mae"][m] for c in joint) / sites for m in joint[0]["mae"]}
for model, days in mae.items():
    print(model, round(days, 2), "gain", round(mae["heat"] - days, 2))
PY
```

In new cells and later years, the retained model reduced error from 11.31 to 6.46 days.
Dropping chilling changed just one of 42 predictions. The retained model still predicted
green-up 5.25 days early on average. The evidence supports using day length in this model.
Whether warm winters delay green-up remains unresolved.

**Human decision.** Choose the biological endpoint and reserve locations and years before
search. Lock the model before scoring them. Review whether day length is acting as a proxy
for the calendar or latitude. The [run guide](../phase12/README.md) covers inputs, CUDA
timing, transfer scoring and the [English manuscript](../phase12/paper/manuscript.md).
