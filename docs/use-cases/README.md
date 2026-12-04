# ResearchLoop use cases

[English](README.md) · [简体中文](README_ZH.md) · [Project](../../README.md)

These four demonstrations teach you how to read a run, check a decision and spot an
overstated claim. The numbers describe individual examples. They cannot establish a
general performance advantage or a biological mechanism. The sample manuscripts illustrate
how to trace prose to records. Neither sample has undergone academic peer review.

Run the commands from the repository root. Once dependencies are installed, all four
exercises work offline without a GPU or agent quota. Use Python 3.11+. The writing exercise
also needs Git and uv. Run `uv sync --frozen` first. Logs, evidence and sample manuscripts
stay in English so both guides refer to the same records.

| Exercise | What to check | For a live run |
|---|---|---|
| [Replay a stopping rule](#stop-a-search) | Which accepted changes would you lose? | Codex ACP for the CPU example |
| [Compare training edits](#compare-training-code) | Were the seeds and time budgets matched? | CUDA, PyTorch, WikiText-103, Codex ACP and Antigravity |
| [Audit a sample manuscript](#draft-a-paper) | Does the sentence use the right reference? | Antigravity for writing, optional SCI-Skills guide |
| [Evaluate a canopy model](#predict-spring-green-up) | Does a smaller error explain the mechanism? | PhenoCam, Daymet, CUDA, PyTorch, Codex ACP, Claude Code and Antigravity |

## Stop a search

[English](README.md#stop-a-search) · [简体中文](README_ZH.md#什么时候该停止搜索)

Replay ten recorded runs. In the output, `k` is the number of consecutive iterations
without an improvement allowed before stopping. Read `lost` alongside the time saved.

```bash
python3 scripts/phase10_patience.py
```

**What to look for.** At `k=1`, the replay misses one Phase 8 acceptance. At `k=2`, it
preserves every recorded acceptance. Replay assumes earlier proposals stay fixed. A live
agent may choose a different path.

In a separate [two-task example](../phase10/RESULTS.md), several settings changed together.
Combined elapsed time fell from 449.55 to 282.21 seconds with unchanged final scores. Each
setting ran once per task. The training baseline clock stopped at a review pause. These
runs cannot isolate the savings from early stopping.

**Where judgment matters.** Inspect the reason for a pause. Another measurement may help
resolve statistical uncertainty. A correctness concern needs investigation. To try the
[CPU walkthrough](../../README.md#try-phase-10-on-cpu-uses-acp-quota), set a budget and
choose `budget.no_progress_iterations` in the [configuration](../../examples/toy-cpu/researchloop-acp.yaml).

## Compare training code

[English](README.md#compare-training-code) · [简体中文](README_ZH.md#训练代码改完后要不要保留)

In the [WikiText-103 example](../phase11/RESULTS.md), Codex proposed changes, Antigravity
edited the training file and another Codex session reviewed it. Recompute the relative
reduction in validation bits per byte (BPB) for each matched pair, then average the two
reductions for each edit. Lower BPB is better.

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

| Recorded decision | Mean reduction | How to read it |
|---|---:|---|
| D1 · accept | 8.80% | Several changes ran together. Their individual contributions remain unknown. |
| D2 · reject | 0.20% | The estimate missed the 0.5% threshold and the interval included zero. The effect remains uncertain. |

**Where judgment matters.** Each edit had two full pairs on one GPU. The test split was
unused. Neither decision required an operator. If a future run pauses at `needs_human`,
inspect the [diff](../phase11/changes), constraints and review before overriding it.
The [training guide](../phase11/README.md#start-a-fresh-run) uses a separate repository.
Keep the evaluator fixed and follow decisions in another terminal with
`researchloop journal -c "$cfg" --watch -o JOURNAL.md`.

## Draft a paper

[English](README.md#draft-a-paper) · [简体中文](README_ZH.md#怎样从实验记录写出可核查的英文初稿)

Use a mock CPU run to create an English journal and export an evidence snapshot. The
preview writes `evidence.json` and `provenance.json`. It makes no model call.

```bash
demo=$(mktemp -d)
examples/setup_example.sh toy-cpu "$demo/repo"
cfg="$demo/repo/researchloop.yaml"
uv run researchloop run -c "$cfg"
uv run researchloop journal -c "$cfg" -o "$demo/JOURNAL.md"
uv run researchloop paper -c "$cfg" --prepare-only -o "$demo/preview"
ls "$demo/preview"
```

**What to look for.** Open the [English writing example](../phase11/paper/manuscript.md)
and find the throughput comparison. Decision D2 in the [records](../phase11/paper/evidence.json)
reports a 9.57% increase against an earlier checkpoint. Matching seeds gives a mean of
only 0.90%. A valid source link alone cannot tell you which comparison answers the question.

**Where judgment matters.** Check the reference, citations and uncertainty. The
[provenance record](../phase11/paper/provenance.json) tracks writer inputs. Agent review
does not count as academic peer review.

For live writing, point `cfg` at your run and preview in a fresh directory. Check for private
text. Supply methods and verified references with `--study` and optionally a guide with
`--skill`. See the [writing setup](../phase11/README.md#draft-from-recorded-evidence).
Removing `--prepare-only` takes a new snapshot, sends selected records to Antigravity
and uses quota. A live run can advance between exports. Writing leaves experiment decisions
unchanged and submits nothing.

## Predict spring green-up

[English](README.md#predict-spring-green-up) · [简体中文](README_ZH.md#冷量能解释森林返青吗)

Use this [plant phenology example](../phase12/RESULTS.md) to practice separating prediction
from explanation. Codex proposed changes, Claude implemented them and Antigravity reviewed
them. The [journal](../phase12/JOURNAL.md) records the decisions.

Recompute mean absolute error from the geographic cell summaries. Weight each cell by its
number of sites. A positive gain means fewer days of error than heat accumulation alone.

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

**What to look for.** The joint holdout contains 42 site-years in six geographic cells.
Error was 11.31 days for heat alone and 6.46 days for the retained model. The retained
model predicted green-up 5.25 days early on average. Removing chilling and refitting
changed just one prediction (error 6.52 days).

**Where judgment matters.** Reserve years and locations before search and lock the model
before scoring them. Day length tracks both date and latitude. This small example cannot
establish whether warm winters delay green-up. See the [run guide](../phase12/README.md),
[data credits](../phase12/CREDITS.md) and [English writing example](../phase12/paper/manuscript.md).
