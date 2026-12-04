# Phase 11 · Open training on WikiText

> **Workflow demonstration.** Two matched pairs per edit illustrate a decision rule on one GPU. Test performance and the individual contributions of the edits remain unknown.
>
> [English](../use-cases/README.md#compare-training-code) · [简体中文](../use-cases/README_ZH.md#训练代码改完后要不要保留) · [Writing demo](../use-cases/README.md#draft-a-paper) · [写作示范](../use-cases/README_ZH.md#怎样从实验记录写出可核查的英文初稿)

See the [first two iterations](RESULTS.md) for paired measurements and the exact candidate changes.

This pilot asks whether ResearchLoop can improve a small language model under a fixed
training clock. The [editable baseline](../../examples/mini-gpt/train.py) starts from random
weights. The coordinator chooses hypotheses, Antigravity edits the training code, and a
separate Codex session reviews changes. The operator sets the task and adjudicates pauses.
The writing session has no role in deciding which candidate to keep.

## Protocol

See the [task interface](../../examples/mini-gpt/README.md), [frozen evaluator](../../examples/mini-gpt/bench/run.py),
[settings](../../examples/mini-gpt/researchloop.yaml) and [study description and references](study.json).
The data come from [Salesforce WikiText](https://huggingface.co/datasets/Salesforce/wikitext).
The preparation script fetches only the raw training and validation splits from a fixed revision.
Observe the dataset's attribution and licensing terms when sharing derivatives.

Each arm starts from scratch, runs against the clock, saves code and weights, reloads them
and measures validation bits per byte. Lower is better. The 60-second comparison provides
early evidence. Acceptance requires full 300-second measurements against a freshly trained
reference, at least two pairs, passing constraints and independent review. The short comparison
cannot reliably prune until the fidelity model has enough history. Each pair shares a seed.
Reuse of older short runs is disabled to keep paired seeds aligned.

The first campaign allows two hypotheses. Its GPU and elapsed budgets are checked at decision
boundaries. This is a pilot with reused validation data. A longer retraining study, unseen test
evaluation, and matched comparisons against other agents remain separate experiments.

## Start a fresh run

Install ResearchLoop, sign in to `codex-acp` and `agy`, and provide a CUDA PyTorch interpreter
with BF16 support. From the repository root, set `TORCH_PYTHON` and `GPU_UUID` to your local
values. Commands below use a fresh directory. Data, checkpoints, ACP transcripts and Git worktrees
stay there. The initializer checks the corpus hashes and creates a separate task repository.

```bash
root=$(mktemp -d "$HOME/rlbench11.XXXXXX")
uv run --no-project --with pyarrow==26.0.1 python examples/mini-gpt/bench/prepare.py "$root/data"
uv run python scripts/phase11_init.py "$root" --python "$TORCH_PYTHON" --gpu "$GPU_UUID"
cfg="$root/repo/researchloop.yaml"
uv run researchloop doctor -c "$cfg"
uv run researchloop run -c "$cfg"
```

In another terminal use the same root and config. The English journal refreshes every five seconds and
exits on pause, failure or completion. Restart it after resuming. It includes reported reasons,
review findings, measurements and overrides. Live minibatch loss is displayed separately.
The SQLite database and local ACP transcripts retain more detail. On a paused run,
`researchloop resume --report-language English` records a preference for subsequent turns.
The saved experiment configuration and original replies remain intact.

```bash
uv run researchloop journal -c "$cfg" -o "$root/JOURNAL.md" --watch
uv run researchloop report -c "$cfg" -o "$root/report.md"
```

For `needs_human`, inspect the latest decision and review. If the step is blocked by provider
availability, restore service and resume the same step. At DECIDE, record an explicit decision
and rationale with `researchloop resume --decision ... --note ...`. Preserve the incumbent
when evidence or correctness is unresolved. Keep the original pause in the record.

For inference select the retained full measurement's artifact directory from the run report.
Use only trusted artifacts because the command imports the saved model code.

```bash
"$TORCH_PYTHON" examples/mini-gpt/bench/sample.py "$root/state/artifacts/$EXPERIMENT_ID" "The history of"
```

## Draft from recorded evidence

`researchloop paper` takes one consistent read-only snapshot. It can run during training.
The first command below prepares an inspectable local evidence file without calling an agent.
The second takes a new snapshot and sends it to Antigravity over ACP. It consumes separate
quota and writes a local English draft. Use a fresh output directory for every export.
The live run may advance between these commands. Check the data before sending. Research text, results, hypotheses, errors and supplied notes
can contain private information. Full configuration, credentials from harness settings and
raw transcripts are excluded from the input by construction.

```bash
git clone --filter=blob:none --no-checkout https://github.com/DT-wanf/SCI-Skills.git "$root/sci"
git -C "$root/sci" sparse-checkout set skills/sci-skills-manuscript-writing
git -C "$root/sci" checkout --detach dbb59f586d9d9763813a1884b4dbdc77916abb43
export RL_PAPER_SKILL="$root/sci/skills/sci-skills-manuscript-writing"
uv run researchloop paper -c "$cfg" --study docs/phase11/study.json --prepare-only -o "$root/preview"
uv run researchloop paper -c "$cfg" --study docs/phase11/study.json -o "$root/paper"
```

Both `--study` and `--skill` (also `RL_PAPER_SKILL`) are optional. For another experiment,
supply its own methods and verified bibliography. The pilot uses the standalone
[SCI-Skills manuscript expert](https://github.com/DT-wanf/SCI-Skills/tree/dbb59f586d9d9763813a1884b4dbdc77916abb43/skills/sci-skills-manuscript-writing).
ResearchLoop passes the guide, its required reference texts and schemas to a separate
Antigravity session. It requests no tools, denies ACP permission requests and never invokes
skill scripts. The host agent's own execution settings still apply. A generic guide supplies
only its SKILL.md text. Without a guide the writer uses the built-in manuscript structure.

The export includes the following files.

| File | Purpose |
|---|---|
| `manuscript.md` | English draft with paragraph sources and a measurement table rendered from recorded metrics |
| `evidence.json` | Source IDs, settings, measurements, agent summaries and decisions |
| `provenance.json` | Snapshot, prompt and guide hashes, writer identity and available usage |
| `response.json` | Structured writer response retained for inspection |
| `audit.md` | Claim checks and open issues from the SCI-Skills expert |
| `expert-result.yaml` | Provisional expert result under contract 1.0 |

The last two files require the SCI-Skills expert. The renderer rejects unknown paragraph
source IDs. Source existence alone cannot verify the interpretation. Check every claim,
attribution, uncertainty statement and proposed explanation before reuse. No stage advances
automatically. Nothing is submitted or published.
