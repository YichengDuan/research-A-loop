# Phase 11 · Two autonomous training changes on WikiText-103

> **Workflow demonstration.** Two matched pairs per edit illustrate a decision rule on one GPU. Test performance and the individual contributions of the edits remain unknown.
>
> [English](../use-cases/README.md#compare-training-code) · [简体中文](../use-cases/README_ZH.md#训练代码改完后要不要保留) · [Writing demo](../use-cases/README.md#draft-a-paper) · [写作示范](../use-cases/README_ZH.md#怎样从实验记录写出可核查的英文初稿)

See the [edited English writing sample](paper/manuscript.md), [frozen evidence](paper/evidence.json) and
[writer provenance](paper/provenance.json). The provenance hashes identify the inputs to
Antigravity. The manuscript includes subsequent editorial corrections and remains a draft.

ResearchLoop retained the first revision. Across two matched 300-second runs, the combined
position and optimizer changes reduced validation bits per byte (BPB) by **8.80%**. A second
change to the rotary implementation improved the mean by **0.20%**. The loop rejected it.
Lower BPB is better. The [protocol and reproduction guide](README.md) describes the task.

The initial baseline trained 10,942,720 parameters from scratch on an RTX 3070 Ti and reached
1.69320 BPB at seed 11000. The accepted model has 10,844,416 parameters. The paired comparisons
below retrained the reference at each seed. All scored runs passed the recorded constraints.

| Iteration | Seconds per arm | Seed | Reference BPB | Candidate BPB | Relative improvement |
|---|---:|---:|---:|---:|---:|
| 1 | 60 | 2234263952 | 2.01349 | 1.75144 | +13.01% |
| 1 | 300 | 2148195219 | 1.69688 | 1.54856 | +8.74% |
| 1 | 300 | 1410952292 | 1.71968 | 1.56748 | +8.85% |
| 2 | 60 | 1623738733 | 1.77329 | 1.78719 | −0.78% |
| 2 | 300 | 2565979320 | 1.56226 | 1.55579 | +0.41% |
| 2 | 300 | 3718527115 | 1.54721 | 1.54728 | −0.005% |

## What the loop decided

1. **Accept `f6809fb`.** The first [change](changes/01-training.patch) replaced learned
   absolute positions with RoPE and changed AdamW, matrix weight decay and the learning
   rate schedule. Mean paired throughput fell 26.05% despite the BPB improvement.
   The 97.5% per-look interval for mean relative BPB improvement was +7.40% to +10.19%,
   using only these two pairs. The reviewer approved the joint change. Individual effects
   remain unidentified.
2. **Reject `fdab192`.** The second [change](changes/02-packed-rope.patch) packed the query
   and key rotations and used a shared compiled training helper. Its reference was the
   first accepted revision. The 97.5% per-look interval was −0.75% to +1.16%, using pooled
   variance. The test returned `continue`. The acquisition policy ended measurement after
   two pairs, the mean missed the 0.5% threshold and the reviewer opposed promotion.
   This leaves the effect uncertain. The 9.57% throughput figure in the decision compares
   one candidate run with an earlier checkpoint. Matched throughput changed by +3.83%
   and −2.04%, averaging **+0.90%**. Compiler caches were not isolated.

## Scope and artifacts

The two-iteration cap ended the run after 3,680.7 elapsed seconds and 3,010.9 GPU seconds.
There were seven research agent calls. Writing used separate calls. Codex proposed the
changes, Antigravity implemented them, and a separate Codex session reviewed each revision.
No decision needed human intervention. A brief operator pause changed reporting language
to English after the first implementation. Original responses remain in the local database.

The selected checkpoint is the first full measurement of iteration one (seed 2148195219).
Its SHA-256 is `921217a3ef6b3d18df212219c4a694bf3c6500f239cbe04b6f83866d59e9949e`.
Reload and CPU generation succeeded. Samples contain recognizable English fragments and
frequent incoherence. Weights, raw transcripts and the full task Git history stay local.
The task repository has its own commit IDs. Apply the patches in order to the baseline
in a fresh copy to reconstruct its model sources. Both reconstructed files were checked
byte for byte against the corresponding task commits.

```bash
tmp=$(mktemp -d)
cp examples/mini-gpt/train.py "$tmp/"
git -C "$tmp" apply "$PWD/docs/phase11/changes/01-training.patch"
# The file now matches the retained revision. Apply the next patch only to inspect iteration two.
git -C "$tmp" apply "$PWD/docs/phase11/changes/02-packed-rope.patch"
```

These are exploratory validation results on one GPU. The interval rule covers planned looks
within each comparison. Adaptive selection, reused validation data and two seeds limit
generalization. Longer training, unseen test performance and comparisons with other search
systems remain unmeasured.
