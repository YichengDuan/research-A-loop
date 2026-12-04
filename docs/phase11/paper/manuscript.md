# Writing sample · Comparing two training edits on WikiText-103

> **Manuscript demonstration.** This example shows how to connect generated prose to run records. This sample has not undergone academic peer review. Two matched pairs per edit illustrate a decision rule on one GPU. Test performance and the individual contributions of the edits remain unknown.
>
> [English](../../use-cases/README.md#draft-a-paper) · [简体中文](../../use-cases/README_ZH.md#怎样从实验记录写出可核查的英文初稿)

Run `phase11-20261203-191251-d6bf` · Recorded status `stopped` · [Evidence](evidence.json)

Antigravity drafted this manuscript using the [SCI-Skills manuscript expert](https://github.com/DT-wanf/SCI-Skills/tree/dbb59f586d9d9763813a1884b4dbdc77916abb43/skills/sci-skills-manuscript-writing). Codex checked the paired results against the run records and edited the statistical wording, timing details and checkpoint description. The draft remains provisional and needs author review.

## Abstract

We tested whether automated edits could reduce language modeling loss under a fixed training budget. Paired controls helped account for variation in seeds and throughput. We report a two-iteration feasibility pilot on byte-level WikiText-103 trained from scratch for 300 seconds on one GPU. Candidate edits were evaluated against fresh seed-matched references using a two-look paired t rule. Acceptance required passing correctness and memory constraints, at least 0.50% mean validation bits-per-byte reduction, and a positive lower endpoint of the two-sided 97.5% interval. In iteration one, combining rotary position embeddings, fused AdamW with selective weight decay, and a warmup-plateau-cosine schedule reduced validation bits per byte by a paired mean of 8.80% across two full pairs (97.5% interval 7.40% to 10.19%) and was accepted, retaining revision f6809fb. In iteration two, a packed compiled rotary kernel yielded a 0.20% paired mean change across two full pairs (interval -0.75% to 1.16%) with an inconclusive continue verdict and was rejected. All measured candidates passed the recorded correctness and memory checks. Individual contributions and held-out test performance remain unknown. [Evidence 1](#note-1)

## Introduction

Time-budgeted language modeling from scratch creates tight trade-offs between learning efficiency and hardware throughput. Transformer decoders are the standard autoregressive architecture, and WikiText-103 is a common benchmark corpus. Under short single-GPU budgets, however, edits to training code can alter both per-step convergence and step speed. Comparing candidate edits against stale single-seed baselines risks confounding real algorithmic gains with initialization noise, sampling variance, or throughput drift. [B1](#source-b1) [B2](#source-b2) [B3](#source-b3) [Evidence 2](#note-2)

We report a two-iteration feasibility pilot of automated code search on byte-level WikiText-103 under a 300-second single-GPU budget. Automated agents proposed, implemented, and reviewed edits to one training script while a frozen harness ran seed-matched paired comparisons against the incumbent. We record one accepted joint modeling and optimization edit and one rejected kernel compilation edit under strict statistical gating, while separating planned limits from executed runs, validation from withheld test data, and runtime acceptance from attribution studies. [Evidence 3](#note-3)

## Methods

The task used pinned Salesforce WikiText-103 raw v1 train and validation splits encoded as UTF-8 bytes without added delimiters, while the test split was withheld. Training sampled random contiguous 256-byte sequences with next-byte targets. Validation scored reloaded weights across all 1,144,247 next-byte targets in bits per byte (BPB), resetting context every 256 bytes and including the final partial block. The baseline was a six-block pre-normalization Transformer decoder (width 384, six heads, learned positional embeddings, GELU, BF16 autocast, batch size 32, constant 0.0003 AdamW) with 10,942,720 parameters inside the 10 to 30 million limit. [B1](#source-b1) [B2](#source-b2) [B3](#source-b3) [B5](#source-b5) [Evidence 4](#note-4)

Codex proposed hypotheses, Antigravity edited only the training script, a separate Codex session reviewed each candidate, and ResearchLoop scheduled runs and enforced decisions. Every GPU run trained from scratch on one NVIDIA GeForce RTX 3070 Ti. The 300-second clock included model construction, compilation if used, sampling, and synchronized updates, allowing a final-step overrun of up to the larger of 2 seconds and 1% of the budget. Corpus loading, checkpointing, and validation ran outside this clock. Constraints required peak VRAM at or below 7,500 MiB and passing finite-logit and prefix-invariance correctness probes. [Evidence 5](#note-5)

Planned budgets capped execution at two iterations, three full pairs per candidate, 24 agent calls, 4,500 GPU seconds, and 7,200 wall seconds. Each iteration ran a 60-second paired probe before 300-second full pairs, and only full pairs could support acceptance. Paired arms matched iteration, fidelity, attempt, pair index, and seed, though architectural changes can consume randomness differently. We computed relative improvement for each pair as 100 × (reference BPB − candidate BPB) / reference BPB and averaged these percentages. Acceptance required at least two full pairs, passing constraints, at least 0.50% mean improvement, and a positive lower endpoint of the two-sided 97.5% interval across two planned looks (alpha 0.025 per look). Recorded paired verdicts and final decisions governed runtime acceptance, independent of post-hoc ablations, longer runs, test evaluations, or author sign-off. [Evidence 6](#note-6)

## Results

The pilot stopped at its two-iteration limit after seven research agent calls and 3,011 GPU seconds, with both interface checks passing and all recorded constraints satisfied. On a separate initial seed, baseline revision 0e049ce reached 1.6932 BPB across 11,597 steps at 316,666 bytes/s, using 1,686 MiB peak VRAM and 1,402 MiB peak allocated memory. We trained fresh references for the paired comparisons below. [Evidence 7](#note-7)

In iteration one, revision f6809fb replaced learned absolute positions with rotary position embeddings across query and key heads, reducing parameters to 10,844,416. It also adopted fused CUDA AdamW with betas (0.9, 0.95), 0.1 weight decay on two-dimensional weights only, and a time-based schedule warming from 0.0001 to 0.001 over 3.00% of elapsed time, holding to 65.00%, and cosine-decaying to 0.00005. In the 60-second probe, f6809fb reached 1.7514 BPB versus 2.0135 for reference 0e049ce (13.01% improvement), while throughput fell 8.45% (315,240 versus 344,323 bytes/s). [B4](#source-b4) [B5](#source-b5) [Evidence 8](#note-8)

Across two 300-second full pairs, f6809fb scored 1.5486 BPB versus 1.6969 for reference 0e049ce in pair 0 (8.74% improvement) and 1.5675 versus 1.7197 in pair 1 (8.85% improvement). Against fresh paired references, throughput dropped 26.43% in pair 0 (241,394 versus 328,129 bytes/s) and 25.67% in pair 1 (242,576 versus 326,350 bytes/s). On both full pairs, peak VRAM rose from 1,686 to 1,802 MiB and allocated memory rose from 1,402 to 1,510 MiB. [Evidence 9](#note-9)

Across these two full pairs, mean validation BPB improvement was 8.80% with a 97.5% confidence interval of 7.40% to 10.19% using own-pair variance (one degree of freedom). Acquisition stopped with an accept verdict, independent review approved the change, and the final decision accepted revision f6809fb. The retained checkpoint came from the first full candidate measurement (seed 2148195219, 1.5486 BPB). The selection rule used paired evidence and review. A later reference run of the same revision reached 1.5472 BPB at a different seed. [Evidence 10](#note-10)

In iteration two, revision fdab192 branched from f6809fb and packed query and key rotary operations into one shared compiled CUDA helper while keeping eager CPU fallback and identical parameters (10,844,416). In the 60-second probe, fdab192 reached 1.7872 BPB versus 1.7733 for reference f6809fb (a 0.78% regression), with throughput at 285,481 versus 286,083 bytes/s (-0.21%) and peak VRAM down from 1,802 to 1,746 MiB. [Evidence 11](#note-11)

Across two 300-second full pairs, fdab192 achieved 1.5558 BPB versus 1.5623 for fresh reference f6809fb in pair 0 (0.41% improvement) and 1.5473 versus 1.5472 in pair 1 (a 0.005% regression before rounding BPB). Paired throughput rose 3.83% in pair 0 (264,506 versus 254,738 bytes/s) but fell 2.04% in pair 1 (267,230 versus 272,784 bytes/s). On both pairs, peak VRAM fell from 1,802 to 1,746 MiB and allocated memory fell from 1,510 to 1,473 MiB. [Evidence 12](#note-12)

Combining both full pairs produced a 0.20% mean validation BPB improvement with a 97.5% confidence interval of -0.75% to 1.16% using pooled variance (two degrees of freedom, including one from iteration one). Acquisition stopped early before the three-pair ceiling with an inconclusive continue verdict. Because the mean fell below 0.50% and the interval included zero, the reviewer recommended rejection and the final decision rejected fdab192, retaining f6809fb. [Evidence 13](#note-13)

**Recorded measurements**

| ID | Trial | Level | Arm | Pair | Seed | val_bpb | Elapsed s | Status |
|---|---|---|---|---:|---:|---:|---:|---|
| E1 | baseline | — | — | — | 11000 | 1.6932 | 304.922 | succeeded |
| E3 | 1 | 2 | ref | 0 | 2234263952 | 2.01349 | 65.0474 | succeeded |
| E4 | 1 | 2 | cand | 0 | 2234263952 | 1.75144 | 64.9998 | succeeded |
| E5 | 1 | 4 | ref | 0 | 2148195219 | 1.69688 | 305.117 | succeeded |
| E6 | 1 | 4 | cand | 0 | 2148195219 | 1.54856 | 305.545 | succeeded |
| E7 | 1 | 4 | cand | 1 | 1410952292 | 1.56748 | 305.479 | succeeded |
| E8 | 1 | 4 | ref | 1 | 1410952292 | 1.71968 | 304.563 | succeeded |
| E10 | 2 | 2 | ref | 0 | 1623738733 | 1.77329 | 65.4894 | succeeded |
| E11 | 2 | 2 | cand | 0 | 1623738733 | 1.78719 | 66.4369 | succeeded |
| E12 | 2 | 4 | ref | 0 | 2565979320 | 1.56226 | 305.507 | succeeded |
| E13 | 2 | 4 | cand | 0 | 2565979320 | 1.55579 | 306.414 | succeeded |
| E14 | 2 | 4 | cand | 1 | 3718527115 | 1.54728 | 306.348 | succeeded |
| E15 | 2 | 4 | ref | 1 | 3718527115 | 1.54721 | 304.998 | succeeded |

Level 2 used 60 seconds per arm. Level 4 and the initial baseline used 300 seconds. Elapsed time includes evaluation and process overhead. Pair indices start at zero. A dash denotes a missing or inapplicable field.

## Discussion

In the first comparison the model learned more from fewer training bytes within the same 300-second budget. Revision f6809fb improved validation BPB while processing 26.05% fewer bytes per second on average across the two matched pairs. Because rotary embeddings, tuned AdamW settings, and the learning-rate schedule changed together, this experiment cannot isolate each component's contribution. Controlled component ablations are needed for attribution, outside the runtime acceptance rule. [B4](#source-b4) [B5](#source-b5) [Evidence 14](#note-14)

Iteration two illustrates why paired references are essential for throughput as well as loss. Revision fdab192 reduced peak VRAM by 56 MiB, and review noted a 9.57% throughput increase relative to the historical iteration-one checkpoint. Across the two fresh pairs, the mean relative throughput gain was only 0.90%. The unchanged reference f6809fb processed 241,394 bytes/s in the first full pair of iteration one and 254,738 and 272,784 bytes/s in iteration two. Relying on historical checkpoints would have overstated the speed benefit of compilation. [Evidence 15](#note-15)

## Limitations

Each iteration decision rested on only two full pairs, yielding one own degree of freedom in iteration one and two pooled degrees of freedom in iteration two, where acquisition stopped before the three-pair ceiling. Reusing the validation split across adaptive search iterations introduces selection bias, and the per-iteration rule does not control search-wide error. The WikiText-103 test split remained withheld, and neither longer horizons nor competing research systems were tested. [Evidence 16](#note-16)

Compiler caches were not isolated between measurements, so lazy compilation costs in iteration two could differ between initial and cached runs. Independent checks verified eager CPU forward and backward equivalence for fdab192, leaving compiled CUDA numerical equivalence untested. In addition, the prefix-invariance probe does not prove full causal soundness, the proposed per-head query-key normalization follow-up remains unexecuted, and human author review of this provisional draft is pending. [Evidence 17](#note-17)

## Conclusion

This two-iteration pilot demonstrated end-to-end paired code search on a single GPU with zero run failures and retained revision f6809fb after an 8.80% paired validation BPB reduction over 0e049ce. A follow-up packed compiled rotary kernel in fdab192 produced an inconclusive 0.20% paired mean change and was rejected. Establishing component attribution, compiled CUDA numerical equivalence, longer-horizon scaling, and withheld test-set generalization requires controlled follow-up experiments beyond this pilot. [Evidence 18](#note-18)

## References

<a id="source-b1"></a>**B1** Merity S, Xiong C, Bradbury J, Socher R. Pointer Sentinel Mixture Models. [arXiv:1609.07843](https://arxiv.org/abs/1609.07843).

<a id="source-b2"></a>**B2** Vaswani A et al. Attention Is All You Need. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762).

<a id="source-b3"></a>**B3** Salesforce AI Research. [WikiText, wikitext-103-raw-v1, pinned dataset revision](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1).

<a id="source-b4"></a>**B4** Su J et al. RoFormer: Enhanced Transformer with Rotary Position Embedding. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864).

<a id="source-b5"></a>**B5** Loshchilov I, Hutter F. Decoupled Weight Decay Regularization. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).

## Evidence index

Full records are preserved in [evidence.json](evidence.json).


<a id="note-1"></a>**1** · Abstract · [RUN](#source-run) [PROTOCOL](#source-protocol) [I1](#source-i1) [D1](#source-d1) [I2](#source-i2) [D2](#source-d2)

<a id="note-2"></a>**2** · Introduction · [METHODS](#source-methods) [PROTOCOL](#source-protocol) [B1](#source-b1) [B2](#source-b2) [B3](#source-b3)

<a id="note-3"></a>**3** · Introduction · [METHODS](#source-methods) [PROTOCOL](#source-protocol) [RUN](#source-run)

<a id="note-4"></a>**4** · Methods · [METHODS](#source-methods) [PROTOCOL](#source-protocol) [B1](#source-b1) [B2](#source-b2) [B3](#source-b3) [B5](#source-b5)

<a id="note-5"></a>**5** · Methods · [METHODS](#source-methods) [PROTOCOL](#source-protocol) [A1](#source-a1) [A2](#source-a2) [A3](#source-a3) [E1](#source-e1)

<a id="note-6"></a>**6** · Methods · [METHODS](#source-methods) [PROTOCOL](#source-protocol) [RUN](#source-run)

<a id="note-7"></a>**7** · Results · [RUN](#source-run) [E1](#source-e1) [E2](#source-e2) [E9](#source-e9) [I1](#source-i1) [I2](#source-i2)

<a id="note-8"></a>**8** · Results · [I1](#source-i1) [E3](#source-e3) [E4](#source-e4) [B4](#source-b4) [B5](#source-b5)

<a id="note-9"></a>**9** · Results · [E5](#source-e5) [E6](#source-e6) [E7](#source-e7) [E8](#source-e8)

<a id="note-10"></a>**10** · Results · [I1](#source-i1) [D1](#source-d1) [A3](#source-a3) [RUN](#source-run) [E15](#source-e15)

<a id="note-11"></a>**11** · Results · [I2](#source-i2) [A5](#source-a5) [E10](#source-e10) [E11](#source-e11)

<a id="note-12"></a>**12** · Results · [E12](#source-e12) [E13](#source-e13) [E14](#source-e14) [E15](#source-e15)

<a id="note-13"></a>**13** · Results · [I2](#source-i2) [D2](#source-d2) [A6](#source-a6) [RUN](#source-run)

<a id="note-14"></a>**14** · Discussion · [I1](#source-i1) [A3](#source-a3) [B4](#source-b4) [B5](#source-b5) [METHODS](#source-methods)

<a id="note-15"></a>**15** · Discussion · [I2](#source-i2) [A6](#source-a6) [METHODS](#source-methods) [E6](#source-e6) [E12](#source-e12) [E15](#source-e15) [E13](#source-e13) [E14](#source-e14)

<a id="note-16"></a>**16** · Limitations · [METHODS](#source-methods) [PROTOCOL](#source-protocol) [I1](#source-i1) [I2](#source-i2)

<a id="note-17"></a>**17** · Limitations · [METHODS](#source-methods) [I2](#source-i2) [A6](#source-a6) [RUN](#source-run)

<a id="note-18"></a>**18** · Conclusion · [RUN](#source-run) [D1](#source-d1) [D2](#source-d2) [METHODS](#source-methods)

### Source records

<a id="source-run"></a>**RUN** Run status and selected revision

<a id="source-protocol"></a>**PROTOCOL** Recorded protocol

<a id="source-i1"></a>**I1** Iteration 1 · ACCEPT

<a id="source-i2"></a>**I2** Iteration 2 · REJECT

<a id="source-a1"></a>**A1** codex · hypothesize · succeeded

<a id="source-a2"></a>**A2** antigravity · implement · succeeded

<a id="source-a3"></a>**A3** codex · review · succeeded

<a id="source-a4"></a>**A4** codex · hypothesize · succeeded

<a id="source-a5"></a>**A5** antigravity · implement · succeeded

<a id="source-a6"></a>**A6** codex · review · succeeded

<a id="source-a7"></a>**A7** codex · decide · succeeded

<a id="source-d1"></a>**D1** Iteration 1 · ACCEPT → ACCEPT

<a id="source-d2"></a>**D2** Iteration 2 · REJECT → REJECT

<a id="source-e1"></a>**E1** phase11-20261203-191251-d6bf-baseline · 0e049ce10c87b4fe36798d2442b34c218590bd22

<a id="source-e2"></a>**E2** phase11-20261203-191251-d6bf-it1-val-interface · f6809fb77fa997111e6c28ff1aedcfe8feb28888

<a id="source-e3"></a>**E3** phase11-20261203-191251-d6bf-it1-r0-L2-p0-ref · 0e049ce10c87b4fe36798d2442b34c218590bd22

<a id="source-e4"></a>**E4** phase11-20261203-191251-d6bf-it1-r0-L2-p0-cand · f6809fb77fa997111e6c28ff1aedcfe8feb28888

<a id="source-e5"></a>**E5** phase11-20261203-191251-d6bf-it1-r0-L4-p0-ref · 0e049ce10c87b4fe36798d2442b34c218590bd22

<a id="source-e6"></a>**E6** phase11-20261203-191251-d6bf-it1-r0 · f6809fb77fa997111e6c28ff1aedcfe8feb28888

<a id="source-e7"></a>**E7** phase11-20261203-191251-d6bf-it1-r0-L4-p1-cand · f6809fb77fa997111e6c28ff1aedcfe8feb28888

<a id="source-e8"></a>**E8** phase11-20261203-191251-d6bf-it1-r0-L4-p1-ref · 0e049ce10c87b4fe36798d2442b34c218590bd22

<a id="source-e9"></a>**E9** phase11-20261203-191251-d6bf-it2-val-interface · fdab19241e03158a881eb077139aaefeed71dd87

<a id="source-e10"></a>**E10** phase11-20261203-191251-d6bf-it2-r0-L2-p0-ref · f6809fb77fa997111e6c28ff1aedcfe8feb28888

<a id="source-e11"></a>**E11** phase11-20261203-191251-d6bf-it2-r0-L2-p0-cand · fdab19241e03158a881eb077139aaefeed71dd87

<a id="source-e12"></a>**E12** phase11-20261203-191251-d6bf-it2-r0-L4-p0-ref · f6809fb77fa997111e6c28ff1aedcfe8feb28888

<a id="source-e13"></a>**E13** phase11-20261203-191251-d6bf-it2-r0 · fdab19241e03158a881eb077139aaefeed71dd87

<a id="source-e14"></a>**E14** phase11-20261203-191251-d6bf-it2-r0-L4-p1-cand · fdab19241e03158a881eb077139aaefeed71dd87

<a id="source-e15"></a>**E15** phase11-20261203-191251-d6bf-it2-r0-L4-p1-ref · f6809fb77fa997111e6c28ff1aedcfe8feb28888

<a id="source-methods"></a>**METHODS** Operator-supplied methods
