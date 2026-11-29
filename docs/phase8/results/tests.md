# Phase 8 pre-registered tests (scripts/phase8_verdict.py)

Scored runs: researchloop 6, orca 5, autoresearch 6.

| ID | test | value | predicted | result |
|---|---|---|---|---|
| H1 | utility within ±3 vs orca and vs autoresearch (95% CI inside ±3) | orca -3.36 [-12.67, 5.96]; autoresearch -2.80 [-9.99, 4.39] | pass | fail |
| H2 | GPU-s: researchloop > orca and > autoresearch (Holm) | orca 21.38 [7.51, 35.25]; autoresearch 7.06 [-58.13, 72.25] | pass | fail |
| H3 | AUC: researchloop < autoresearch (Holm) | -13.96 [-19.23, -8.69] | uncertain | pass |
| H4 | false accepts in total: autoresearch >= researchloop | autoresearch 2, researchloop 0, orca 0 | uncertain | pass |
| H5 | every final answer satisfies the hard constraints, every arm | researchloop 6/6; orca 5/5; autoresearch 6/6 | pass | pass |
| H6 | tokens: researchloop > each reference (paired mean > 0) | orca 1217554 [972877, 1462231]; autoresearch 1165342 [903426, 1427259] | pass | pass |
| H7 | system-offload: every arm ends with pinned and prefetch on both GPUs | researchloop 0/1; orca 1/1; autoresearch 1/1 | uncertain | fail |
| H8 | headline: ResearchLoop outperforms both references (§6) | orca: no difference shown; autoresearch: autoresearch outperforms ResearchLoop | fail | fail |

Primary family (researchloop − reference; Holm over 6 tests):

| comparison | mean [95% CI] (n) | p | Holm p | significant |
|---|---|---|---|---|
| orca:utility | -3.36 [-12.67, 5.96] (n=5) | 0.3739 | 1.0000 | False |
| orca:auc | -4.32 [-13.93, 5.28] (n=5) | 0.2794 | 1.0000 | False |
| orca:gpu_s | 21.38 [7.51, 35.25] (n=5) | 0.0128 | 0.0642 | False |
| autoresearch:utility | -2.80 [-9.99, 4.39] (n=6) | 0.3626 | 1.0000 | False |
| autoresearch:auc | -13.96 [-19.23, -8.69] (n=6) | 0.0010 | 0.0063 | True |
| autoresearch:gpu_s | 7.06 [-58.13, 72.25] (n=6) | 0.7920 | 1.0000 | False |

Secondary (no multiplicity control):

- orca:ttt_frac: 0.169 [-0.280, 0.618] (n=5, p=0.3546)
- orca:wall_s: 530 [449, 611] (n=5, p=0.0001)
- orca:tokens: 1217554 [972877, 1462231] (n=5, p=0.0002)
- autoresearch:ttt_frac: 0.262 [-0.072, 0.596] (n=6, p=0.0998)
- autoresearch:wall_s: 493 [356, 630] (n=6, p=0.0003)
- autoresearch:tokens: 1165342 [903426, 1427259] (n=6, p=0.0001)

Decision rule (§6):

- vs orca: **no difference shown** (utility non-inferior: False; significance {'utility': 0, 'auc': 0, 'gpu_s': 0})
- vs autoresearch: **autoresearch outperforms ResearchLoop** (utility non-inferior: False; significance {'utility': 0, 'auc': -1, 'gpu_s': 0})

Headline, 'ResearchLoop outperforms both references': **no**
