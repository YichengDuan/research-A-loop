# Phase 6 offline replay on real decision states

Not causal evidence: a replay re-decides at recorded states; it has no observations for actions that were not taken.

| policy | overlay | runs | decisions | agreement with recorded | most common changes |
|---|---|---|---|---|---|
| recorded | `null` | 8 | 127 | 100% | - |
| iterated-c0 | `{"stats": {"alpha": 0.0708}}` | 8 | 127 | 100% | - |
| iterated-c1 | `{"stats": {"alpha": 0.1299}}` | 8 | 127 | 100% | - |
| iterated-c2 | `{"stats": {"alpha": 0.0693}}` | 8 | 127 | 100% | - |
| iterated-c6 | `{"stats": {"alpha": 0.07500000000000001}}` | 8 | 127 | 100% | - |
| iterated-c5 | `{"fidelity": {"min_pairs_for_model": 1}, "stats": {"alpha": 0.11250000000000002, "min_df_accept": 2}}` | 8 | 127 | 100% | - |
| iterated-c7 | `{"stats": {"alpha": 0.0851}}` | 8 | 127 | 100% | - |
| iterated-c8 | `{"stats": {"alpha": 0.25312500000000004}}` | 8 | 127 | 100% | - |
| iterated-c9 | `{"stats": {"alpha": 0.1032}}` | 8 | 127 | 100% | - |
