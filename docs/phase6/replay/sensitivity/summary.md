# Phase 6 offline replay on real decision states

Not causal evidence: a replay re-decides at recorded states; it has no observations for actions that were not taken.

| policy | overlay | runs | decisions | agreement with recorded | most common changes |
|---|---|---|---|---|---|
| recorded | `null` | 8 | 127 | 100% | - |
| continue_threshold=8 | `{"scoring": {"continue_threshold": 8.0}}` | 8 | 127 | 100% | - |
| ablate_info_gain | `{"ablate": ["info_gain"]}` | 8 | 127 | 100% | - |
| ablate_fidelity | `{"ablate": ["fidelity"]}` | 8 | 127 | 90% | measure@L2 -> measure@L4 ×13 |
| linear_v1 | `{"policy": "linear_v1"}` | 8 | 127 | 54% | replicate@L4 -> promote ×28; replicate@L4 -> measure@L4 ×18; measure@L2 -> measure@L4 ×13 |
| pairing=always | `{"stats": {"pairing": "always"}}` | 8 | 127 | 96% | measure@L4 -> measure@L2 ×5 |
