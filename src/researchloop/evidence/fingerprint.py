"""In-run experiment fingerprints: identical effective experiments may reuse evidence.

The fingerprint covers what determines a measurement: the candidate's git *tree* (not the
commit, so a re-commit of identical code matches), the merged benchmark parameters, the
fidelity level, the frozen benchmark definition, the evaluator definition (metrics config),
the environment frozen at baseline, and the reference the candidate is compared against.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from researchloop.core import workspace


def tree_of(repo: Any, commit: str) -> str:
    return workspace.git(repo, "rev-parse", f"{commit}^{{tree}}")


def fingerprint(*, tree: str, params: dict[str, Any], fidelity: int, benchmark: dict[str, Any],
                metrics: dict[str, Any], environment: dict[str, Any] | None, reference: str | None) -> str:
    env = environment or {}
    d = {
        "tree": tree, "params": params, "fidelity": fidelity, "benchmark": benchmark, "evaluator": metrics,
        "env": {"python": env.get("python"), "gpus": [g.get("name") for g in env.get("gpus") or []]},
        "reference": reference,
    }
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()
