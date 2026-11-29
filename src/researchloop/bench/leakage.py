"""Split-isolation checks (roadmap 07: no similar variants, shared model samples or history leaking into tests).

Each check returns findings ``{"check", "severity", "detail"}``; an empty list means no leak was found. The
checks are conservative: a finding is a reason to fix the split, not proof that results are wrong.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ORDER = {"dev": 0, "promotion": 1, "final": 2}


def _finding(check: str, detail: str, severity: str = "error") -> dict[str, str]:
    return {"check": check, "severity": severity, "detail": detail}


def check_instances(instances: Iterable[Any], similarity_keys: list[str]) -> list[dict[str, str]]:
    """Ids unique across splits; no final (or promotion) instance is a similar variant of an earlier split's."""
    out: list[dict[str, str]] = []
    seen: dict[str, str] = {}
    sig: dict[tuple[Any, ...], list[tuple[str, str]]] = {}
    vals: dict[tuple[Any, ...], dict[str, Any]] = {}
    for inst in instances:
        iid, split = inst.instance_id, inst.split
        if iid in seen and seen[iid] != split:
            out.append(_finding("id_overlap", f"instance {iid} is in both {seen[iid]} and {split}"))
        seen[iid] = split
        if similarity_keys:
            key = tuple(repr(inst.attrs.get(k)) for k in similarity_keys)
            sig.setdefault(key, []).append((iid, split))
            vals[key] = {k: inst.attrs.get(k) for k in similarity_keys}
    for key, members in sig.items():
        splits = {s for _, s in members}
        if len(splits) > 1:
            later = sorted(splits, key=ORDER.get)[1:]
            ids = ", ".join(f"{i}({s})" for i, s in members)
            out.append(_finding("similar_variant",
                                f"instances {ids} share {vals[key]} across splits "
                                f"{sorted(splits, key=ORDER.get)}; {later} would test on a variant seen earlier"))
    return out


def check_tuning(tuning_ids: Iterable[str], final_ids: Iterable[str]) -> list[dict[str, str]]:
    """No instance used to tune anything (policy search, thresholds, priors) may be in the final test."""
    leak = sorted(set(tuning_ids) & set(final_ids))
    return [_finding("tuning_in_final", f"{len(leak)} final instance(s) were used for tuning: {leak[:5]}")] if leak \
        else []


def check_memory(db: str | Path, final_run_ids: Iterable[str], namespace: str | None = None) -> list[dict[str, str]]:
    """A Phase 5 memory store must not hold evidence from runs that belong to a final test."""
    import json

    finals = set(final_run_ids)
    if not finals or not Path(db).exists():
        return []
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        q = "SELECT body_json FROM evidence" + (" WHERE namespace=?" if namespace else "")
        rows = con.execute(q, (namespace,) if namespace else ()).fetchall()
    except sqlite3.OperationalError as e:
        return [_finding("memory_schema", f"{db}: {e}; cannot check", "warning")]
    finally:
        con.close()
    runs = {json.loads(r[0]).get("run_id") for r in rows}
    leak = sorted(r for r in runs & finals if r)
    return [_finding("memory_holds_final", f"memory evidence from final runs: {leak[:5]}")] if leak else []


def check_meta_final(events: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Phase 6 audit events (``Registry.events``): the sealed final set is opened at most once, and no meta work
    (generations, promotion samples, promotions) happens after it was opened."""
    kinds = [e.get("kind", e.get("type")) for e in events]
    out: list[dict[str, str]] = []
    opened = [i for i, k in enumerate(kinds) if k == "final_opened"]
    if len(opened) > 1:
        out.append(_finding("meta_final_reopened", f"final set opened {len(opened)} times"))
    if opened:
        after = [k for k in kinds[opened[0] + 1:] if k in ("promote", "promotion_sample", "generation_done")]
        if after:
            out.append(_finding("meta_after_final", f"{len(after)} meta events after the final set was opened"))
    return out
