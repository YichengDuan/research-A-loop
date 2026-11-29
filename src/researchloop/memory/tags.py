"""Canonical intervention identity across runs (M5.1).

Two runs phrase the same change differently ("h-batched-sdpa-fp32" vs "h-batched-fp32-sdpa"), and a
coordinator restates everything it keeps unchanged. The identity of an intervention is therefore the
set of *techniques it introduces*, derived from

1. the declared parameter delta against the parent (exact), and
2. rule-based tags on the proposed change, after dropping clauses that only say what is kept, and
   ignoring techniques the parent already has.

The rules are deliberately simple and auditable; their agreement with an annotated set is reported
(docs/phase5/RESULTS.md), and an unknown change gets the tag `other` rather than a guess.
Also here: technique -> mechanism hypotheses and preconditions, and GPU name -> architecture.
"""

from __future__ import annotations

import json
import re
from typing import Any

# technique -> mechanism hypotheses (what it is believed to act on). Hypotheses, not facts.
MECHANISMS: dict[str, list[str]] = {
    "sdpa": ["launch_overhead", "memory_traffic"],
    "fp16": ["tensor_cores", "memory_traffic"],
    "bf16": ["tensor_cores", "memory_traffic"],
    "tf32": ["tensor_cores"],
    "fp16_accum": ["tensor_cores"],
    "triton_gemm": ["kernel_codegen"],
    "cast_fusion": ["memory_traffic", "launch_overhead"],
    "flash_attn_custom": ["memory_traffic"],
    "drop_output_cast": ["memory_traffic"],
    "host_overhead": ["host_overhead"],
    "layout_opt": ["memory_traffic"],
    "pinned_memory": ["pcie_transfer"],
    "fusion": ["launch_overhead"],
    "other": [],
}

# technique -> preconditions (structured, checked against a target scope where possible)
PRECONDITIONS: dict[str, list[str]] = {
    "tf32": ["cc>=8.0", "dtype_in=float32"],
    "bf16": ["cc>=8.0", "tolerance>=5e-3"],
    "fp16": ["cc>=7.0", "tolerance>=1e-3"],
    "fp16_accum": ["cc>=7.0", "tolerance>=1e-2"],
    "triton_gemm": ["triton"],
    "flash_attn_custom": ["triton"],
    "pinned_memory": ["host_to_device_copy"],
}

# regime a mechanism mainly helps in (used when the target's regime is known)
MECHANISM_REGIME = {
    "tensor_cores": "compute_bound", "kernel_codegen": "compute_bound", "memory_traffic": "memory_bound",
    "launch_overhead": "launch_bound", "host_overhead": "launch_bound", "pcie_transfer": "transfer_bound",
}

_KEEP = re.compile(r"\b(keep|keeping|kept|unchanged|retain\w*|leave|leaving|"
                   r"without (?:changing|modifying|altering))\b", re.I)
_PREAMBLE = re.compile(r"(?:starting from|building on|branch off(?: of)?|modify only kernel\.py)[^,()]*?(?=[,()]| and keep|$)", re.I)
_SPLIT = re.compile(r"(?<=[.;:])\s+|\s+\(\d\)\s+|\s\d\.\s|,\s+(?:and |while |then )|\s+while\s+", re.I)

_TEXT_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("fp16_accum", re.compile(r"fp16[- ]?accum|fp16acc|accumulat\w* (?:in |to )?fp16|fp16[- ]accumulat|compute_16f|"
                              r"allow_fp16_accumulation|out_dtype=tl\.float16|double-rate|2x[- ]throughput fp16|"
                              r"2x fp16-accumulate", re.I)),
    ("flash_attn_custom", re.compile(r"(?:custom|triton|implement\w*|dedicated)[^.]{0,60}flash|"
                                     r"flash\w*[^.]{0,40}kernel \(|attn_ext\.cu|"
                                     r"sm ?8\.?6[^.]{0,40}(?:causal )?(?:sdpa|attention) path|_causal_flash", re.I)),
    ("triton_gemm", re.compile(r"triton[^.]{0,80}(?:gemm|matmul|mma)|(?:gemm|matmul)[^.]{0,40}triton|\b_gemm\b", re.I)),
    ("cast_fusion", re.compile(r"(?:fus\w*|eliminat\w*|remov\w*|collaps\w*|standalone)[^.]{0,80}cast|"
                               r"cast[^.]{0,60}(?:fus\w*|epilogue|prologue)|in-register cast|cast tiles", re.I)),
    ("drop_output_cast", re.compile(r"remove the trailing `?\.float\(\)|drop[^.]{0,30}\.float\(\)", re.I)),
    ("host_overhead", re.compile(r"cache[^.]{0,60}(?:config|rl_candidate|flag)|host i/o|per-call host", re.I)),
    ("layout_opt", re.compile(r"layout[- ]conversion|memory layout|layout glue|out[- ]layout", re.I)),
    ("fp16", re.compile(r"(?:convert|cast|switch|execute|run|perform|compute)\w*[^.]{0,160}?"
                        r"(?:torch\.)?(?:float16|fp16)\b(?![- ]?accum)", re.I)),
    ("bf16", re.compile(r"(?:convert|cast|switch|execute|run|use|set)\w*[^.]{0,60}?\b(?:bfloat16|bf16)\b"
                        r"(?!'s)", re.I)),
    ("tf32", re.compile(r"\btf32\b|allow_tf32", re.I)),
]

# batched SDPA replacing the per-head loop (whole text: the loop and the call are often in different clauses)
_SDPA = re.compile(r"(?:per-head|head loop|python loop)[\s\S]{0,400}scaled_dot_product_attention", re.I)

# params -> technique (declared tunable parameters; exact)
_PARAM_RULES: dict[str, Any] = {
    "dtype": {"float16": "fp16", "bfloat16": "bf16", "half": "fp16", "float32": None},
    "tf32": {True: "tf32"},
    "pin": {True: "pinned_memory"},
    "fuse": {True: "fusion"},
    "half": {True: "fp16"},
}


def param_techniques(delta: dict[str, Any]) -> list[str]:
    """Known parameters map to named techniques; any other declared parameter is its own technique
    (`param:<name>=<value>`), so plain parameter tuning still has a stable identity across runs."""
    out = []
    for k, v in delta.items():
        rule = _PARAM_RULES.get(k)
        if rule is None:
            out.append(f"param:{k}={json.dumps(v, sort_keys=True)}")
        elif v in rule and rule[v] is not None:
            out.append(rule[v])
    return sorted(set(out))


def param_delta(params: dict[str, Any] | None, parent: dict[str, Any] | None) -> dict[str, Any]:
    params, parent = params or {}, parent or {}
    return {k: v for k, v in sorted(params.items()) if parent.get(k) != v}


def text_techniques(text: str, base: list[str] | None = None) -> list[str]:
    base_set = set(base or [])
    text = _PREAMBLE.sub(" ", text or "")
    clauses = [c for c in _SPLIT.split(text) if c and not _KEEP.search(c)]
    body = " . ".join(clauses)
    found = {name for name, rx in _TEXT_RULES if rx.search(body)}
    if _SDPA.search(text):
        found.add("sdpa")
    if re.search(r"(?:over|avoid\w*|vs\.?|instead of)\s+(?:the\s+)?bfloat16", body, re.I) and not re.search(
            r"(?:switch|cast|convert)\w*[^.]{0,30}bfloat16", body, re.I):
        found.discard("bf16")
    if "fp16_accum" in found and not re.search(r"(?:convert|switch|execute|run|cast)\w*[^.]{0,40}"
                                                r"(?:inputs?|block|computation|forward)[^.]{0,40}(?:float16|fp16)",
                                                body, re.I):
        found.discard("fp16")  # "fp16 accumulation" text mentions fp16 without switching compute to it
    if "flash_attn_custom" in found:
        found.discard("sdpa")
    return sorted(found - base_set)


def techniques(*, proposed_change: str, params: dict[str, Any] | None, parent_params: dict[str, Any] | None,
               base: list[str] | None = None) -> tuple[list[str], dict[str, Any]]:
    """(techniques introduced, declared parameter delta)."""
    delta = param_delta(params, parent_params)
    ts = set(param_techniques(delta))
    if not ts or not _restates_params_only(proposed_change):
        ts |= set(text_techniques(proposed_change, base))
    ts -= set(base or []) - set(param_techniques(delta))
    return (sorted(ts) or ["other"]), delta


def _restates_params_only(text: str) -> bool:
    return bool(re.fullmatch(r"\s*set \{.*\}\s*", text or "", re.S))


def mechanisms(ts: list[str]) -> list[str]:
    return sorted({m for t in ts for m in MECHANISMS.get(t, [])})


def preconditions(ts: list[str]) -> list[str]:
    return sorted({p for t in ts for p in PRECONDITIONS.get(t, [])})


_ARCH = [
    (r"H100|H200|GH200", "hopper", "9.0"),
    (r"A100|A30\b|A10\b", "ampere", "8.0"),
    (r"RTX (?:30\d0|A\d{3,4})|A2000|A4000|A5000|A6000|30[5-9]0", "ampere", "8.6"),
    (r"RTX 40\d0|L4\b|L40|RTX \d{4} Ada|Ada", "ada", "8.9"),
    (r"RTX 20\d0|T4\b|Quadro RTX", "turing", "7.5"),
    (r"V100|Titan V", "volta", "7.0"),
    (r"P100|GTX 10\d0", "pascal", "6.1"),
]


def device_arch(name: str | None) -> tuple[str | None, str | None]:
    if not name:
        return None, None
    for rx, arch, cc in _ARCH:
        if re.search(rx, name, re.I):
            return arch, cc
    return "unknown", None


def check_precondition(pre: str, target: dict[str, Any]) -> bool | None:
    """True / False when the target scope decides it, None when unknown."""
    m = re.fullmatch(r"cc>=(\d+\.\d+)", pre)
    if m:
        cc = target.get("compute_capability")
        return None if not cc else float(cc) >= float(m.group(1))
    m = re.fullmatch(r"tolerance>=([\d.e-]+)", pre)
    if m:
        tol = target.get("tolerance")
        return None if tol is None else float(tol) >= float(m.group(1))
    m = re.fullmatch(r"dtype_in=(\w+)", pre)
    if m:
        d = target.get("dtype")
        return None if d is None else d == m.group(1)
    if pre in target.get("capabilities", {}):
        return bool(target["capabilities"][pre])
    return None
