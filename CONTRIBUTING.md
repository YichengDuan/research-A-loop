# Contributing to ResearchLoop

Use English as the primary language for code, documentation, experiment logs, reviews and manuscripts. Keep original evidence when translating earlier records.

## Use cases

Write each demonstration in English and Simplified Chinese. Link the matching sections
in both [English](docs/use-cases/README.md) and [Chinese](docs/use-cases/README_ZH.md).
Keep commands, expected observations, limits and points for human judgment aligned.
Both versions should refer to the same English run records. Label any example manuscript
as a writing sample. Describe what happened in the run and what the example cannot establish.

## Development Setup

```bash
git clone https://github.com/YichengDuan/research-A-loop.git
cd research-A-loop
uv sync                      # Python >= 3.11
```

GPU benchmarks (`benchmarks/rlbench1/`, `benchmarks/rlbench2/`) use a PyTorch+CUDA Python interpreter configured via `RL_BENCH_PYTHON` (defaults to the local `comfyi` environment path in `src/researchloop/bench/real.py` if unset):

```bash
export RL_BENCH_PYTHON=/path/to/your/torch-cuda/bin/python
```

## Running Tests (Zero LLM Tokens)

```bash
uv run pytest -q                                     # Runtime, scheduler, bench & v2 unit/e2e tests
uv run pytest tools/traceview -q                     # Standalone Trace Viewer isolation & API tests
uv run python scripts/phase7_contracts.py --check    # Verify rlbench-1 contracts & hashes
uv run python scripts/phase9_contracts.py --check    # Verify rlbench-2 contracts & hashes
```

Opt-in GPU and live-agent tests:

```bash
RL_BENCH_PYTHON=/path/to/your/torch-cuda/bin/python uv run pytest -m gpu
RL_REAL_HARNESS=1 uv run pytest -m harness -s tests/test_real_harness.py
```

## Repository Conventions & Invariants

1. **Do not modify frozen Phase 8 files.** Check integrity anytime with:
   ```bash
   grep -v '~/' docs/phase8/prereg-hashes.txt | sha256sum -c --quiet
   ```
2. **Keep runtime improvements backwards-compatible.** New `researchloop_v2` features (`project.review_in_repo`, `research.auto_decide_clear`, `benchmark.param_file`, `stats.strong_effect_min_df`) must remain opt-in or preserve Phase 1–8 defaults.
3. **Keep `tools/traceview/` isolated.** `tools/traceview/` uses Python's standard library only, never imports `researchloop`, opens SQLite strictly read-only (`mode=ro` + `PRAGMA query_only=ON`), and must pass all tests in `tools/traceview/test_traceview.py`.
4. **Honest reporting & pre-registration.** Every new phase requires an ADR (`docs/ADR-NNNN-*.md`), pre-registered hypotheses where applicable, reproducible scripts in `scripts/`, and explicit documentation of negative results and limits.
