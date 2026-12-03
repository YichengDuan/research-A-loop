"""Configuration of the Phase 2 evidence layer (`evidence:` section of researchloop.yaml).

The default (`policy: linear_v1`) keeps the Phase 1 loop byte-for-byte: one full-fidelity
measurement per candidate, the Phase 1 evaluator and the Phase 1 reviewer triggers. Every
Phase 2 mechanism is opt-in through `policy: adaptive_v1` and can be switched off one by one
with `ablate:`.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CostPrior(_Strict):
    """Prior cost of one experiment at a fidelity level, used until the run has measured it."""

    gpu_s: float | None = None
    wall_s: float | None = None


class FidelityLevel(_Strict):
    level: int = Field(ge=0, le=5, description="Position on the L0..L5 ladder")
    name: str
    params: dict[str, Any] = Field(default_factory=dict,
                                   description="Overrides merged over benchmark.params (e.g. smaller n)")
    command: list[str] | None = Field(None, description="Optional different argv (same placeholders)")
    timeout_s: float | None = None
    cost_prior: CostPrior = Field(default_factory=CostPrior)


class FidelityConfig(_Strict):
    full_first: bool = Field(False, description="Skip screening levels on the first iteration of a real run")
    levels: list[FidelityLevel] = Field(
        default_factory=list,
        description="Screening levels below full fidelity (typically L2 microbenchmark / L3 partial run). "
                    "Full fidelity (L4) is the frozen benchmark itself.")
    full_cost_prior: CostPrior = Field(default_factory=CostPrior)
    min_pairs_for_model: int = Field(3, ge=1, description="Low/full pairs needed before low fidelity may prune")
    prune_probability: float = Field(0.10, ge=0, le=1,
                                     description="Prune when P(full improvement >= min) is below this")
    audit_rate: float = Field(0.25, ge=0, le=1,
                              description="Fraction of would-be-pruned candidates measured at full fidelity anyway")
    prior_slope_mean: float = 1.0
    prior_slope_sd: float = 1.0
    prior_intercept_sd: float = 5.0
    prior_noise_pct: float = Field(5.0, gt=0, description="Prior residual sd (pct points) of the full|low map")
    calibration_coverage: float = Field(0.9, gt=0, lt=1)
    category_keys: list[str] | None = Field(
        None, description="Tunable params whose names/values define the candidate category x; "
                          "default: the sorted names of the params the candidate sets")

    @model_validator(mode="after")
    def _levels(self) -> "FidelityConfig":
        seen = set()
        for lv in self.levels:
            if lv.level >= 4:
                raise ValueError("screening fidelity levels must be below L4 (full fidelity is the benchmark)")
            if lv.level in seen:
                raise ValueError(f"duplicate fidelity level L{lv.level}")
            seen.add(lv.level)
        self.levels.sort(key=lambda lv: lv.level)
        return self


class StatsConfig(_Strict):
    min_own_pairs_accept: int = Field(1, ge=1, description="Minimum valid candidate pairs to accept, "
                                       "even when historical variance supplies enough degrees of freedom")
    min_pairs: int = Field(1, ge=1, description="Paired baseline/candidate blocks before the first look "
                                                "(a look needs a variance: own replicates or the run's pool)")
    max_pairs: int = Field(4, ge=1, description="Hard cap on paired blocks per candidate (no endless re-measuring)")
    alpha: float = Field(0.05, gt=0, lt=1, description="Family-wise error over all looks (Bonferroni-split)")
    prior_noise_pct: float = Field(3.0, gt=0, description="Prior sd of one paired difference (pct points)")
    min_df_accept: float = Field(3, ge=0, description="Accept only once the variance estimate (own + pooled "
                                                    "replicates) has at least this many degrees of freedom")
    pairing: Literal["always", "promotion"] = Field(
        "always", description="always: every full-fidelity block measures the reference too; promotion: the "
                              "first full run is an unpaired screen against the stored best, and the fresh "
                              "reference is measured only to confirm a candidate worth promoting")
    unpaired_noise_pct: float = Field(6.0, gt=0, description="Prior sd (pct points) of an unpaired screen "
                                                             "against the stored best (drift included); "
                                                             "inflated by this run's observed screen errors")
    accept_rule: Literal["significant_and_min", "ci_above_min"] = Field(
        "significant_and_min", description="significant_and_min: CI excludes 0 and the mean reaches "
                                           "min_improvement_pct; ci_above_min: the whole CI is above it")
    strong_effect_min_df: float | None = Field(
        None, ge=0, description="Allow early accept at this lower df (requires n >= 2 own pairs) when "
                                "(mean - min_effect)/se >= strong_effect_sigma and lo > min_effect")
    strong_effect_sigma: float = Field(8.0, gt=0)

    @model_validator(mode="after")
    def _bounds(self) -> "StatsConfig":
        if self.min_own_pairs_accept > self.max_pairs:
            raise ValueError("min_own_pairs_accept must be <= max_pairs")
        if self.max_pairs < self.min_pairs:
            raise ValueError("stats.max_pairs must be >= stats.min_pairs")
        if self.min_df_accept > self.max_pairs - 1:
            raise ValueError("stats.min_df_accept must be <= max_pairs - 1, or a run's first candidate "
                             "could never be accepted")
        if self.strong_effect_min_df is not None and self.strong_effect_min_df > self.min_df_accept:
            raise ValueError("stats.strong_effect_min_df must be <= stats.min_df_accept")
        return self


class CostConfig(_Strict):
    weights: dict[str, float] = Field(default_factory=lambda: {"gpu_s": 1.0, "wall_s": 0.2, "tokens": 0.5,
                                                               "usd": 1.0})
    scales: dict[str, float] = Field(
        default_factory=lambda: {"gpu_s": 600.0, "wall_s": 3600.0, "tokens": 200_000.0, "usd": 5.0},
        description="Unit of each resource when the run has no budget for it (budget overrides the scale)")
    unknown_penalty: float = Field(0.05, ge=0, description="Normalized cost charged per unknown component "
                                                            "(the component is still reported as unknown)")
    epsilon: float = Field(0.001, gt=0)


class ScoringConfig(_Strict):
    info_gain_weight: float = Field(1.0, ge=0, description="lambda in (E[dU] + lambda*I) / (eps + C)")
    continue_threshold: float = Field(2.0, ge=0, description="Minimum score for acquiring more evidence; the "
                                                            "effective bar is max(this, opportunity score of "
                                                            "a fresh candidate)")
    opportunity_cost: bool = Field(True, description="Compare continuing against trying a fresh candidate")
    prior_effect_sd_pct: float = Field(10.0, gt=0, description="Prior sd of a candidate's true effect")


class AntiThrashConfig(_Strict):
    switch_after: int = Field(2, ge=1, description="Same failure category this many times in a row -> "
                                                   "tell the coordinator to switch strategy")
    stop_after: int = Field(4, ge=2, description="... this many times in a row -> stop the run")
    reuse_identical: bool = Field(True, description="Reuse the evidence of an identical candidate "
                                                    "(same tree, params, benchmark, evaluator, reference)")


ReviewTrigger = Literal["anomaly", "quality_failure", "conflict", "high_risk", "promotion", "audit"]


class RoutingConfig(_Strict):
    confirm_statistical_concerns: bool = Field(False, description="Append full pairs for explicitly statistical "
                                              "concerns, then require fresh review. Inconclusive candidates lose.")
    mode: Literal["auto", "always", "never"] = Field(
        "auto", description="Human override: always / never review, or evidence-triggered (auto)")
    triggers: list[ReviewTrigger] = Field(
        default_factory=lambda: ["anomaly", "quality_failure", "conflict", "high_risk", "promotion"])
    reviewer_pool: list[str] = Field(
        default_factory=list, description="Authorized reviewer harnesses (default: roles.reviewer.harness)")
    require_independent: bool = Field(False, description="Never route to a reviewer identical (harness command "
                                                         "+ model) to the engineer")
    high_risk_lines: int = Field(300, ge=1)
    high_risk_paths: list[str] = Field(default_factory=list)
    conflict_sigma: float = Field(3.0, gt=0, description="Low-vs-full disagreement (in predictive sd) "
                                                         "that counts as conflicting evidence")
    audit_rate: float = Field(0.0, ge=0, le=1)
    prior_pass: tuple[float, float] = Field((2.0, 2.0), description="Beta prior of a reviewer's pass rate")


class HardwareModelConfig(_Strict):
    """Phase 3 hardware world model as a source of evidence (docs/ADR-0003-hardware-world-model.md).

    Disabled by default. When enabled, a calibrated HardwareModel predicts each candidate's
    full-fidelity effect from the workload description before anything is measured. The prediction
    becomes the prior belief, is fused with low-fidelity screens, and (only with `allow_prune`) may
    prune a candidate once this run's own checks show its intervals are calibrated. A prediction
    never reaches ACCEPT: the frozen evaluator still judges full-fidelity measurements."""

    enabled: bool = False
    model_path: str | None = Field(None, description="HardwareModel JSON (researchloop hw fit)")
    workload: dict[str, Any] = Field(
        default_factory=dict, description="Workload template; string values '{name}' are filled from the merged "
                                          "benchmark/level/candidate params")
    defaults: dict[str, Any] = Field(default_factory=dict, description="Values for params a candidate leaves unset")
    use_prior: bool = True
    use_transfer: bool = True
    allow_prune: bool = False
    min_checks: int = Field(3, ge=0, description="In-run prediction checks before predictions may prune")
    coverage_floor: float = Field(0.75, gt=0, le=1, description="Minimum in-run interval coverage for pruning")
    conflict_sigma: float = Field(3.0, gt=0, description="Low-fidelity observation this many predictive sd away "
                                                         "from the model's low-fidelity prediction disables the "
                                                         "model for that candidate")


Ablation = Literal["info_gain", "cost", "fidelity", "routing", "anti_thrash", "stats", "hardware_model"]


class EvidenceConfig(_Strict):
    policy: Literal["linear_v1", "adaptive_v1"] = "linear_v1"
    ablate: list[Ablation] = Field(default_factory=list)
    seed: int = 0
    max_actions_per_iteration: int = Field(16, ge=2)
    pin_device: Literal["baseline", "none"] = Field(
        "baseline", description="Run every evidence measurement on the GPU(s) the run's baseline used, so paired "
                                "arms never land on different devices (waits while that GPU is busy). Ignored "
                                "when benchmark.resources.gpu_uuids already pins devices")
    fidelity: FidelityConfig = Field(default_factory=FidelityConfig)
    stats: StatsConfig = Field(default_factory=StatsConfig)
    cost: CostConfig = Field(default_factory=CostConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    anti_thrash: AntiThrashConfig = Field(default_factory=AntiThrashConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    hardware_model: HardwareModelConfig = Field(default_factory=HardwareModelConfig)

    def on(self, mechanism: str) -> bool:
        """Is a Phase 2 mechanism active? (adaptive policy and not ablated)."""
        return self.policy != "linear_v1" and mechanism not in self.ablate
