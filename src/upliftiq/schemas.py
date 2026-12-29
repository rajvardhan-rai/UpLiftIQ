"""Pydantic schemas for experiment diagnostics, uplift modeling, targeting policy, and grounded memos."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class SRMResult(BaseModel):
    observed_control: int
    observed_treatment: int
    expected_treatment_ratio: float
    observed_treatment_ratio: float
    chi2_statistic: float
    p_value: float
    alpha: float
    srm_detected: bool
    message: str


class PowerRequest(BaseModel):
    baseline_rate: float = Field(..., gt=0.0, lt=1.0)
    mde_relative: float = Field(..., gt=0.0, description="Relative minimum detectable effect, e.g. 0.10 for +10%")
    alpha: float = Field(0.05, gt=0.0, lt=0.5)
    power: float = Field(0.80, gt=0.1, lt=0.999)
    treatment_ratio: float = Field(0.50, gt=0.05, lt=0.95)
    current_total_n: int | None = Field(default=None, ge=10)


class PowerResult(BaseModel):
    baseline_rate: float
    mde_absolute: float
    mde_relative: float
    alpha: float
    target_power: float
    treatment_ratio: float
    required_control_n: int
    required_treatment_n: int
    required_total_n: int
    current_total_n: int | None = None
    achieved_power: float | None = None


class CUPEDResult(BaseModel):
    covariate_columns: list[str]
    theta: dict[str, float]
    raw_ate: float
    cuped_ate: float
    raw_se: float
    cuped_se: float
    variance_reduction_pct: float
    p_value_raw: float
    p_value_cuped: float


class BootstrapCIResult(BaseModel):
    metric_name: str
    estimate: float
    ci_lower: float
    ci_upper: float
    confidence_level: float
    n_bootstrap: int
    relative_lift_pct: float
    relative_ci_lower_pct: float
    relative_ci_upper_pct: float
    is_statistically_significant: bool


class ExperimentAnalysisResult(BaseModel):
    dataset_name: str
    n_total: int
    n_control: int
    n_treatment: int
    control_rate: float
    treatment_rate: float
    raw_ate: float
    relative_lift_pct: float
    srm: SRMResult
    bootstrap_raw: BootstrapCIResult
    cuped: CUPEDResult | None = None
    bootstrap_cuped: BootstrapCIResult | None = None
    power_assessment: PowerResult | None = None
    stats_table: dict[str, float]


class DecilePoint(BaseModel):
    decile: int
    fraction: float
    n_users: int
    n_treated: int
    n_control: int
    treated_rate: float
    control_rate: float
    observed_uplift: float
    predicted_uplift_mean: float
    cumulative_incremental_conversions: float


class UpliftModelMetrics(BaseModel):
    model_name: str
    auuc: float
    qini_coefficient: float
    top_k_observed_uplift: float
    train_seconds: float
    qini_fractions: list[float]
    qini_values: list[float]
    qini_random_values: list[float]
    decile_table: list[DecilePoint]


class StrategyOutcome(BaseModel):
    strategy_name: str
    targeted_users: int
    budget_fraction: float
    treated_in_segment: int
    control_in_segment: int
    estimated_incremental_conversions: float
    estimated_incremental_revenue: float
    targeting_cost: float
    net_incremental_value: float
    segment_uplift_rate: float
    gain_vs_random_pct: float
    gain_vs_propensity_pct: float | None = None


class BudgetCurvePoint(BaseModel):
    budget_fraction: float
    target_users: int
    uplift_inc_conversions: float
    propensity_inc_conversions: float
    random_inc_conversions: float
    uplift_net_value: float
    propensity_net_value: float


class TargetingPolicyComparison(BaseModel):
    budget_fraction: float
    total_eval_users: int
    target_user_count: int
    value_per_conversion: float
    cost_per_target: float
    best_uplift_model: str
    strategies: list[StrategyOutcome]
    headline_gain_vs_propensity_pct: float
    headline_gain_vs_random_pct: float
    budget_curve: list[BudgetCurvePoint] = Field(default_factory=list)


class CitedMetric(BaseModel):
    name: str
    value: float
    unit: str = ""


class StructuredDecisionMemo(BaseModel):
    decision: Literal["SHIP", "DO_NOT_SHIP", "EXTEND_TEST"]
    confidence: Literal["HIGH", "MEDIUM", "LOW"]
    headline: str
    executive_summary: str
    experiment_validity_assessment: str
    uplift_and_targeting_recommendation: str
    cited_metrics: list[CitedMetric]
    key_risks: list[str]
    next_actions: list[str]
    provider_used: str = "deterministic"
    provider_note: str | None = None


class MatchedClaim(BaseModel):
    raw_token: str
    parsed_value: float
    matched_stat_key: str
    matched_stat_value: float


class MismatchedClaim(BaseModel):
    raw_token: str
    parsed_value: float
    context: str
    reason: str


class NumericConsistencyReport(BaseModel):
    passed: bool
    total_numbers_checked: int
    matched_count: int
    matched_claims: list[MatchedClaim]
    mismatched_claims: list[MismatchedClaim]
    summary: str


class FullAnalysisResponse(BaseModel):
    experiment: ExperimentAnalysisResult
    uplift_models: list[UpliftModelMetrics]
    targeting_policy: TargetingPolicyComparison
    memo: StructuredDecisionMemo
    consistency_audit: NumericConsistencyReport
    mlflow_run_id: str | None = None
    canonical_stats_table: dict[str, float]
