"""Unified Experiment Analysis Engine combining SRM, Bootstrap CIs, CUPED, and Power."""

from __future__ import annotations

import numpy as np
import pandas as pd

from upliftiq.experimentation.bootstrap import bootstrap_ate_ci
from upliftiq.experimentation.cuped import apply_cuped
from upliftiq.experimentation.power import calculate_power_and_sample_size
from upliftiq.experimentation.srm import check_srm
from upliftiq.schemas import ExperimentAnalysisResult, PowerRequest


class ExperimentAnalysisEngine:
    """Runs end-to-end statistical validation for randomized A/B experiments."""

    def analyze(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        treatment_col: str = "treatment",
        outcome_col: str = "conversion",
        covariate_cols: list[str] | None = None,
        expected_treatment_ratio: float = 0.5,
        srm_alpha: float = 0.001,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95,
        mde_relative: float = 0.05,
        power_alpha: float = 0.05,
        target_power: float = 0.80,
        seed: int = 42,
    ) -> ExperimentAnalysisResult:
        w = df[treatment_col].to_numpy(dtype=np.int8)
        y = df[outcome_col].to_numpy(dtype=np.float64)

        n_total = int(len(df))
        n_treatment = int(np.sum(w == 1))
        n_control = int(np.sum(w == 0))

        control_rate = float(np.mean(y[w == 0]))
        treatment_rate = float(np.mean(y[w == 1]))
        raw_ate = treatment_rate - control_rate
        relative_lift_pct = (raw_ate / control_rate * 100.0) if abs(control_rate) > 1e-12 else 0.0

        srm_result = check_srm(
            treatment=w,
            expected_treatment_ratio=expected_treatment_ratio,
            alpha=srm_alpha,
        )

        bootstrap_raw = bootstrap_ate_ci(
            y=y,
            treatment=w,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            seed=seed,
            metric_name="Raw ATE",
        )

        cuped_result = None
        bootstrap_cuped = None
        if covariate_cols:
            valid_covs = [c for c in covariate_cols if c in df.columns]
            if valid_covs:
                x_cov = df[valid_covs].to_numpy(dtype=np.float64)
                y_cuped, cuped_result = apply_cuped(
                    y=y,
                    treatment=w,
                    covariates=x_cov,
                    covariate_names=valid_covs,
                )
                bootstrap_cuped = bootstrap_ate_ci(
                    y=y_cuped,
                    treatment=w,
                    n_bootstrap=n_bootstrap,
                    confidence_level=confidence_level,
                    seed=seed,
                    metric_name="CUPED ATE",
                    baseline_control_mean=control_rate,
                )

        is_binary_outcome = bool(np.all((y == 0.0) | (y == 1.0)))
        power_assessment = None
        if is_binary_outcome and 0.0 < control_rate < 1.0:
            power_assessment = calculate_power_and_sample_size(
                PowerRequest(
                    baseline_rate=control_rate,
                    mde_relative=mde_relative,
                    alpha=power_alpha,
                    power=target_power,
                    treatment_ratio=expected_treatment_ratio,
                    current_total_n=n_total,
                )
            )

        stats_table: dict[str, float] = {
            "n_total": float(n_total),
            "n_control": float(n_control),
            "n_treatment": float(n_treatment),
            "control_rate": control_rate,
            "control_rate_pct": control_rate * 100.0,
            "treatment_rate": treatment_rate,
            "treatment_rate_pct": treatment_rate * 100.0,
            "raw_ate": raw_ate,
            "raw_ate_pct_points": raw_ate * 100.0,
            "relative_lift_pct": relative_lift_pct,
            "srm_expected_ratio": expected_treatment_ratio,
            "srm_expected_ratio_pct": expected_treatment_ratio * 100.0,
            "srm_observed_ratio": srm_result.observed_treatment_ratio,
            "srm_observed_ratio_pct": srm_result.observed_treatment_ratio * 100.0,
            "srm_chi2": srm_result.chi2_statistic,
            "srm_p_value": srm_result.p_value,
            "srm_alpha": float(srm_alpha),
            "confidence_level_pct": float(confidence_level * 100.0),
            "raw_ci_lower": bootstrap_raw.ci_lower,
            "raw_ci_upper": bootstrap_raw.ci_upper,
            "raw_rel_ci_lower_pct": bootstrap_raw.relative_ci_lower_pct,
            "raw_rel_ci_upper_pct": bootstrap_raw.relative_ci_upper_pct,
        }
        if cuped_result is not None and bootstrap_cuped is not None:
            stats_table.update(
                {
                    "cuped_ate": cuped_result.cuped_ate,
                    "cuped_ate_pct_points": cuped_result.cuped_ate * 100.0,
                    "cuped_raw_se": cuped_result.raw_se,
                    "cuped_se": cuped_result.cuped_se,
                    "cuped_variance_reduction_pct": cuped_result.variance_reduction_pct,
                    "cuped_p_value": cuped_result.p_value_cuped,
                    "cuped_ci_lower": bootstrap_cuped.ci_lower,
                    "cuped_ci_upper": bootstrap_cuped.ci_upper,
                    "cuped_rel_lift_pct": bootstrap_cuped.relative_lift_pct,
                    "cuped_rel_ci_lower_pct": bootstrap_cuped.relative_ci_lower_pct,
                    "cuped_rel_ci_upper_pct": bootstrap_cuped.relative_ci_upper_pct,
                }
            )
        if power_assessment is not None:
            stats_table.update(
                {
                    "power_required_total_n": float(power_assessment.required_total_n),
                    "power_achieved": float(power_assessment.achieved_power or 0.0),
                    "power_achieved_pct": float((power_assessment.achieved_power or 0.0) * 100.0),
                    "power_mde_relative_pct": float(mde_relative * 100.0),
                }
            )

        return ExperimentAnalysisResult(
            dataset_name=dataset_name,
            n_total=n_total,
            n_control=n_control,
            n_treatment=n_treatment,
            control_rate=control_rate,
            treatment_rate=treatment_rate,
            raw_ate=raw_ate,
            relative_lift_pct=relative_lift_pct,
            srm=srm_result,
            bootstrap_raw=bootstrap_raw,
            cuped=cuped_result,
            bootstrap_cuped=bootstrap_cuped,
            power_assessment=power_assessment,
            stats_table=stats_table,
        )
