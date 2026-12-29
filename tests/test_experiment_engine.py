"""Tests for SRM, power/sample size, CUPED variance reduction, and bootstrap CIs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from upliftiq.experimentation.analyzer import ExperimentAnalysisEngine
from upliftiq.experimentation.bootstrap import bootstrap_ate_ci
from upliftiq.experimentation.cuped import apply_cuped
from upliftiq.experimentation.power import calculate_power_and_sample_size
from upliftiq.experimentation.srm import check_srm
from upliftiq.schemas import PowerRequest


def test_srm_detects_imbalance_and_passes_balanced() -> None:
    rng = np.random.default_rng(7)
    balanced = rng.binomial(1, 0.5, size=10_000)
    res_ok = check_srm(balanced, expected_treatment_ratio=0.5, alpha=0.001)
    assert res_ok.srm_detected is False
    assert res_ok.p_value >= 0.001

    imbalanced = np.concatenate([np.zeros(5500, dtype=np.int8), np.ones(4500, dtype=np.int8)])
    res_bad = check_srm(imbalanced, expected_treatment_ratio=0.5, alpha=0.001)
    assert res_bad.srm_detected is True
    assert res_bad.p_value < 0.001


def test_power_and_sample_size_monotone_in_mde() -> None:
    small_mde = calculate_power_and_sample_size(
        PowerRequest(baseline_rate=0.05, mde_relative=0.05, alpha=0.05, power=0.80)
    )
    large_mde = calculate_power_and_sample_size(
        PowerRequest(baseline_rate=0.05, mde_relative=0.20, alpha=0.05, power=0.80)
    )
    assert small_mde.required_total_n > large_mde.required_total_n

    with_n = calculate_power_and_sample_size(
        PowerRequest(
            baseline_rate=0.05,
            mde_relative=0.20,
            alpha=0.05,
            power=0.80,
            current_total_n=large_mde.required_total_n,
        )
    )
    assert with_n.achieved_power is not None
    assert with_n.achieved_power >= 0.79


def test_cuped_reduces_variance_substantially() -> None:
    rng = np.random.default_rng(123)
    n = 10_000
    pre = rng.normal(10.0, 3.0, size=n)
    w = rng.binomial(1, 0.5, size=n)
    noise = rng.normal(0.0, 0.5, size=n)
    y = 2.0 * pre + 0.5 * w + noise

    y_cuped, res = apply_cuped(y=y, treatment=w, covariates=pre.reshape(-1, 1), covariate_names=["pre"])
    assert y_cuped.shape == y.shape
    assert res.variance_reduction_pct > 85.0
    assert res.cuped_se < res.raw_se * 0.4
    assert abs(res.cuped_ate - 0.5) < 0.05


def test_bootstrap_ci_binary_and_continuous() -> None:
    rng = np.random.default_rng(99)
    n = 8000
    w = rng.binomial(1, 0.5, size=n)
    p = np.where(w == 1, 0.14, 0.10)
    y = rng.binomial(1, p).astype(np.float64)

    res = bootstrap_ate_ci(y=y, treatment=w, n_bootstrap=500, seed=99)
    assert res.ci_lower < res.estimate < res.ci_upper
    assert res.is_statistically_significant is True
    assert res.ci_lower > 0.0


def test_experiment_engine_end_to_end() -> None:
    rng = np.random.default_rng(11)
    n = 5000
    pre = rng.normal(0.0, 1.0, size=n)
    w = rng.binomial(1, 0.5, size=n)
    y = (0.3 * pre + 0.08 * w + rng.normal(0, 0.4, size=n) > 0.0).astype(np.int8)
    df = pd.DataFrame({"pre": pre, "treatment": w, "conversion": y})

    engine = ExperimentAnalysisEngine()
    res = engine.analyze(df=df, dataset_name="Unit Test Exp", covariate_cols=["pre"], n_bootstrap=300)
    assert res.srm.srm_detected is False
    assert res.cuped is not None
    assert res.cuped.variance_reduction_pct > 10.0
    assert "n_total" in res.stats_table
    assert "cuped_variance_reduction_pct" in res.stats_table
