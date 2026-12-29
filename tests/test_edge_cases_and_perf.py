"""Edge-case, messy real-world CSV, continuous outcome, and performance tests."""

from __future__ import annotations

import io
import time
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from upliftiq.api.main import app
from upliftiq.data.loaders import generate_synthetic_uplift_data, load_uploaded_dataframe
from upliftiq.service import run_full_analysis

client = TestClient(app)


def test_messy_categorical_string_treatment_and_missing_values() -> None:
    rng = np.random.default_rng(101)
    n = 1200
    df = pd.DataFrame(
        {
            "user_id": np.arange(1, n + 1),
            "country": rng.choice(["US", "IN", "DE", "BR"], size=n),
            "device": rng.choice(["iOS", "Android", "Web"], size=n),
            "const_col": np.ones(n),
            "pre_spend": rng.lognormal(2.0, 0.7, size=n),
            "arm": rng.choice(["control", "treatment"], size=n),
            "converted": rng.binomial(1, 0.12, size=n),
        }
    )
    # Inject NaNs in numeric feature
    df.loc[:25, "pre_spend"] = np.nan

    ds = load_uploaded_dataframe(
        df=df,
        dataset_name="messy_marketing.csv",
        treatment_col="arm",
        outcome_col="converted",
        covariate_cols=["pre_spend"],
    )
    assert "user_id" not in ds.feature_cols
    assert "const_col" not in ds.feature_cols
    assert any(c.startswith("country_") for c in ds.feature_cols)

    res = run_full_analysis(
        dataset=ds,
        budget_fraction=0.20,
        n_bootstrap=200,
        include_causal_forest=True,
        llm_provider="deterministic",
        log_to_mlflow=False,
    )
    assert res.consistency_audit.passed is True
    assert len(res.targeting_policy.budget_curve) == 11


def test_semicolon_bom_csv_upload_and_bad_payload_400s() -> None:
    ds = generate_synthetic_uplift_data(n_rows=600, seed=12)
    semicolon_csv = ("\ufeff" + ds.df.to_csv(index=False, sep=";")).encode("utf-8")

    r_ok = client.post(
        "/analyze/upload",
        files={"file": ("eu_export.csv", io.BytesIO(semicolon_csv), "text/csv")},
        data={
            "treatment_col": "treatment",
            "outcome_col": "conversion",
            "include_causal_forest": "false",
            "llm_provider": "deterministic",
            "log_to_mlflow": "false",
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["consistency_audit"]["passed"] is True

    # Invalid: 3 treatment arms -> clean HTTP 400
    bad_df = ds.df.copy()
    bad_df.loc[:100, "treatment"] = 2
    bad_csv = bad_df.to_csv(index=False).encode("utf-8")
    r_bad = client.post(
        "/analyze/upload",
        files={"file": ("three_arms.csv", io.BytesIO(bad_csv), "text/csv")},
        data={"treatment_col": "treatment", "outcome_col": "conversion"},
    )
    assert r_bad.status_code == 400


def test_continuous_revenue_outcome_and_small_sample_fallback() -> None:
    rng = np.random.default_rng(77)
    n = 120  # < 200 so CausalForest gracefully skips while S/T/X succeed
    pre = rng.normal(50.0, 15.0, size=n)
    w = rng.binomial(1, 0.5, size=n)
    rev = np.maximum(0.0, 1.1 * pre + 12.0 * w + rng.normal(0.0, 5.0, size=n))
    df = pd.DataFrame({"pre_rev": pre, "noise": rng.normal(size=n), "treatment": w, "revenue": rev})

    ds = load_uploaded_dataframe(
        df=df,
        dataset_name="small_continuous_rev.csv",
        treatment_col="treatment",
        outcome_col="revenue",
        covariate_cols=["pre_rev"],
        value_per_conversion=1.0,
        cost_per_target=2.0,
    )
    res = run_full_analysis(
        dataset=ds,
        budget_fraction=0.20,
        n_bootstrap=200,
        include_causal_forest=True,
        llm_provider="deterministic",
        log_to_mlflow=False,
    )
    assert res.experiment.power_assessment is None
    assert len(res.uplift_models) == 3  # S, T, X ran; CausalForest skipped cleanly
    assert res.consistency_audit.passed is True


def test_srm_detected_forces_do_not_ship() -> None:
    ds = generate_synthetic_uplift_data(n_rows=2000, treatment_ratio=0.65, seed=3)
    ds.expected_treatment_ratio = 0.50
    res = run_full_analysis(
        dataset=ds,
        include_causal_forest=False,
        llm_provider="deterministic",
        log_to_mlflow=False,
    )
    assert res.experiment.srm.srm_detected is True
    assert res.memo.decision == "DO_NOT_SHIP"
    assert res.consistency_audit.passed is True


def test_performance_100k_rows_under_budget() -> None:
    t0 = time.perf_counter()
    ds = generate_synthetic_uplift_data(n_rows=100_000, seed=42)
    res = run_full_analysis(
        dataset=ds,
        budget_fraction=0.20,
        n_bootstrap=500,
        include_causal_forest=False,
        llm_provider="deterministic",
        log_to_mlflow=False,
    )
    elapsed = time.perf_counter() - t0
    assert res.experiment.n_total == 100_000
    assert res.consistency_audit.passed is True
    assert elapsed < 30.0
