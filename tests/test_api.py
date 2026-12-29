"""End-to-end FastAPI backend tests."""

from __future__ import annotations

import io
from fastapi.testclient import TestClient

from upliftiq.api.main import app
from upliftiq.data.loaders import generate_synthetic_uplift_data

client = TestClient(app)


def test_health_and_power_calculator() -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_pwr = client.post(
        "/power-calculator",
        json={"baseline_rate": 0.05, "mde_relative": 0.10, "alpha": 0.05, "power": 0.80, "current_total_n": 25000},
    )
    assert r_pwr.status_code == 200
    body = r_pwr.json()
    assert body["required_total_n"] > 0
    assert 0.0 < body["achieved_power"] < 1.0


def test_builtin_and_upload_endpoints() -> None:
    r_builtin = client.post(
        "/analyze/builtin",
        json={
            "dataset": "synthetic",
            "n_rows": 4000,
            "budget_fraction": 0.20,
            "n_bootstrap": 200,
            "include_causal_forest": False,
            "llm_provider": "deterministic",
            "log_to_mlflow": False,
        },
    )
    assert r_builtin.status_code == 200
    res_b = r_builtin.json()
    assert res_b["consistency_audit"]["passed"] is True
    assert len(res_b["uplift_models"]) == 3

    # Test CSV upload endpoint
    ds = generate_synthetic_uplift_data(n_rows=3000, seed=5)
    csv_buf = io.BytesIO(ds.df.to_csv(index=False).encode("utf-8"))
    r_upload = client.post(
        "/analyze/upload",
        files={"file": ("exp_upload.csv", csv_buf, "text/csv")},
        data={
            "treatment_col": "treatment",
            "outcome_col": "conversion",
            "covariate_cols_json": '["pre_spend"]',
            "budget_fraction": "0.20",
            "n_bootstrap": "200",
            "include_causal_forest": "false",
            "llm_provider": "deterministic",
            "log_to_mlflow": "false",
        },
    )
    assert r_upload.status_code == 200
    res_u = r_upload.json()
    assert res_u["experiment"]["dataset_name"] == "exp_upload.csv"
    assert res_u["consistency_audit"]["passed"] is True
