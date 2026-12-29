"""Tests for MLflow run logging and retrieval."""

from __future__ import annotations

from pathlib import Path

from upliftiq.config import settings
from upliftiq.data.loaders import generate_synthetic_uplift_data
from upliftiq.service import run_full_analysis
from upliftiq.tracking.mlflow_logger import list_recent_runs


def test_mlflow_run_logged_and_listed(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "test_mlflow.db"
    monkeypatch.setattr(settings, "mlflow_tracking_uri", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setattr(settings, "mlflow_experiment_name", "upliftiq-test-exp")

    ds = generate_synthetic_uplift_data(n_rows=3000, seed=19)
    res = run_full_analysis(
        dataset=ds,
        budget_fraction=0.20,
        n_bootstrap=200,
        include_causal_forest=False,
        llm_provider="deterministic",
        log_to_mlflow=True,
    )

    assert res.mlflow_run_id is not None
    runs = list_recent_runs(limit=10)
    assert len(runs) >= 1
    assert any(r["run_id"] == res.mlflow_run_id for r in runs)
