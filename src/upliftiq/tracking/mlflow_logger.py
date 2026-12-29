"""MLflow experiment & uplift model run tracking."""

from __future__ import annotations

import json
import logging
import math
import re
import tempfile
from pathlib import Path
from typing import Any

import mlflow

logger = logging.getLogger(__name__)

from upliftiq.config import settings
from upliftiq.schemas import (
    ExperimentAnalysisResult,
    NumericConsistencyReport,
    StructuredDecisionMemo,
    TargetingPolicyComparison,
    UpliftModelMetrics,
)


def _configure_mlflow() -> None:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)


def log_analysis_run(
    experiment: ExperimentAnalysisResult,
    uplift_models: list[UpliftModelMetrics],
    policy: TargetingPolicyComparison,
    memo: StructuredDecisionMemo,
    audit: NumericConsistencyReport,
    canonical_stats_table: dict[str, float],
) -> str | None:
    """Log experiment diagnostics, uplift Qini/AUUC, budget policy ROI, and memo audit to MLflow."""
    try:
        _configure_mlflow()
        with mlflow.start_run(run_name=f"{experiment.dataset_name[:40]}") as run:
            mlflow.log_params(
                {
                    "dataset_name": experiment.dataset_name,
                    "n_total": experiment.n_total,
                    "srm_detected": experiment.srm.srm_detected,
                    "best_uplift_model": policy.best_uplift_model,
                    "budget_fraction": policy.budget_fraction,
                    "memo_decision": memo.decision,
                    "memo_provider": memo.provider_used,
                    "audit_passed": audit.passed,
                }
            )

            clean_metrics = {
                re.sub(r"[^a-zA-Z0-9_\-\. :/]", "_", k): float(v)
                for k, v in canonical_stats_table.items()
                if math.isfinite(float(v))
            }
            clean_metrics["audit_total_numbers"] = float(audit.total_numbers_checked)
            clean_metrics["audit_matched_count"] = float(audit.matched_count)
            clean_metrics["audit_mismatched_count"] = float(len(audit.mismatched_claims))
            mlflow.log_metrics(clean_metrics)

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                (tmp / "decision_memo.json").write_text(memo.model_dump_json(indent=2), encoding="utf-8")
                (tmp / "consistency_audit.json").write_text(audit.model_dump_json(indent=2), encoding="utf-8")
                (tmp / "targeting_policy.json").write_text(policy.model_dump_json(indent=2), encoding="utf-8")
                (tmp / "uplift_models.json").write_text(
                    json.dumps([m.model_dump() for m in uplift_models], indent=2),
                    encoding="utf-8",
                )
                mlflow.log_artifacts(str(tmp), artifact_path="upliftiq_outputs")

            return run.info.run_id
    except Exception as exc:
        logger.warning("MLflow logging failed: %s", exc)
        return None


def list_recent_runs(limit: int = 20) -> list[dict[str, Any]]:
    """Fetch recent MLflow runs for display in API and Streamlit UI."""
    try:
        _configure_mlflow()
        exp = mlflow.get_experiment_by_name(settings.mlflow_experiment_name)
        if exp is None:
            return []
        df = mlflow.search_runs(experiment_ids=[exp.experiment_id], max_results=limit)
        if df is None or df.empty:
            return []
        records: list[dict[str, Any]] = []
        for _, row in df.iterrows():
            records.append(
                {
                    "run_id": row.get("run_id"),
                    "status": row.get("status"),
                    "start_time": str(row.get("start_time")),
                    "dataset_name": row.get("params.dataset_name"),
                    "best_uplift_model": row.get("params.best_uplift_model"),
                    "memo_decision": row.get("params.memo_decision"),
                    "audit_passed": row.get("params.audit_passed"),
                    "relative_lift_pct": row.get("metrics.relative_lift_pct"),
                    "best_qini_coefficient": row.get("metrics.best_qini_coefficient"),
                    "policy_gain_vs_propensity_pct": row.get("metrics.policy_gain_vs_propensity_pct"),
                }
            )
        return records
    except Exception:
        return []
