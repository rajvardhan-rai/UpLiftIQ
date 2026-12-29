"""Unified orchestration service connecting data, experimentation, uplift, memo, and MLflow."""

from __future__ import annotations

from upliftiq.data.loaders import PreparedDataset
from upliftiq.experimentation.analyzer import ExperimentAnalysisEngine
from upliftiq.llm.memo import generate_grounded_decision_memo
from upliftiq.schemas import FullAnalysisResponse
from upliftiq.tracking.mlflow_logger import log_analysis_run
from upliftiq.uplift.pipeline import UpliftBenchmarkPipeline


def run_full_analysis(
    dataset: PreparedDataset,
    budget_fraction: float = 0.20,
    n_bootstrap: int = 1000,
    mde_relative: float = 0.05,
    include_causal_forest: bool = True,
    max_train_rows: int | None = 500_000,
    llm_provider: str | None = None,
    llm_api_key: str | None = None,
    llm_model: str | None = None,
    log_to_mlflow: bool = True,
    seed: int = 42,
) -> FullAnalysisResponse:
    """Run experiment diagnostics, uplift models, targeting policy, grounded memo, and MLflow logging."""
    exp_engine = ExperimentAnalysisEngine()
    experiment = exp_engine.analyze(
        df=dataset.df,
        dataset_name=dataset.name,
        treatment_col=dataset.treatment_col,
        outcome_col=dataset.outcome_col,
        covariate_cols=dataset.covariate_cols,
        expected_treatment_ratio=dataset.expected_treatment_ratio,
        n_bootstrap=n_bootstrap,
        mde_relative=mde_relative,
        seed=seed,
    )

    uplift_pipeline = UpliftBenchmarkPipeline()
    uplift_models, policy, uplift_stats = uplift_pipeline.run(
        df=dataset.df,
        feature_cols=dataset.feature_cols,
        treatment_col=dataset.treatment_col,
        outcome_col=dataset.outcome_col,
        budget_fraction=budget_fraction,
        value_per_conversion=dataset.value_per_conversion,
        cost_per_target=dataset.cost_per_target,
        include_causal_forest=include_causal_forest,
        max_train_rows=max_train_rows,
        seed=seed,
    )

    canonical_stats_table = {**experiment.stats_table, **uplift_stats}

    memo, audit = generate_grounded_decision_memo(
        experiment=experiment,
        uplift_models=uplift_models,
        policy=policy,
        canonical_stats_table=canonical_stats_table,
        provider_override=llm_provider,
        api_key_override=llm_api_key,
        model_override=llm_model,
    )

    mlflow_run_id = None
    if log_to_mlflow:
        mlflow_run_id = log_analysis_run(
            experiment=experiment,
            uplift_models=uplift_models,
            policy=policy,
            memo=memo,
            audit=audit,
            canonical_stats_table=canonical_stats_table,
        )

    return FullAnalysisResponse(
        experiment=experiment,
        uplift_models=uplift_models,
        targeting_policy=policy,
        memo=memo,
        consistency_audit=audit,
        mlflow_run_id=mlflow_run_id,
        canonical_stats_table=canonical_stats_table,
    )
