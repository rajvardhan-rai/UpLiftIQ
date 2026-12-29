"""Tests for S-, T-, X-learners, Causal Forest, Qini/AUUC, and 20% budget targeting policy."""

from __future__ import annotations

from upliftiq.data.loaders import generate_synthetic_uplift_data
from upliftiq.uplift.pipeline import UpliftBenchmarkPipeline


def test_uplift_models_beat_random_and_propensity_at_20pct_budget() -> None:
    ds = generate_synthetic_uplift_data(n_rows=12_000, seed=42)
    pipeline = UpliftBenchmarkPipeline()

    models, policy, stats = pipeline.run(
        df=ds.df,
        feature_cols=ds.feature_cols,
        treatment_col=ds.treatment_col,
        outcome_col=ds.outcome_col,
        budget_fraction=0.20,
        value_per_conversion=ds.value_per_conversion,
        cost_per_target=ds.cost_per_target,
        include_causal_forest=True,
        seed=42,
    )

    model_names = {m.model_name for m in models}
    assert {"S-Learner", "T-Learner", "X-Learner", "Causal Forest (EconML)"} <= model_names
    # Top uplift learner should have positive Qini coefficient above random diagonal
    assert models[0].qini_coefficient > 0.0
    assert len(models[0].decile_table) == 10

    # At 20% budget, uplift targeting should outperform both random and propensity targeting
    assert policy.budget_fraction == 0.20
    assert policy.headline_gain_vs_random_pct > 0.0
    assert policy.headline_gain_vs_propensity_pct > 0.0
    assert "policy_gain_vs_propensity_pct" in stats
