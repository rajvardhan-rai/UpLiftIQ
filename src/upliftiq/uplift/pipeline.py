"""End-to-end uplift training, Qini evaluation, and budget policy pipeline."""

from __future__ import annotations

import logging
import re
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from upliftiq.schemas import TargetingPolicyComparison, UpliftModelMetrics

logger = logging.getLogger(__name__)
from upliftiq.uplift.learners import (
    CausalForestUplift,
    PropensityBaseline,
    SLearner,
    TLearner,
    XLearner,
)
from upliftiq.uplift.metrics import compute_qini_and_auuc
from upliftiq.uplift.policy import evaluate_targeting_policy


class UpliftBenchmarkPipeline:
    """Trains S-, T-, X-learners and Causal Forest, evaluates Qini/AUUC, and simulates targeting policy."""

    def run(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        treatment_col: str = "treatment",
        outcome_col: str = "conversion",
        test_size: float = 0.30,
        budget_fraction: float = 0.20,
        value_per_conversion: float = 50.0,
        cost_per_target: float = 0.50,
        include_causal_forest: bool = True,
        max_train_rows: int | None = 500_000,
        seed: int = 42,
    ) -> tuple[list[UpliftModelMetrics], TargetingPolicyComparison, dict[str, float]]:
        X = df[feature_cols].to_numpy(dtype=np.float32)
        w = df[treatment_col].to_numpy(dtype=np.int8)
        y = df[outcome_col].to_numpy(dtype=np.float32)

        # Stratified split by treatment + outcome where possible, falling back to treatment arm stratification
        strat_key = w * 2 + (y > 0).astype(np.int8)
        _, counts = np.unique(strat_key, return_counts=True)
        if np.all(counts >= 2):
            stratify = strat_key
        else:
            _, w_counts = np.unique(w, return_counts=True)
            stratify = w if np.all(w_counts >= 2) else None

        X_train, X_eval, w_train, w_eval, y_train, y_eval = train_test_split(
            X, w, y, test_size=test_size, random_state=seed, stratify=stratify
        )
        del X, w, y

        # Optional cap on training rows when running interactive demos on 14M-row Criteo;
        # evaluation still runs on the full held-out split in chunks!
        if max_train_rows is not None and X_train.shape[0] > max_train_rows:
            rng = np.random.default_rng(seed)
            idx = rng.choice(X_train.shape[0], size=max_train_rows, replace=False)
            X_fit, w_fit, y_fit = X_train[idx], w_train[idx], y_train[idx]
        else:
            X_fit, w_fit, y_fit = X_train, w_train, y_train

        learners = [
            SLearner(seed=seed),
            TLearner(seed=seed),
            XLearner(seed=seed),
        ]
        if include_causal_forest:
            learners.append(CausalForestUplift(seed=seed))

        metrics_list: list[UpliftModelMetrics] = []
        scores_by_model: dict[str, np.ndarray] = {}

        for learner in learners:
            t0 = time.perf_counter()
            try:
                learner.fit(X_fit, w_fit, y_fit)
                scores = learner.predict_uplift(X_eval)
            except Exception as exc:
                logger.warning("Skipping learner %s due to fit/score issue: %s", learner.name, exc)
                continue
            elapsed = time.perf_counter() - t0

            scores_by_model[learner.name] = scores
            metrics = compute_qini_and_auuc(
                y=y_eval,
                treatment=w_eval,
                uplift_scores=scores,
                model_name=learner.name,
                train_seconds=elapsed,
                top_k_fraction=budget_fraction,
            )
            metrics_list.append(metrics)

        if not metrics_list:
            raise ValueError("All uplift learners failed on this dataset; check sample size and outcome variance.")

        # Sort models by Qini coefficient descending
        metrics_list.sort(key=lambda m: m.qini_coefficient, reverse=True)

        propensity = PropensityBaseline(seed=seed).fit(X_fit, y_fit)
        propensity_scores = propensity.predict_score(X_eval)

        policy = evaluate_targeting_policy(
            y_eval=y_eval,
            w_eval=w_eval,
            uplift_scores_by_model=scores_by_model,
            propensity_scores=propensity_scores,
            budget_fraction=budget_fraction,
            value_per_conversion=value_per_conversion,
            cost_per_target=cost_per_target,
        )

        # Build uplift + policy entries for the canonical grounding stats table
        best_model_metrics = metrics_list[0]
        stats_table: dict[str, float] = {
            "eval_users": float(X_eval.shape[0]),
            "budget_fraction_pct": float(budget_fraction * 100.0),
            "target_user_count": float(policy.target_user_count),
            "best_auuc": float(best_model_metrics.auuc),
            "best_qini_coefficient": float(best_model_metrics.qini_coefficient),
            "best_top_k_uplift_pct_points": float(best_model_metrics.top_k_observed_uplift * 100.0),
            "policy_gain_vs_propensity_pct": float(policy.headline_gain_vs_propensity_pct),
            "policy_gain_vs_random_pct": float(policy.headline_gain_vs_random_pct),
            "value_per_conversion": float(value_per_conversion),
            "cost_per_target": float(cost_per_target),
        }
        def _slugify(name: str) -> str:
            return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

        for m in metrics_list:
            slug = _slugify(m.model_name)
            stats_table[f"{slug}_auuc"] = float(m.auuc)
            stats_table[f"{slug}_qini"] = float(m.qini_coefficient)

        for strat in policy.strategies:
            slug = _slugify(strat.strategy_name)
            stats_table[f"{slug}_inc_conversions"] = float(strat.estimated_incremental_conversions)
            stats_table[f"{slug}_inc_revenue"] = float(strat.estimated_incremental_revenue)
            stats_table[f"{slug}_net_value"] = float(strat.net_incremental_value)

        return metrics_list, policy, stats_table
