"""Budget-constrained targeting policy evaluation (e.g. top 20% budget)."""

from __future__ import annotations

import numpy as np

from upliftiq.schemas import BudgetCurvePoint, StrategyOutcome, TargetingPolicyComparison


def _evaluate_score_strategy(
    strategy_name: str,
    scores: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    budget_fraction: float,
    value_per_conversion: float,
    cost_per_target: float,
    random_inc_conversions: float,
) -> StrategyOutcome:
    n = int(y.size)
    k = max(1, min(n, int(round(budget_fraction * n))))
    top_idx = np.argpartition(-scores, k - 1)[:k]

    y_seg = y[top_idx]
    w_seg = w[top_idx]
    n_t = int(np.sum(w_seg == 1))
    n_c = int(np.sum(w_seg == 0))

    if n_t > 0 and n_c > 0:
        rate_t = float(np.mean(y_seg[w_seg == 1]))
        rate_c = float(np.mean(y_seg[w_seg == 0]))
        seg_uplift = rate_t - rate_c
    else:
        # Guard tiny slices lacking one arm so uplift isn't overstated as rate_t - 0
        seg_uplift = float(random_inc_conversions / k)

    inc_conv = float(k * seg_uplift)
    inc_rev = float(inc_conv * value_per_conversion)
    cost = float(k * cost_per_target)
    net_val = inc_rev - cost

    if abs(random_inc_conversions) > 1e-9:
        gain_vs_random = ((inc_conv - random_inc_conversions) / abs(random_inc_conversions)) * 100.0
    else:
        gain_vs_random = 0.0

    return StrategyOutcome(
        strategy_name=strategy_name,
        targeted_users=k,
        budget_fraction=float(budget_fraction),
        treated_in_segment=n_t,
        control_in_segment=n_c,
        estimated_incremental_conversions=inc_conv,
        estimated_incremental_revenue=inc_rev,
        targeting_cost=cost,
        net_incremental_value=net_val,
        segment_uplift_rate=seg_uplift,
        gain_vs_random_pct=float(gain_vs_random),
        gain_vs_propensity_pct=None,
    )


def evaluate_targeting_policy(
    y_eval: np.ndarray,
    w_eval: np.ndarray,
    uplift_scores_by_model: dict[str, np.ndarray],
    propensity_scores: np.ndarray,
    budget_fraction: float = 0.20,
    value_per_conversion: float = 50.0,
    cost_per_target: float = 0.50,
) -> TargetingPolicyComparison:
    """Compare uplift-based targeting vs Propensity targeting vs Random targeting at a fixed budget."""
    y = np.asarray(y_eval, dtype=np.float64)
    w = np.asarray(w_eval, dtype=np.int8)
    n = int(y.size)
    k = max(1, min(n, int(round(budget_fraction * n))))

    # Overall randomized ATE -> expected incremental conversions for uniform random targeting
    n_t_all = int(np.sum(w == 1))
    n_c_all = int(np.sum(w == 0))
    overall_ate = (float(np.mean(y[w == 1])) if n_t_all > 0 else 0.0) - (
        float(np.mean(y[w == 0])) if n_c_all > 0 else 0.0
    )
    random_inc_conv = float(k * overall_ate)
    random_inc_rev = float(random_inc_conv * value_per_conversion)
    random_cost = float(k * cost_per_target)

    random_outcome = StrategyOutcome(
        strategy_name="Random Targeting",
        targeted_users=k,
        budget_fraction=float(budget_fraction),
        treated_in_segment=int(round(k * (n_t_all / max(n, 1)))),
        control_in_segment=int(round(k * (n_c_all / max(n, 1)))),
        estimated_incremental_conversions=random_inc_conv,
        estimated_incremental_revenue=random_inc_rev,
        targeting_cost=random_cost,
        net_incremental_value=random_inc_rev - random_cost,
        segment_uplift_rate=float(overall_ate),
        gain_vs_random_pct=0.0,
        gain_vs_propensity_pct=None,
    )

    propensity_outcome = _evaluate_score_strategy(
        strategy_name="Propensity Targeting (P(Y=1|X))",
        scores=propensity_scores,
        y=y,
        w=w,
        budget_fraction=budget_fraction,
        value_per_conversion=value_per_conversion,
        cost_per_target=cost_per_target,
        random_inc_conversions=random_inc_conv,
    )

    prop_inc = propensity_outcome.estimated_incremental_conversions

    def _gain_vs_prop(inc_conv: float) -> float:
        if abs(prop_inc) > 1e-9:
            return float(((inc_conv - prop_inc) / abs(prop_inc)) * 100.0)
        return 0.0

    random_outcome.gain_vs_propensity_pct = _gain_vs_prop(random_outcome.estimated_incremental_conversions)
    propensity_outcome.gain_vs_propensity_pct = 0.0

    uplift_outcomes: list[StrategyOutcome] = []
    for model_name, scores in uplift_scores_by_model.items():
        outcome = _evaluate_score_strategy(
            strategy_name=f"{model_name} Policy",
            scores=scores,
            y=y,
            w=w,
            budget_fraction=budget_fraction,
            value_per_conversion=value_per_conversion,
            cost_per_target=cost_per_target,
            random_inc_conversions=random_inc_conv,
        )
        outcome.gain_vs_propensity_pct = _gain_vs_prop(outcome.estimated_incremental_conversions)
        uplift_outcomes.append(outcome)

    best_uplift_outcome = max(uplift_outcomes, key=lambda o: o.estimated_incremental_conversions)
    best_model_name = best_uplift_outcome.strategy_name.removesuffix(" Policy")

    all_strategies = uplift_outcomes + [propensity_outcome, random_outcome]

    # Precompute budget sensitivity curve across 5%..100% budgets for best uplift vs propensity vs random
    best_scores = uplift_scores_by_model[best_model_name]
    uplift_order = np.argsort(-best_scores, kind="mergesort")
    prop_order = np.argsort(-propensity_scores, kind="mergesort")
    y_u_cum_t = np.cumsum(y[uplift_order] * (w[uplift_order] == 1))
    y_u_cum_c = np.cumsum(y[uplift_order] * (w[uplift_order] == 0))
    n_u_cum_t = np.cumsum(w[uplift_order] == 1)
    n_u_cum_c = np.cumsum(w[uplift_order] == 0)

    y_p_cum_t = np.cumsum(y[prop_order] * (w[prop_order] == 1))
    y_p_cum_c = np.cumsum(y[prop_order] * (w[prop_order] == 0))
    n_p_cum_t = np.cumsum(w[prop_order] == 1)
    n_p_cum_c = np.cumsum(w[prop_order] == 0)

    budget_curve: list[BudgetCurvePoint] = []
    for frac in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]:
        kf = max(1, min(n, int(round(frac * n))))
        idx = kf - 1
        nu_t, nu_c = int(n_u_cum_t[idx]), int(n_u_cum_c[idx])
        np_t, np_c = int(n_p_cum_t[idx]), int(n_p_cum_c[idx])
        u_rate = (float(y_u_cum_t[idx]) / nu_t - float(y_u_cum_c[idx]) / nu_c) if (nu_t > 0 and nu_c > 0) else overall_ate
        p_rate = (float(y_p_cum_t[idx]) / np_t - float(y_p_cum_c[idx]) / np_c) if (np_t > 0 and np_c > 0) else overall_ate
        u_inc = kf * u_rate
        p_inc = kf * p_rate
        r_inc = kf * overall_ate
        cost_kf = kf * cost_per_target
        budget_curve.append(
            BudgetCurvePoint(
                budget_fraction=frac,
                target_users=kf,
                uplift_inc_conversions=float(u_inc),
                propensity_inc_conversions=float(p_inc),
                random_inc_conversions=float(r_inc),
                uplift_net_value=float(u_inc * value_per_conversion - cost_kf),
                propensity_net_value=float(p_inc * value_per_conversion - cost_kf),
            )
        )

    return TargetingPolicyComparison(
        budget_fraction=float(budget_fraction),
        total_eval_users=n,
        target_user_count=k,
        value_per_conversion=float(value_per_conversion),
        cost_per_target=float(cost_per_target),
        best_uplift_model=best_model_name,
        strategies=all_strategies,
        headline_gain_vs_propensity_pct=float(best_uplift_outcome.gain_vs_propensity_pct or 0.0),
        headline_gain_vs_random_pct=float(best_uplift_outcome.gain_vs_random_pct),
        budget_curve=budget_curve,
    )
