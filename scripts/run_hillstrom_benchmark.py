"""Run the end-to-end Hillstrom Email Marketing (64,000 rows) causal uplift benchmark."""

from __future__ import annotations

import argparse
from upliftiq.data.loaders import load_hillstrom
from upliftiq.service import run_full_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hillstrom Email causal uplift benchmark.")
    parser.add_argument("--outcome", default="visit", choices=["visit", "conversion"])
    parser.add_argument("--arm", default="any_email", choices=["any_email", "mens", "womens"])
    parser.add_argument("--budget", type=float, default=0.20)
    parser.add_argument("--no-cf", action="store_true", help="Skip Causal Forest for faster run.")
    args = parser.parse_args()

    print(f"Loading Hillstrom dataset (arm={args.arm}, outcome={args.outcome})...")
    ds = load_hillstrom(outcome=args.outcome, treatment_arm=args.arm)
    res = run_full_analysis(
        dataset=ds,
        budget_fraction=args.budget,
        include_causal_forest=not args.no_cf,
        log_to_mlflow=True,
    )

    print("\n=== Experiment Summary ===")
    print(f"Dataset: {res.experiment.dataset_name}")
    print(f"Rows: {res.experiment.n_total:,} | SRM detected: {res.experiment.srm.srm_detected} (p={res.experiment.srm.p_value:.4f})")
    print(f"Relative Lift: {res.experiment.relative_lift_pct:+.2f}%")
    if res.experiment.cuped:
        print(f"CUPED Variance Reduction: {res.experiment.cuped.variance_reduction_pct:.2f}%")

    print("\n=== Uplift Leaderboard ===")
    for m in res.uplift_models:
        print(f"  {m.model_name:24s} | Qini={m.qini_coefficient:.6f} | AUUC={m.auuc:.6f}")

    print("\n=== Budget Targeting Policy ===")
    print(f"Best Policy: {res.targeting_policy.best_uplift_model} @ {args.budget * 100:.0f}% budget")
    print(f"Gain vs Propensity: {res.targeting_policy.headline_gain_vs_propensity_pct:+.2f}%")
    print(f"Gain vs Random:     {res.targeting_policy.headline_gain_vs_random_pct:+.2f}%")

    print("\n=== Decision Memo & Consistency Audit ===")
    print(f"Decision: {res.memo.decision} ({res.memo.confidence}) -> {res.memo.headline}")
    print(f"Audit: {res.consistency_audit.summary}")
    print(f"MLflow Run ID: {res.mlflow_run_id}")


if __name__ == "__main__":
    main()
