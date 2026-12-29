"""Run the Criteo Uplift (~13.98M rows) causal uplift & budget policy benchmark."""

from __future__ import annotations

import argparse
from upliftiq.data.loaders import load_criteo, prepare_criteo_parquet
from upliftiq.service import run_full_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Criteo Uplift (~14M rows) benchmark.")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional row limit; omit to run on all ~13.98M rows from Parquet.",
    )
    parser.add_argument("--outcome", default="visit", choices=["visit", "conversion"])
    parser.add_argument("--budget", type=float, default=0.20)
    parser.add_argument("--max-train-rows", type=int, default=1_000_000)
    parser.add_argument("--no-cf", action="store_true", help="Skip Causal Forest for faster execution.")
    args = parser.parse_args()

    print("Ensuring Criteo Uplift Parquet is prepared...")
    parquet_path = prepare_criteo_parquet()
    print(f"Loading Criteo from {parquet_path} (max_rows={args.max_rows or 'FULL ~14M'})...")
    ds = load_criteo(parquet_path=parquet_path, max_rows=args.max_rows, outcome=args.outcome)

    res = run_full_analysis(
        dataset=ds,
        budget_fraction=args.budget,
        include_causal_forest=not args.no_cf,
        max_train_rows=args.max_train_rows,
        log_to_mlflow=True,
    )

    print("\n=== Criteo Experiment Summary ===")
    print(f"Rows: {res.experiment.n_total:,} | SRM detected: {res.experiment.srm.srm_detected}")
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
    print(f"Audit: {res.consistency_audit.summary}")
    print(f"MLflow Run ID: {res.mlflow_run_id}")


if __name__ == "__main__":
    main()
