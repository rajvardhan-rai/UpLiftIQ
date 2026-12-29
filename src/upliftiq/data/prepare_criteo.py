"""CLI utility to download and convert the 14M-row Criteo Uplift dataset to Parquet."""

from __future__ import annotations

import argparse
from upliftiq.data.loaders import prepare_criteo_parquet


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and convert Criteo Uplift (~14M rows) to Parquet.")
    parser.add_argument("--chunksize", type=int, default=500_000, help="CSV streaming chunk size.")
    args = parser.parse_args()

    out_path = prepare_criteo_parquet(chunksize=args.chunksize)
    print(f"Criteo Uplift Parquet ready at: {out_path}")


if __name__ == "__main__":
    main()
