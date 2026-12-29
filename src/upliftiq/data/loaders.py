"""Dataset loaders for Hillstrom, Criteo Uplift (~14M rows), custom CSVs, and causal benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

from upliftiq.config import settings

HILLSTROM_URL = (
    "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
CRITEO_URL = (
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz"
)
CRITEO_URLS = [
    CRITEO_URL,
    "https://go.criteo.net/criteo-research-uplift-v2.1.csv.gz",
]


@dataclass
class PreparedDataset:
    name: str
    df: pd.DataFrame
    treatment_col: str
    outcome_col: str
    feature_cols: list[str]
    covariate_cols: list[str]
    expected_treatment_ratio: float
    value_per_conversion: float
    cost_per_target: float


def generate_synthetic_uplift_data(
    n_rows: int = 20_000,
    treatment_ratio: float = 0.5,
    seed: int = 42,
    name: str = "Synthetic OmniChannel Promo",
) -> PreparedDataset:
    """Generate a realistic causal uplift dataset with heterogeneous treatment effects.

    Includes:
    - Pre-experiment covariate `pre_spend` strongly correlated with baseline conversion (for CUPED).
    - Sure-things (high baseline propensity, low uplift) vs Persuadables (moderate propensity, high uplift)
      vs Sleeping Dogs (negative uplift) so uplift models dramatically outperform propensity targeting.
    """
    rng = np.random.default_rng(seed)

    pre_spend = rng.lognormal(mean=2.0, sigma=0.9, size=n_rows).astype(np.float32)
    recency_days = rng.integers(1, 90, size=n_rows).astype(np.float32)
    engagement_score = rng.normal(0.0, 1.0, size=n_rows).astype(np.float32)
    visits_30d = rng.poisson(3.0, size=n_rows).astype(np.float32)
    is_mobile = rng.binomial(1, 0.55, size=n_rows).astype(np.float32)
    loyalty_tier = rng.integers(0, 4, size=n_rows).astype(np.float32)

    w = rng.binomial(1, treatment_ratio, size=n_rows).astype(np.int8)

    # Baseline conversion log-odds driven by pre_spend + loyalty (high propensity users)
    base_logit = (
        -2.6
        + 0.42 * np.log1p(pre_spend)
        + 0.25 * loyalty_tier
        - 0.015 * recency_days
        + 0.15 * visits_30d
    )
    p0 = 1.0 / (1.0 + np.exp(-base_logit))

    # True CATE: highest for moderate-engagement, recent mobile shoppers; negative for loyal high-spenders
    tau = (
        0.045 * np.tanh(engagement_score)
        + 0.035 * is_mobile
        + 0.030 * (recency_days < 30).astype(np.float32)
        - 0.055 * (loyalty_tier >= 2).astype(np.float32)
        + 0.020 * (pre_spend < 15.0).astype(np.float32)
    )

    p_obs = np.clip(p0 + w * tau, 0.005, 0.98)
    y = rng.binomial(1, p_obs).astype(np.int8)

    df = pd.DataFrame(
        {
            "pre_spend": pre_spend,
            "recency_days": recency_days,
            "engagement_score": engagement_score,
            "visits_30d": visits_30d,
            "is_mobile": is_mobile,
            "loyalty_tier": loyalty_tier,
            "treatment": w,
            "conversion": y,
        }
    )

    return PreparedDataset(
        name=name,
        df=df,
        treatment_col="treatment",
        outcome_col="conversion",
        feature_cols=[
            "pre_spend",
            "recency_days",
            "engagement_score",
            "visits_30d",
            "is_mobile",
            "loyalty_tier",
        ],
        covariate_cols=["pre_spend", "visits_30d"],
        expected_treatment_ratio=treatment_ratio,
        value_per_conversion=50.0,
        cost_per_target=0.50,
    )


def download_hillstrom(raw_dir: Path | None = None) -> Path:
    """Download the Hillstrom email marketing dataset (64,000 rows) if not cached."""
    target_dir = raw_dir or (settings.data_dir / "raw")
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "hillstrom.csv"
    if not out_path.exists():
        urllib.request.urlretrieve(HILLSTROM_URL, out_path)
    return out_path


def load_hillstrom(
    outcome: str = "visit",
    treatment_arm: str = "any_email",
    raw_dir: Path | None = None,
) -> PreparedDataset:
    """Load and encode the Hillstrom email marketing dataset.

    Args:
        outcome: 'visit' (~14.7% baseline) or 'conversion' (~0.9% baseline).
        treatment_arm: 'any_email' (Mens + Womens vs No E-Mail, 2/3 ratio),
                       'mens' (Mens vs No E-Mail, 1/2 ratio), or 'womens'.
    """
    csv_path = download_hillstrom(raw_dir=raw_dir)
    raw = pd.read_csv(csv_path)

    if treatment_arm == "mens":
        raw = raw[raw["segment"].isin(["Mens E-Mail", "No E-Mail"])].copy()
        w = (raw["segment"] == "Mens E-Mail").astype(np.int8)
        expected_ratio = 0.5
    elif treatment_arm == "womens":
        raw = raw[raw["segment"].isin(["Womens E-Mail", "No E-Mail"])].copy()
        w = (raw["segment"] == "Womens E-Mail").astype(np.int8)
        expected_ratio = 0.5
    else:
        w = (raw["segment"] != "No E-Mail").astype(np.int8)
        expected_ratio = 2.0 / 3.0

    y = raw[outcome].astype(np.int8)

    # Encode pre-treatment features cleanly
    features = pd.DataFrame(
        {
            "recency": raw["recency"].astype(np.float32),
            "history": raw["history"].astype(np.float32),
            "mens": raw["mens"].astype(np.float32),
            "womens": raw["womens"].astype(np.float32),
            "newbie": raw["newbie"].astype(np.float32),
            "zip_surburban": (raw["zip_code"] == "Surburban").astype(np.float32),
            "zip_urban": (raw["zip_code"] == "Urban").astype(np.float32),
            "channel_phone": (raw["channel"] == "Phone").astype(np.float32),
            "channel_web": (raw["channel"] == "Web").astype(np.float32),
            "channel_multichannel": (raw["channel"] == "Multichannel").astype(np.float32),
        },
        index=raw.index,
    )
    features["treatment"] = w
    features["outcome"] = y

    return PreparedDataset(
        name=f"Hillstrom Email ({treatment_arm}, outcome={outcome})",
        df=features.reset_index(drop=True),
        treatment_col="treatment",
        outcome_col="outcome",
        feature_cols=[c for c in features.columns if c not in ("treatment", "outcome")],
        covariate_cols=["history", "recency"],
        expected_treatment_ratio=expected_ratio,
        value_per_conversion=40.0 if outcome == "conversion" else 5.0,
        cost_per_target=0.05,
    )


def prepare_criteo_parquet(
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    chunksize: int = 500_000,
) -> Path:
    """Download Criteo Uplift (~13.98M rows) and convert to compact float32 Parquet in chunks."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw_base = raw_dir or (settings.data_dir / "raw")
    proc_base = processed_dir or (settings.data_dir / "processed")
    raw_base.mkdir(parents=True, exist_ok=True)
    proc_base.mkdir(parents=True, exist_ok=True)

    gz_path = raw_base / "criteo-research-uplift-v2.1.csv.gz"
    parquet_path = proc_base / "criteo_uplift.parquet"

    if parquet_path.exists():
        return parquet_path

    if not gz_path.exists():
        import httpx

        tmp_path = gz_path.with_suffix(".gz.part")
        last_err: Exception | None = None
        for url in CRITEO_URLS:
            try:
                with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
                    resp.raise_for_status()
                    with open(tmp_path, "wb") as f:
                        for chunk_bytes in resp.iter_bytes(chunk_size=1024 * 1024):
                            f.write(chunk_bytes)
                tmp_path.replace(gz_path)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
        if last_err is not None:
            raise last_err

    feature_cols = [f"f{i}" for i in range(12)]
    dtype_map = {col: "float32" for col in feature_cols}
    dtype_map.update({"treatment": "int8", "conversion": "int8", "visit": "int8", "exposure": "int8"})

    tmp_parquet = parquet_path.with_suffix(".parquet.part")
    writer: pq.ParquetWriter | None = None
    try:
        for chunk in pd.read_csv(gz_path, compression="gzip", chunksize=chunksize, dtype=dtype_map):
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp_parquet, table.schema, compression="zstd")
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    tmp_parquet.replace(parquet_path)

    return parquet_path


def load_criteo(
    parquet_path: Path | None = None,
    max_rows: int | None = 500_000,
    outcome: str = "visit",
    seed: int = 42,
) -> PreparedDataset:
    """Load Criteo Uplift from Parquet (full 13.98M rows if max_rows is None, or stratified/head sample)."""
    path = parquet_path or (settings.data_dir / "processed" / "criteo_uplift.parquet")
    if not path.exists():
        path = prepare_criteo_parquet()

    feature_cols = [f"f{i}" for i in range(12)]
    cols = feature_cols + ["treatment", outcome]

    if max_rows is None:
        df = pd.read_parquet(path, columns=cols)
    else:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        frames: list[pd.DataFrame] = []
        collected = 0
        for rg_idx in range(pf.num_row_groups):
            rg_df = pf.read_row_group(rg_idx, columns=cols).to_pandas()
            frames.append(rg_df)
            collected += len(rg_df)
            if collected >= max_rows:
                break
        df = pd.concat(frames, ignore_index=True).iloc[:max_rows].copy()

    if outcome != "conversion":
        df = df.rename(columns={outcome: "conversion"})

    return PreparedDataset(
        name=f"Criteo Uplift ({len(df):,} rows, outcome={outcome})",
        df=df,
        treatment_col="treatment",
        outcome_col="conversion",
        feature_cols=feature_cols,
        covariate_cols=["f0", "f1", "f2"],
        expected_treatment_ratio=0.85,
        value_per_conversion=25.0 if outcome == "conversion" else 2.5,
        cost_per_target=0.02,
    )


def _normalize_binary_treatment(series: pd.Series) -> np.ndarray:
    """Convert common binary treatment encodings (0/1, bool, control/treatment, A/B) to int8."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(np.int8).to_numpy()

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        unique_vals = sorted(numeric.unique().tolist())
        if set(unique_vals) == {0.0, 1.0}:
            return numeric.astype(np.int8).to_numpy()
        if len(unique_vals) != 2:
            raise ValueError(
                f"Treatment column must have exactly 2 arms (found {len(unique_vals)}: {unique_vals[:5]})."
            )
        return (numeric == unique_vals[1]).astype(np.int8).to_numpy()

    text = series.astype(str).str.strip()
    lower_set = {v.lower() for v in text.unique()}
    if len(lower_set) != 2:
        raise ValueError(
            f"Treatment column must have exactly 2 arms (found {len(lower_set)}: {sorted(lower_set)[:5]})."
        )

    control_tokens = {"0", "false", "no", "control", "ctrl", "baseline", "untreated", "no e-mail", "a"}
    treatment_tokens = {"1", "true", "yes", "treatment", "treated", "variant", "test", "b"}

    vals = sorted(text.unique().tolist())
    v0_low, v1_low = vals[0].lower(), vals[1].lower()
    if v1_low in control_tokens and v0_low not in control_tokens:
        ctrl_val = vals[1]
    elif v0_low in treatment_tokens and v1_low not in treatment_tokens:
        ctrl_val = vals[1]
    else:
        ctrl_val = vals[0]

    return (text != ctrl_val).astype(np.int8).to_numpy()


def _is_id_column(col_name: str, series: pd.Series, n_rows: int) -> bool:
    name_low = col_name.lower()
    if name_low in {"id", "user_id", "customer_id", "visitor_id", "session_id", "uuid", "index"}:
        return True
    if n_rows >= 100 and series.nunique(dropna=True) / n_rows > 0.98:
        if pd.api.types.is_integer_dtype(series) or pd.api.types.is_string_dtype(series) or series.dtype == object:
            if "id" in name_low or not pd.api.types.is_float_dtype(series):
                return True
    return False


def load_uploaded_dataframe(
    df: pd.DataFrame,
    dataset_name: str,
    treatment_col: str,
    outcome_col: str,
    feature_cols: list[str] | None = None,
    covariate_cols: list[str] | None = None,
    expected_treatment_ratio: float = 0.5,
    value_per_conversion: float = 50.0,
    cost_per_target: float = 0.50,
) -> PreparedDataset:
    """Validate and normalize a user-uploaded CSV/Parquet experiment DataFrame."""
    if treatment_col not in df.columns:
        raise ValueError(f"Treatment column '{treatment_col}' not found in uploaded file.")
    if outcome_col not in df.columns:
        raise ValueError(f"Outcome column '{outcome_col}' not found in uploaded file.")
    if treatment_col == outcome_col:
        raise ValueError("Treatment column and outcome column must be different.")

    clean_df = df.dropna(subset=[treatment_col, outcome_col]).copy()
    if len(clean_df) < 50:
        raise ValueError(f"Dataset must have at least 50 non-null rows (found {len(clean_df)}).")

    w_arr = _normalize_binary_treatment(clean_df[treatment_col])
    n_trt = int(np.sum(w_arr == 1))
    n_ctrl = int(np.sum(w_arr == 0))
    if n_trt < 10 or n_ctrl < 10:
        raise ValueError(
            f"Both treatment and control arms need at least 10 rows (got control={n_ctrl}, treatment={n_trt})."
        )
    clean_df[treatment_col] = w_arr

    # Parse outcome cleanly (supports numeric or boolean)
    if pd.api.types.is_bool_dtype(clean_df[outcome_col]):
        clean_df[outcome_col] = clean_df[outcome_col].astype(np.float32)
    else:
        parsed_y = pd.to_numeric(clean_df[outcome_col], errors="coerce")
        if parsed_y.isna().all():
            raise ValueError(f"Outcome column '{outcome_col}' must be numeric or boolean.")
        clean_df = clean_df.loc[parsed_y.notna()].copy()
        clean_df[outcome_col] = parsed_y.loc[parsed_y.notna()].astype(np.float32)

    clean_df = clean_df.replace([np.inf, -np.inf], np.nan).dropna(subset=[outcome_col])

    # Select candidate feature columns
    if feature_cols is None:
        candidate_cols = [
            c
            for c in clean_df.columns
            if c not in (treatment_col, outcome_col) and not _is_id_column(c, clean_df[c], len(clean_df))
        ]
    else:
        candidate_cols = [c for c in feature_cols if c in clean_df.columns and c not in (treatment_col, outcome_col)]

    numeric_frames: list[pd.DataFrame] = []
    cov_set = set(covariate_cols or [])
    final_covs: list[str] = []

    for col in candidate_cols:
        s = clean_df[col]
        if pd.api.types.is_bool_dtype(s):
            col_vals = s.astype(np.float32)
            if col_vals.nunique(dropna=True) > 1:
                numeric_frames.append(col_vals.to_frame(name=col))
                if col in cov_set:
                    final_covs.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            col_vals = pd.to_numeric(s, errors="coerce")
            med = float(col_vals.median()) if col_vals.notna().any() else 0.0
            col_vals = col_vals.fillna(med).astype(np.float32)
            if col_vals.nunique(dropna=True) > 1:
                numeric_frames.append(col_vals.to_frame(name=col))
                if col in cov_set:
                    final_covs.append(col)
        else:
            # Low-cardinality categorical encoding for real-world marketing/product CSVs
            n_uniq = int(s.nunique(dropna=True))
            if 2 <= n_uniq <= 25:
                dummies = pd.get_dummies(s.fillna("MISSING").astype(str), prefix=col, drop_first=True, dtype=np.float32)
                numeric_frames.append(dummies)

    if not numeric_frames:
        raise ValueError(
            "No usable non-constant numeric or categorical feature columns found for uplift modeling."
        )

    feat_df = pd.concat(numeric_frames, axis=1)
    # Deduplicate column names if dummy encoding collided with existing names
    feat_df = feat_df.loc[:, ~feat_df.columns.duplicated()]
    final_features = list(feat_df.columns)

    out_df = feat_df.copy()
    out_df[treatment_col] = clean_df[treatment_col].to_numpy(dtype=np.int8)
    out_df[outcome_col] = clean_df[outcome_col].to_numpy(dtype=np.float32)

    return PreparedDataset(
        name=dataset_name,
        df=out_df.reset_index(drop=True),
        treatment_col=treatment_col,
        outcome_col=outcome_col,
        feature_cols=final_features,
        covariate_cols=[c for c in final_covs if c in final_features],
        expected_treatment_ratio=expected_treatment_ratio,
        value_per_conversion=value_per_conversion,
        cost_per_target=cost_per_target,
    )
