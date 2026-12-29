"""Streamlit frontend for UpLiftIQ Causal Uplift & Experimentation Copilot."""

from __future__ import annotations

import io
import json
import os
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from upliftiq.config import settings
from upliftiq.data.loaders import (
    generate_synthetic_uplift_data,
    load_criteo,
    load_hillstrom,
    load_uploaded_dataframe,
)
from upliftiq.experimentation.power import calculate_power_and_sample_size
from upliftiq.schemas import PowerRequest
from upliftiq.service import run_full_analysis
from upliftiq.tracking.mlflow_logger import list_recent_runs

def _normalize_api_url(raw: str) -> str:
    url = raw.strip().rstrip("/")
    if not url:
        return "http://localhost:8000"
    if url.startswith(("http://", "https://")):
        return url
    scheme = "https" if ".onrender.com" in url and ":" not in url else "http"
    return f"{scheme}://{url}"


API_URL = _normalize_api_url(os.getenv("UPLIFTIQ_API_URL", "http://localhost:8000"))

st.set_page_config(
    page_title="UpLiftIQ — Causal Uplift & Experimentation Copilot",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle layout polish for cleaner metric cards, readable font sizes, and spacing
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }
    [data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.82rem !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.35rem !important;
        line-height: 1.25 !important;
        white-space: normal !important;
        overflow-wrap: anywhere !important;
    }
    [data-testid="stMetricDelta"] {
        font-size: 0.78rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _read_uploaded_preview(filename: str, raw_bytes: bytes) -> pd.DataFrame:
    if filename.lower().endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(raw_bytes))
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1")
    if df.shape[1] == 1:
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), sep=None, engine="python", encoding="utf-8-sig")
        except Exception:
            pass
    return df


def _guess_index(cols: list[str], preferred: tuple[str, ...], fallback: int = 0) -> int:
    lowered = [c.lower() for c in cols]
    for p in preferred:
        if p in lowered:
            return lowered.index(p)
    return min(fallback, max(len(cols) - 1, 0))


def _check_api_health() -> bool:
    try:
        r = requests.get(f"{API_URL}/health", timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False


def _memo_to_markdown(res: dict) -> str:
    memo = res["memo"]
    audit = res["consistency_audit"]
    exp = res["experiment"]
    pol = res["targeting_policy"]
    lines = [
        f"# {memo['headline']}",
        "",
        f"- **Dataset:** {exp['dataset_name']}",
        f"- **Decision:** `{memo['decision']}` (Confidence: `{memo['confidence']}`)",
        f"- **Provider:** `{memo['provider_used']}`",
        f"- **Numeric Audit:** {audit['summary']}",
        f"- **Best Uplift Policy ({pol['budget_fraction'] * 100:.0f}% budget):** {pol['best_uplift_model']} ({pol['headline_gain_vs_propensity_pct']:+.2f}% vs propensity)",
        "",
        "## Executive Summary",
        memo["executive_summary"],
        "",
        "## Experiment Validity Assessment",
        memo["experiment_validity_assessment"],
        "",
        "## Uplift & Targeting Recommendation",
        memo["uplift_and_targeting_recommendation"],
        "",
        "## Key Risks",
        *[f"- {r}" for r in memo["key_risks"]],
        "",
        "## Next Actions",
        *[f"- {a}" for a in memo["next_actions"]],
    ]
    return "\n".join(lines)


st.title("UpLiftIQ — Causal Uplift & Experimentation Copilot")
st.caption(
    "Causal inference, CUPED variance reduction, Qini/AUUC uplift modeling, "
    "budget-constrained targeting policy, and grounded LLM decision memos."
)

# Sidebar configuration
with st.sidebar:
    st.header("Experiment Configuration")
    api_online = _check_api_health()
    gemini_env_ready = bool(settings.gemini_api_key or os.getenv("GEMINI_API_KEY"))
    st.caption(
        f"Backend API: {'🟢 Online' if api_online else '🟡 Offline (use Direct Mode)'} | "
        f"Env Gemini Key: {'🟢 Set' if gemini_env_ready else '⚪ Not Set'}"
    )

    execution_mode = st.radio(
        "Execution Mode",
        ["FastAPI Backend", "Direct In-Process"],
        index=0 if api_online else 1,
        help="Use FastAPI Backend when running uvicorn/Docker, or Direct In-Process for standalone Streamlit.",
    )
    data_source = st.selectbox(
        "Dataset Source",
        ["Upload CSV / Parquet", "Synthetic Causal Benchmark", "Hillstrom Email Dataset", "Criteo Uplift Dataset"],
        index=1,
    )

    budget_pct = st.slider("Targeting Budget (% of Users)", min_value=5, max_value=100, value=20, step=5)
    budget_fraction = budget_pct / 100.0
    mde_pct = st.slider("Target Relative MDE (%)", min_value=1, max_value=30, value=5, step=1)
    include_cf = st.checkbox("Include Causal Forest (EconML)", value=True)
    llm_provider = st.selectbox("Memo LLM Provider", ["auto", "gemini", "deterministic", "openai", "ollama"])
    llm_api_key = ""
    llm_model = ""
    if llm_provider in ("auto", "gemini", "openai"):
        llm_api_key = st.text_input(
            "Gemini / OpenAI API Key (optional)",
            type="password",
            help="Leave blank to use GEMINI_API_KEY / OPENAI_API_KEY from .env (or deterministic fallback).",
        )
    if llm_provider in ("gemini", "auto"):
        llm_model = st.selectbox(
            "Gemini Model (when using Gemini)",
            [
                "gemini-flash-lite-latest",
                "gemini-flash-latest",
                "gemini-3.1-flash-lite",
                "gemini-3-flash-preview",
                "gemini-pro-latest",
            ],
            index=0,
        )
    log_mlflow = st.checkbox("Track Run in MLflow", value=True)

    uploaded_file = None
    preview_df: pd.DataFrame | None = None
    treatment_col = "treatment"
    outcome_col = "conversion"
    covariate_cols_list: list[str] = []
    expected_ratio = 0.50
    value_per_conv = 50.0
    cost_per_target = 0.50
    n_rows = 20_000
    builtin_outcome = "visit"

    if data_source == "Upload CSV / Parquet":
        uploaded_file = st.file_uploader("Upload Experiment Data", type=["csv", "parquet"])
        if uploaded_file is not None:
            cache_key = f"{uploaded_file.name}:{uploaded_file.size}"
            if st.session_state.get("upload_cache_key") != cache_key:
                try:
                    st.session_state["upload_preview_df"] = _read_uploaded_preview(
                        uploaded_file.name, uploaded_file.getvalue()
                    )
                    st.session_state["upload_cache_key"] = cache_key
                except Exception as exc:
                    st.error(f"Could not parse uploaded file: {exc}")
                    st.session_state["upload_preview_df"] = None

            preview_df = st.session_state.get("upload_preview_df")
            if preview_df is not None and not preview_df.empty:
                cols = list(preview_df.columns)
                st.success(f"Loaded {len(preview_df):,} rows × {len(cols)} columns")
                trt_idx = _guess_index(cols, ("treatment", "treat", "variant", "group", "arm", "w"), 0)
                out_idx = _guess_index(
                    cols, ("conversion", "converted", "visit", "outcome", "y", "revenue", "spend"), min(1, len(cols) - 1)
                )
                treatment_col = st.selectbox("Treatment Column (2 arms)", cols, index=trt_idx)
                outcome_col = st.selectbox("Outcome Column", cols, index=out_idx)
                cov_candidates = [
                    c
                    for c in cols
                    if c not in (treatment_col, outcome_col) and pd.api.types.is_numeric_dtype(preview_df[c])
                ]
                covariate_cols_list = st.multiselect(
                    "CUPED Pre-Experiment Covariates (optional)",
                    cov_candidates,
                    default=[],
                )
        else:
            treatment_col = st.text_input("Treatment Column (0/1)", value="treatment")
            outcome_col = st.text_input("Outcome Column", value="conversion")

        expected_ratio = st.number_input("Expected Treatment Ratio", min_value=0.05, max_value=0.95, value=0.50, step=0.05)
        value_per_conv = st.number_input("Value per Conversion ($)", min_value=0.1, value=50.0, step=5.0)
        cost_per_target = st.number_input("Cost per Targeted User ($)", min_value=0.0, value=0.50, step=0.10)
    elif data_source == "Synthetic Causal Benchmark":
        n_rows = st.number_input("Rows", min_value=2000, max_value=200_000, value=20_000, step=5000)
        value_per_conv = st.number_input("Value per Conversion ($)", min_value=0.1, value=50.0, step=5.0)
        cost_per_target = st.number_input("Cost per Targeted User ($)", min_value=0.0, value=0.50, step=0.10)
    elif data_source == "Hillstrom Email Dataset":
        builtin_outcome = st.selectbox("Outcome", ["visit", "conversion"])
        value_per_conv = st.number_input(
            "Value per Conversion ($)", min_value=0.1, value=40.0 if builtin_outcome == "conversion" else 5.0
        )
        cost_per_target = st.number_input("Cost per Email ($)", min_value=0.0, value=0.05, step=0.01)
    elif data_source == "Criteo Uplift Dataset":
        builtin_outcome = st.selectbox("Outcome", ["visit", "conversion"])
        n_rows = st.number_input(
            "Sample Rows (up to 13,979,592)", min_value=10_000, max_value=14_000_000, value=200_000, step=50_000
        )
        value_per_conv = st.number_input(
            "Value per Conversion ($)", min_value=0.1, value=25.0 if builtin_outcome == "conversion" else 2.5
        )
        cost_per_target = st.number_input("Cost per Ad Target ($)", min_value=0.0, value=0.02, step=0.01)

    run_btn = st.button("Run Causal Experiment Analysis", type="primary", use_container_width=True)


def _execute_analysis() -> dict | None:
    if execution_mode == "FastAPI Backend":
        try:
            if data_source == "Upload CSV / Parquet":
                if uploaded_file is None:
                    st.warning("Please upload a CSV or Parquet file first.")
                    return None
                files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                data = {
                    "treatment_col": treatment_col,
                    "outcome_col": outcome_col,
                    "covariate_cols_json": json.dumps(covariate_cols_list),
                    "expected_treatment_ratio": str(expected_ratio),
                    "budget_fraction": str(budget_fraction),
                    "value_per_conversion": str(value_per_conv),
                    "cost_per_target": str(cost_per_target),
                    "mde_relative": str(mde_pct / 100.0),
                    "include_causal_forest": str(include_cf).lower(),
                    "llm_provider": llm_provider,
                    "llm_api_key": llm_api_key,
                    "llm_model": llm_model,
                    "log_to_mlflow": str(log_mlflow).lower(),
                }
                resp = requests.post(f"{API_URL}/analyze/upload", files=files, data=data, timeout=300)
            else:
                ds_key = {
                    "Synthetic Causal Benchmark": "synthetic",
                    "Hillstrom Email Dataset": "hillstrom",
                    "Criteo Uplift Dataset": "criteo",
                }[data_source]
                payload = {
                    "dataset": ds_key,
                    "n_rows": int(n_rows),
                    "outcome": builtin_outcome,
                    "budget_fraction": budget_fraction,
                    "value_per_conversion": value_per_conv,
                    "cost_per_target": cost_per_target,
                    "mde_relative": mde_pct / 100.0,
                    "include_causal_forest": include_cf,
                    "llm_provider": llm_provider,
                    "llm_api_key": llm_api_key or None,
                    "llm_model": llm_model or None,
                    "log_to_mlflow": log_mlflow,
                }
                resp = requests.post(f"{API_URL}/analyze/builtin", json=payload, timeout=300)

            if resp.status_code != 200:
                st.error(f"API Error ({resp.status_code}): {resp.text}")
                return None
            return resp.json()
        except requests.RequestException as exc:
            st.error(
                f"Could not reach FastAPI backend at {API_URL} ({exc}). "
                "Start the API with `uvicorn upliftiq.api.main:app` or switch to 'Direct In-Process'."
            )
            return None
    else:
        if data_source == "Upload CSV / Parquet":
            if uploaded_file is None:
                st.warning("Please upload a CSV or Parquet file first.")
                return None
            df = (
                preview_df.copy()
                if preview_df is not None
                else _read_uploaded_preview(uploaded_file.name, uploaded_file.getvalue())
            )
            ds = load_uploaded_dataframe(
                df=df,
                dataset_name=uploaded_file.name,
                treatment_col=treatment_col,
                outcome_col=outcome_col,
                covariate_cols=covariate_cols_list or None,
                expected_treatment_ratio=expected_ratio,
                value_per_conversion=value_per_conv,
                cost_per_target=cost_per_target,
            )
        elif data_source == "Synthetic Causal Benchmark":
            ds = generate_synthetic_uplift_data(n_rows=int(n_rows))
            ds.value_per_conversion = value_per_conv
            ds.cost_per_target = cost_per_target
        elif data_source == "Hillstrom Email Dataset":
            ds = load_hillstrom(outcome=builtin_outcome)
            ds.value_per_conversion = value_per_conv
            ds.cost_per_target = cost_per_target
        else:
            ds = load_criteo(max_rows=int(n_rows), outcome=builtin_outcome)
            ds.value_per_conversion = value_per_conv
            ds.cost_per_target = cost_per_target

        res = run_full_analysis(
            dataset=ds,
            budget_fraction=budget_fraction,
            mde_relative=mde_pct / 100.0,
            include_causal_forest=include_cf,
            llm_provider=llm_provider,
            llm_api_key=llm_api_key or None,
            llm_model=llm_model or None,
            log_to_mlflow=log_mlflow,
        )
        return res.model_dump()


if preview_df is not None and data_source == "Upload CSV / Parquet":
    with st.expander(f"Uploaded Dataset Preview ({uploaded_file.name} — {len(preview_df):,} rows)", expanded=False):
        st.dataframe(preview_df.head(5), use_container_width=True, hide_index=True)

if run_btn:
    with st.spinner("Running SRM checks, CUPED, bootstrap CIs, uplift learners, and grounded memo audit..."):
        try:
            result = _execute_analysis()
            if result is not None:
                st.session_state["upliftiq_result"] = result
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

res = st.session_state.get("upliftiq_result")

if res is not None:
    exp = res["experiment"]
    models = res["uplift_models"]
    policy = res["targeting_policy"]
    memo = res["memo"]
    audit = res["consistency_audit"]
    cuped = exp.get("cuped")

    # Executive Hero KPI strip (3 + 2 grid prevents text truncation on laptop viewports)
    best_short = policy["best_uplift_model"].replace(" (EconML)", "")
    k1, k2, k3 = st.columns(3)
    k1.metric("Decision", memo["decision"], f"Confidence: {memo['confidence']}")
    k2.metric("Numeric Audit", "PASSED" if audit["passed"] else "FAILED", f"{audit['matched_count']}/{audit['total_numbers_checked']} claims")
    k3.metric("Best Uplift Model", best_short, f"Qini={models[0]['qini_coefficient']:.4f}")

    k4, k5, k6 = st.columns(3)
    k4.metric(f"vs Propensity (@{policy['budget_fraction'] * 100:.0f}%)", f"{policy['headline_gain_vs_propensity_pct']:+.1f}%", f"vs Random: {policy['headline_gain_vs_random_pct']:+.1f}%")
    if cuped:
        k5.metric("CUPED Var. Reduction", f"{cuped['variance_reduction_pct']:.1f}%", f"SE: {cuped['raw_se']:.4f} → {cuped['cuped_se']:.4f}")
    else:
        k5.metric("CUPED Var. Reduction", "N/A", "No pre-exp covariates")
    k6.metric("Sample Size", f"{exp['n_total']:,}", f"SRM p={exp['srm']['p_value']:.4f}")

tabs = st.tabs(
    [
        "1. Diagnostics & CUPED",
        "2. Uplift & Qini",
        "3. Budget Policy",
        "4. Decision Memo",
        "5. Power Calculator",
        "6. MLflow Runs",
    ]
)

if res is None:
    with tabs[0]:
        st.info("Configure an experiment in the sidebar and click **Run Causal Experiment Analysis** to begin.")
else:
    exp = res["experiment"]
    models = res["uplift_models"]
    policy = res["targeting_policy"]
    memo = res["memo"]
    audit = res["consistency_audit"]

    with tabs[0]:
        st.subheader(f"Experiment Diagnostics: {exp['dataset_name']}")
        c1, c2 = st.columns(2)
        c1.metric("Total Users", f"{exp['n_total']:,}", f"Ctrl {exp['n_control']:,} / Trt {exp['n_treatment']:,}")
        c2.metric("Treatment vs Control", f"{exp['treatment_rate'] * 100:.2f}% vs {exp['control_rate'] * 100:.2f}%", f"{exp['relative_lift_pct']:+.2f}% rel lift")
        c3, c4 = st.columns(2)
        srm = exp["srm"]
        c3.metric("SRM Check", "FAILED" if srm["srm_detected"] else "PASSED", f"p={srm['p_value']:.4f}")
        cuped = exp.get("cuped")
        if cuped:
            c4.metric("CUPED Variance Reduction", f"{cuped['variance_reduction_pct']:.2f}%", f"p={cuped['p_value_cuped']:.4f}")
        else:
            c4.metric("CUPED", "Not Applied", "No pre-experiment covariates")

        if srm["srm_detected"]:
            st.error(srm["message"])
        else:
            st.success(srm["message"])

        b_raw = exp["bootstrap_raw"]
        b_cup = exp.get("bootstrap_cuped")

        if cuped and b_cup:
            fig_ci = go.Figure()
            fig_ci.add_trace(
                go.Scatter(
                    x=[b_raw["relative_lift_pct"]],
                    y=["Raw ATE"],
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=[b_raw["relative_ci_upper_pct"] - b_raw["relative_lift_pct"]],
                        arrayminus=[b_raw["relative_lift_pct"] - b_raw["relative_ci_lower_pct"]],
                    ),
                    mode="markers",
                    marker=dict(size=12),
                    name="Raw ATE 95% CI",
                )
            )
            fig_ci.add_trace(
                go.Scatter(
                    x=[b_cup["relative_lift_pct"]],
                    y=["CUPED ATE"],
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=[b_cup["relative_ci_upper_pct"] - b_cup["relative_lift_pct"]],
                        arrayminus=[b_cup["relative_lift_pct"] - b_cup["relative_ci_lower_pct"]],
                    ),
                    mode="markers",
                    marker=dict(size=12),
                    name="CUPED ATE 95% CI",
                )
            )
            fig_ci.add_vline(x=0.0, line_dash="dash", line_color="gray")
            fig_ci.update_layout(
                title="Raw vs CUPED Relative Lift & 95% Bootstrap Confidence Intervals",
                xaxis_title="Relative Lift (%)",
                height=260,
            )
            st.plotly_chart(fig_ci, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Bootstrap CI Summary (Raw ATE)**")
            raw_rows = pd.DataFrame(
                [
                    {"Metric": "ATE Estimate", "Value": f"{b_raw['estimate']:.6f}"},
                    {"Metric": "95% ATE CI", "Value": f"[{b_raw['ci_lower']:.6f}, {b_raw['ci_upper']:.6f}]"},
                    {"Metric": "Relative Lift", "Value": f"{b_raw['relative_lift_pct']:+.2f}%"},
                    {"Metric": "95% Rel. CI", "Value": f"[{b_raw['relative_ci_lower_pct']:+.2f}%, {b_raw['relative_ci_upper_pct']:+.2f}%]"},
                    {"Metric": "Significant", "Value": "Yes" if b_raw["is_statistically_significant"] else "No"},
                ]
            )
            st.dataframe(raw_rows, use_container_width=True, hide_index=True)
        with col_b:
            if cuped and b_cup:
                st.markdown("**CUPED Variance-Reduced Summary**")
                cup_rows = pd.DataFrame(
                    [
                        {"Metric": "Covariates", "Value": ", ".join(cuped["covariate_columns"])},
                        {"Metric": "Raw → CUPED SE", "Value": f"{cuped['raw_se']:.6f} → {cuped['cuped_se']:.6f}"},
                        {"Metric": "Variance Reduction", "Value": f"{cuped['variance_reduction_pct']:.2f}%"},
                        {"Metric": "CUPED ATE", "Value": f"{cuped['cuped_ate']:.6f}"},
                        {"Metric": "95% Rel. CI", "Value": f"[{b_cup['relative_ci_lower_pct']:+.2f}%, {b_cup['relative_ci_upper_pct']:+.2f}%]"},
                        {"Metric": "Significant", "Value": "Yes" if b_cup["is_statistically_significant"] else "No"},
                    ]
                )
                st.dataframe(cup_rows, use_container_width=True, hide_index=True)

    with tabs[1]:
        st.subheader("Uplift Model Leaderboard (Ranked by Qini Coefficient)")
        leaderboard_df = pd.DataFrame(
            [
                {
                    "Model": m["model_name"],
                    "Qini Coefficient": round(m["qini_coefficient"], 6),
                    "AUUC": round(m["auuc"], 6),
                    f"Top-{int(policy['budget_fraction'] * 100)}% Observed Uplift": f"{m['top_k_observed_uplift'] * 100:.2f}%",
                    "Train + Score (s)": round(m["train_seconds"], 2),
                }
                for m in models
            ]
        )
        st.dataframe(leaderboard_df, use_container_width=True, hide_index=True)

        fig = go.Figure()
        for m in models:
            fig.add_trace(
                go.Scatter(
                    x=[f * 100 for f in m["qini_fractions"]],
                    y=m["qini_values"],
                    mode="lines",
                    name=f"{m['model_name']} (Qini={m['qini_coefficient']:.4f})",
                )
            )
        if models:
            fig.add_trace(
                go.Scatter(
                    x=[f * 100 for f in models[0]["qini_fractions"]],
                    y=models[0]["qini_random_values"],
                    mode="lines",
                    name="Random Targeting",
                    line=dict(dash="dash", color="gray"),
                )
            )
        fig.update_layout(
            title="Qini Uplift Curves",
            xaxis_title="Targeted Population (%)",
            yaxis_title="Norm. Incremental Conv.",
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
            margin=dict(t=45, b=80, l=55, r=20),
            height=450,
        )
        st.plotly_chart(fig, use_container_width=True)

        best_m = models[0]
        dec_df = pd.DataFrame(best_m["decile_table"])
        bar_colors = ["#22c55e" if v >= 0 else "#ef4444" for v in dec_df["observed_uplift"]]
        fig_dec = go.Figure(
            data=[
                go.Bar(
                    x=[f"D{d}" for d in dec_df["decile"]],
                    y=dec_df["observed_uplift"] * 100.0,
                    marker_color=bar_colors,
                    name="Observed Uplift (%)",
                )
            ]
        )
        fig_dec.update_layout(
            title=f"Uplift by Decile — {best_m['model_name'].replace(' (EconML)', '')}",
            xaxis_title="Decile (D1 = Highest Uplift, D10 = Lowest)",
            yaxis_title="Observed Uplift (pp)",
            margin=dict(t=45, b=50, l=55, r=20),
            height=340,
        )
        st.plotly_chart(fig_dec, use_container_width=True)

    with tabs[2]:
        st.subheader(
            f"Budget-Constrained Targeting Policy ({policy['budget_fraction'] * 100:.0f}% Budget = {policy['target_user_count']:,} Eval Users)"
        )
        p1, p2, p3 = st.columns(3)
        p1.metric("Best Uplift Policy", policy["best_uplift_model"])
        p2.metric("Lift vs Propensity Targeting", f"{policy['headline_gain_vs_propensity_pct']:+.2f}%")
        p3.metric("Lift vs Random Targeting", f"{policy['headline_gain_vs_random_pct']:+.2f}%")

        strat_df = pd.DataFrame(
            [
                {
                    "Strategy": s["strategy_name"],
                    "Targeted Users": s["targeted_users"],
                    "Expected Inc. Conversions": round(s["estimated_incremental_conversions"], 2),
                    "Expected Inc. Revenue ($)": round(s["estimated_incremental_revenue"], 2),
                    "Targeting Cost ($)": round(s["targeting_cost"], 2),
                    "Net Value ($)": round(s["net_incremental_value"], 2),
                    "Gain vs Propensity (%)": round(s["gain_vs_propensity_pct"] or 0.0, 2),
                    "Gain vs Random (%)": round(s["gain_vs_random_pct"], 2),
                }
                for s in policy["strategies"]
            ]
        )
        st.dataframe(strat_df, use_container_width=True, hide_index=True)

        b_curve = policy.get("budget_curve") or []
        if b_curve:
            bc_df = pd.DataFrame(b_curve)
            fig_b = go.Figure()
            fig_b.add_trace(
                go.Scatter(
                    x=bc_df["budget_fraction"] * 100,
                    y=bc_df["uplift_net_value"],
                    mode="lines+markers",
                    name=f"{policy['best_uplift_model']} Net Value ($)",
                )
            )
            fig_b.add_trace(
                go.Scatter(
                    x=bc_df["budget_fraction"] * 100,
                    y=bc_df["propensity_net_value"],
                    mode="lines+markers",
                    name="Propensity Targeting Net Value ($)",
                )
            )
            fig_b.add_vline(x=policy["budget_fraction"] * 100, line_dash="dash", line_color="gray")
            fig_b.update_layout(
                title="Budget Sensitivity (5%–100% Targeted)",
                xaxis_title="Budget (% of Users)",
                yaxis_title="Net Value ($)",
                legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="left", x=0),
                margin=dict(t=45, b=80, l=55, r=20),
                height=380,
            )
            st.plotly_chart(fig_b, use_container_width=True)

    with tabs[3]:
        st.subheader("Grounded Decision Memo & Numeric-Consistency Audit")
        decision_color = {"SHIP": "green", "EXTEND_TEST": "orange", "DO_NOT_SHIP": "red"}[memo["decision"]]
        st.markdown(f"### Decision: :{decision_color}[{memo['decision']}] (Confidence: {memo['confidence']})")
        if memo.get("provider_note"):
            st.caption(f"Provider: `{memo['provider_used']}` — {memo['provider_note']}")
        st.markdown(f"**{memo['headline']}**")
        st.write(memo["executive_summary"])
        st.markdown("**Experiment Validity Assessment**")
        st.write(memo["experiment_validity_assessment"])
        st.markdown("**Uplift & Targeting Recommendation**")
        st.write(memo["uplift_and_targeting_recommendation"])

        c_risk, c_act = st.columns(2)
        with c_risk:
            st.markdown("**Key Risks**")
            for r in memo["key_risks"]:
                st.write(f"- {r}")
        with c_act:
            st.markdown("**Next Actions**")
            for a in memo["next_actions"]:
                st.write(f"- {a}")

        st.divider()
        if audit["passed"]:
            st.success(audit["summary"])
        else:
            st.error(audit["summary"])

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download Decision Memo (.md)",
            data=_memo_to_markdown(res),
            file_name="upliftiq_decision_memo.md",
            mime="text/markdown",
            use_container_width=True,
        )
        dl2.download_button(
            "Download Full Analysis (.json)",
            data=json.dumps(res, indent=2),
            file_name="upliftiq_full_analysis.json",
            mime="application/json",
            use_container_width=True,
        )

        with st.expander("View Structured JSON Memo & Consistency Audit Matches"):
            st.json(memo)
            if audit["matched_claims"]:
                st.dataframe(pd.DataFrame(audit["matched_claims"]), use_container_width=True, hide_index=True)
            if audit["mismatched_claims"]:
                st.dataframe(pd.DataFrame(audit["mismatched_claims"]), use_container_width=True, hide_index=True)

        if res.get("mlflow_run_id"):
            st.caption(f"Tracked in MLflow Run ID: `{res['mlflow_run_id']}`")

with tabs[4]:
    st.subheader("Power & Sample-Size Calculator")
    pc1, pc2, pc3 = st.columns(3)
    base_rate = pc1.number_input("Baseline Conversion Rate", min_value=0.001, max_value=0.99, value=0.05, step=0.005, format="%.4f")
    rel_mde = pc2.number_input("Target Relative MDE (e.g. 0.10 = 10%)", min_value=0.005, max_value=1.0, value=0.10, step=0.01)
    pwr_target = pc3.slider("Target Power", min_value=0.50, max_value=0.99, value=0.80, step=0.05)
    alpha_val = pc1.selectbox("Significance Level (alpha)", [0.01, 0.05, 0.10], index=1)
    trt_ratio = pc2.slider("Treatment Allocation Ratio", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
    curr_n = pc3.number_input("Current Total Sample Size (Optional)", min_value=100, value=20_000, step=1000)

    pwr_res = calculate_power_and_sample_size(
        PowerRequest(
            baseline_rate=base_rate,
            mde_relative=rel_mde,
            alpha=alpha_val,
            power=pwr_target,
            treatment_ratio=trt_ratio,
            current_total_n=int(curr_n),
        )
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Required Total N", f"{pwr_res.required_total_n:,}")
    m2.metric("Required Control N", f"{pwr_res.required_control_n:,}")
    m3.metric("Required Treatment N", f"{pwr_res.required_treatment_n:,}")
    m4.metric("Achieved Power at Current N", f"{(pwr_res.achieved_power or 0.0) * 100:.1f}%")

with tabs[5]:
    col_r1, col_r2 = st.columns([4, 1])
    col_r1.subheader("MLflow Tracked Experiment Runs")
    col_r2.button("Refresh Runs", use_container_width=True)
    if execution_mode == "FastAPI Backend":
        try:
            runs = requests.get(f"{API_URL}/runs", timeout=10).json()
        except Exception:
            runs = list_recent_runs()
    else:
        runs = list_recent_runs()

    if runs:
        st.dataframe(pd.DataFrame(runs), use_container_width=True, hide_index=True)
    else:
        st.info("No MLflow runs recorded yet. Run an experiment analysis to log the first run.")
