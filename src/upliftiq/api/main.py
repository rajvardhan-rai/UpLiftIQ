"""FastAPI backend for UpLiftIQ Causal Uplift and Experimentation Copilot."""

from __future__ import annotations

import io
import json
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from upliftiq.data.loaders import (
    generate_synthetic_uplift_data,
    load_criteo,
    load_hillstrom,
    load_uploaded_dataframe,
)
from upliftiq.experimentation.power import calculate_power_and_sample_size
from upliftiq.llm.verifier import verify_memo_consistency
from upliftiq.schemas import (
    FullAnalysisResponse,
    NumericConsistencyReport,
    PowerRequest,
    PowerResult,
    StructuredDecisionMemo,
)
from upliftiq.service import run_full_analysis
from upliftiq.tracking.mlflow_logger import list_recent_runs

app = FastAPI(
    title="UpLiftIQ API",
    description="Causal Uplift Modeling, Experimentation Diagnostics, and Grounded Decision Memo API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class BuiltinAnalysisRequest(BaseModel):
    dataset: str = Field("synthetic", description="synthetic | hillstrom | criteo")
    n_rows: int = Field(20_000, ge=500, le=14_000_000)
    outcome: str = Field("visit", description="For hillstrom/criteo: visit or conversion")
    budget_fraction: float = Field(0.20, gt=0.01, le=1.0)
    value_per_conversion: float | None = Field(default=None, gt=0.0)
    cost_per_target: float | None = Field(default=None, ge=0.0)
    n_bootstrap: int = Field(1000, ge=100, le=5000)
    mde_relative: float = Field(0.05, gt=0.001, le=2.0)
    include_causal_forest: bool = True
    llm_provider: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None
    log_to_mlflow: bool = True
    seed: int = 42


class MemoVerifyRequest(BaseModel):
    memo: StructuredDecisionMemo
    stats_table: dict[str, float]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "upliftiq-api"}


@app.post("/power-calculator", response_model=PowerResult)
def power_calculator(req: PowerRequest) -> PowerResult:
    try:
        return calculate_power_and_sample_size(req)
    except (ValueError, json.JSONDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/analyze/builtin", response_model=FullAnalysisResponse)
def analyze_builtin(req: BuiltinAnalysisRequest) -> FullAnalysisResponse:
    try:
        key = req.dataset.lower()
        if key == "synthetic":
            ds = generate_synthetic_uplift_data(n_rows=req.n_rows, seed=req.seed)
        elif key == "hillstrom":
            ds = load_hillstrom(outcome=req.outcome)
        elif key == "criteo":
            ds = load_criteo(max_rows=req.n_rows, outcome=req.outcome, seed=req.seed)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported builtin dataset '{req.dataset}'.")

        if req.value_per_conversion is not None:
            ds.value_per_conversion = req.value_per_conversion
        if req.cost_per_target is not None:
            ds.cost_per_target = req.cost_per_target

        return run_full_analysis(
            dataset=ds,
            budget_fraction=req.budget_fraction,
            n_bootstrap=req.n_bootstrap,
            mde_relative=req.mde_relative,
            include_causal_forest=req.include_causal_forest,
            llm_provider=req.llm_provider,
            llm_api_key=req.llm_api_key,
            llm_model=req.llm_model,
            log_to_mlflow=req.log_to_mlflow,
            seed=req.seed,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/analyze/upload", response_model=FullAnalysisResponse)
async def analyze_upload(
    file: UploadFile = File(...),
    treatment_col: str = Form("treatment"),
    outcome_col: str = Form("conversion"),
    feature_cols_json: str = Form("[]"),
    covariate_cols_json: str = Form("[]"),
    expected_treatment_ratio: float = Form(0.5),
    budget_fraction: float = Form(0.20),
    value_per_conversion: float = Form(50.0),
    cost_per_target: float = Form(0.50),
    n_bootstrap: int = Form(1000),
    mde_relative: float = Form(0.05),
    include_causal_forest: bool = Form(True),
    llm_provider: str | None = Form(None),
    llm_api_key: str | None = Form(None),
    llm_model: str | None = Form(None),
    log_to_mlflow: bool = Form(True),
) -> FullAnalysisResponse:
    try:
        if not (0.05 <= expected_treatment_ratio <= 0.95):
            raise ValueError("expected_treatment_ratio must be between 0.05 and 0.95.")
        if not (0.01 <= budget_fraction <= 1.0):
            raise ValueError("budget_fraction must be between 0.01 and 1.0.")
        if not (100 <= n_bootstrap <= 5000):
            raise ValueError("n_bootstrap must be between 100 and 5000.")
        if not (0.001 <= mde_relative <= 2.0):
            raise ValueError("mde_relative must be between 0.001 and 2.0.")

        raw_bytes = await file.read()
        if not raw_bytes:
            raise ValueError("Uploaded file is empty.")
        filename = file.filename or "uploaded_experiment.csv"
        if filename.lower().endswith(".parquet"):
            df = pd.read_parquet(io.BytesIO(raw_bytes))
        else:
            try:
                df = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
            except UnicodeDecodeError:
                df = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1")
            if df.shape[1] == 1:
                try:
                    df = pd.read_csv(io.BytesIO(raw_bytes), sep=None, engine="python", encoding="utf-8-sig")
                except Exception:
                    pass

        parsed_features = json.loads(feature_cols_json) if feature_cols_json else []
        parsed_covs = json.loads(covariate_cols_json) if covariate_cols_json else []

        ds = load_uploaded_dataframe(
            df=df,
            dataset_name=filename,
            treatment_col=treatment_col,
            outcome_col=outcome_col,
            feature_cols=parsed_features or None,
            covariate_cols=parsed_covs or None,
            expected_treatment_ratio=expected_treatment_ratio,
            value_per_conversion=value_per_conversion,
            cost_per_target=cost_per_target,
        )

        return run_full_analysis(
            dataset=ds,
            budget_fraction=budget_fraction,
            n_bootstrap=n_bootstrap,
            mde_relative=mde_relative,
            include_causal_forest=include_causal_forest,
            llm_provider=llm_provider,
            llm_api_key=llm_api_key or None,
            llm_model=llm_model or None,
            log_to_mlflow=log_to_mlflow,
        )
    except (ValueError, json.JSONDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/memo/verify", response_model=NumericConsistencyReport)
def verify_memo(req: MemoVerifyRequest) -> NumericConsistencyReport:
    return verify_memo_consistency(req.memo, req.stats_table)


@app.get("/runs")
def get_runs(limit: int = 20) -> list[dict[str, Any]]:
    return list_recent_runs(limit=limit)
