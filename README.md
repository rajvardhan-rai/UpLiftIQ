# UpLiftIQ — Causal Uplift & Experimentation Copilot

[![UpLiftIQ CI](https://github.com/rajvardhan-rai/UpLiftIQ/actions/workflows/ci.yml/badge.svg)](https://github.com/rajvardhan-rai/UpLiftIQ/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white)

> **Live App:** **[https://uplift-copilot.streamlit.app](https://uplift-copilot.streamlit.app)**

Most ML projects predict *who will buy or churn* (propensity modeling). Real experimentation teams ask a causal question:
**"Who should we target, and did the intervention actually cause the lift?"**

**UpLiftIQ** is an end-to-end causal experimentation, uplift modeling, budget-constrained targeting, and grounded LLM decision-memo platform validated on **13.98M rows** (Criteo Uplift) and **64K rows** (Hillstrom Email).

---

## Architecture

```mermaid
flowchart LR
    A["Experiment Data (CSV / Parquet / Criteo 14M / Hillstrom 64K)"] --> B["Experiment Engine (SRM, Power, CUPED, Bootstrap CI)"]
    A --> C["Uplift Learners (S-, T-, X-Learner, EconML Causal Forest)"]
    B --> D["Canonical Stats Table"]
    C --> E["Qini / AUUC + Top-k% Budget Policy vs Propensity & Random"]
    E --> D
    D --> F["Gemini Structured JSON Memo + Numeric-Consistency Audit"]
    D --> G["MLflow Run & Artifact Tracking"]
    F --> H["FastAPI + Streamlit Dashboard"]
    G --> H
```

---

## Verified Benchmark Results

### 1. Criteo Uplift Prediction Dataset (`13,979,592` rows, `outcome=visit`, `budget=20%`)
Streamed from `.csv.gz` into compact `float32`/`int8` ZSTD Parquet chunks (`data/processed/criteo_uplift.parquet`):
- **Sample-Ratio-Mismatch (SRM):** Passed (`srm_detected = False`)
- **Relative Lift:** `+27.07%` | **CUPED Variance Reduction:** `2.90%`
- **Best 20% Budget Policy (`S-Learner`):** **`+7.39%`** incremental conversions over Propensity Targeting (**`+296.90%`** over Random Targeting)
- **Grounded Memo Audit:** **PASSED** (`42/42` numeric claims verified), MLflow Run `86a56f6400a84971b92f9259174ab4d3`

| Model | Qini Coefficient | AUUC |
|---|---:|---:|
| **S-Learner** | `0.003838` | `0.009010` |
| **X-Learner** | `0.003457` | `0.008629` |
| **Causal Forest (EconML)** | `0.003361` | `0.008533` |
| **T-Learner** | `0.003340` | `0.008512` |

### 2. Hillstrom Email Marketing Dataset (`64,000` rows, `outcome=visit`, `budget=20%`)
- **SRM:** Passed (`p = 0.8187`) | **Relative Lift:** `+57.35%` | **CUPED Variance Reduction:** `0.84%`
- **Best 20% Budget Policy (`Causal Forest`):** **`+10.24%`** incremental conversions over Propensity Targeting (**`+47.05%`** over Random Targeting)
- **Grounded Memo Audit:** **PASSED** (`42/42` numeric claims verified)

| Model | Qini Coefficient | AUUC |
|---|---:|---:|
| **Causal Forest (EconML)** | `0.003665` | `0.034157` |
| **X-Learner** | `0.003645` | `0.034137` |
| **S-Learner** | `0.003555` | `0.034047` |
| **T-Learner** | `0.002597` | `0.033089` |

---

## Key Capabilities

1. **Experiment Analysis Engine ([`src/upliftiq/experimentation/`](src/upliftiq/experimentation/))**
   - **Sample-Ratio-Mismatch (SRM):** Chi-square goodness-of-fit test (`alpha = 0.001`) catching broken traffic splits before analysis.
   - **Power & Sample-Size Calculator:** Two-proportion normal approximation supporting unequal allocation and achieved-power diagnostics.
   - **CUPED Variance Reduction:** Multi-covariate pooled OLS adjustment $Y_{\text{cuped}} = Y - (X - \bar{X})\theta$ reducing estimator standard error.
   - **Scalable Bootstrap CIs:** Exact Binomial stratified resampling for binary outcomes (runs on 14M rows in milliseconds) + Bag of Little Bootstraps for large continuous metrics.

2. **Causal Uplift Modeling & Policy Simulation ([`src/upliftiq/uplift/`](src/upliftiq/uplift/))**
   - **Meta-Learners & Causal Trees:** LightGBM-based **S-, T-, and X-Learners** plus **EconML `CausalForestDML`**, benchmarked against a non-causal **Propensity Baseline** ($P(Y=1 \mid X)$).
   - **Causal Ranking Metrics:** Evaluated with **Qini curves**, **AUUC**, **Qini coefficient**, and **Observed Uplift by Decile** (exposing negative-uplift "Sleeping Dogs").
   - **Budget-Constrained Targeting Policy:** Simulates targeting the top-$k\%$ (default 20%) of users and computes incremental conversions, incremental revenue, targeting cost, net value, and budget sensitivity (`5%–100%`).

3. **Grounded LLM Decision Memo & Guardrail ([`src/upliftiq/llm/`](src/upliftiq/llm/))**
   - Produces structured JSON `SHIP` / `DO_NOT_SHIP` / `EXTEND_TEST` memos via **Google Gemini** (`responseSchema`), OpenAI, Ollama, or a zero-key deterministic synthesizer.
   - **Automated Numeric-Consistency Verifier:** Parses every numeric claim in the memo and verifies it against the canonical computed `stats_table` within rounding tolerance, triggering an automatic correction retry if any number is ungrounded.

4. **Production Engineering Stack**
   - **FastAPI** REST API ([`src/upliftiq/api/main.py`](src/upliftiq/api/main.py)) with resilient CSV/Parquet upload ingestion (categorical auto-encoding, BOM/semicolon handling, string arm normalization).
   - **Streamlit** interactive dashboard ([`src/upliftiq/ui/app.py`](src/upliftiq/ui/app.py)) with smart upload preview, Plotly curves, and `.md`/`.json` report exports.
   - **MLflow** run & artifact tracking ([`src/upliftiq/tracking/mlflow_logger.py`](src/upliftiq/tracking/mlflow_logger.py)).
   - **Docker Compose** ([`docker-compose.yml`](docker-compose.yml)) + **GitHub Actions CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

---

## Project Structure

```text
UpLiftIQ/
├── .github/workflows/ci.yml      # Pytest + Docker build CI
├── Dockerfile                    # Multi-service Python 3.12 container
├── docker-compose.yml            # MLflow (:5000) + FastAPI (:8000) + Streamlit (:8501)
├── render.yaml                   # Render Docker Blueprint
├── streamlit_app.py              # Streamlit Community Cloud entrypoint
├── scripts/
│   ├── docker_up.ps1             # Local Docker Desktop launch helper
│   ├── run_hillstrom_benchmark.py
│   └── run_criteo_benchmark.py   # Full 13.98M-row Criteo benchmark
├── src/upliftiq/
│   ├── data/                     # Hillstrom, Criteo Parquet streamer, messy CSV normalizer
│   ├── experimentation/          # SRM, power, CUPED, scalable bootstrap
│   ├── uplift/                   # S/T/X-learners, CausalForestDML, Qini/AUUC, budget policy
│   ├── llm/                      # Gemini/OpenAI/Ollama/deterministic memo + numeric audit
│   ├── tracking/                 # MLflow experiment & artifact logger
│   ├── api/                      # FastAPI endpoints (/health, /analyze/*, /power-calculator, /runs)
│   └── ui/                       # Streamlit dashboard
└── tests/                        # 17 unit, edge-case, performance, and API integration tests
```

---

## Quickstart

### 1. Docker Compose (Recommended Local Full Stack)
Copy `.env.example` to `.env` (optionally add `GEMINI_API_KEY`) and run:
```bash
docker compose up -d --build
```
- **Streamlit UI:** `http://localhost:8501`
- **FastAPI Docs:** `http://localhost:8000/docs`
- **MLflow UI:** `http://localhost:5000`

### 2. Local Python Environment & Benchmarks
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .

# Run full test suite (17 tests)
pytest -v

# Run 64K-row Hillstrom benchmark
python scripts/run_hillstrom_benchmark.py --outcome visit --budget 0.20

# Run full 13.98M-row Criteo benchmark (streams to ZSTD Parquet first)
python scripts/run_criteo_benchmark.py --outcome visit --budget 0.20
```

---

## Deployment

- **Streamlit Community Cloud (Live):** Deployed directly from [`streamlit_app.py`](streamlit_app.py) + [`packages.txt`](packages.txt) with `GEMINI_API_KEY` configured in Streamlit Secrets.
- **Render Blueprint:** [`render.yaml`](render.yaml) deploys `upliftiq-api` (FastAPI) and `upliftiq-ui` (Streamlit) as managed Docker services with auto-deploy on `main`.
