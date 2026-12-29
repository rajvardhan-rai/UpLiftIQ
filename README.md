# UpLiftIQ — Causal Uplift & Experimentation Copilot

**UpLiftIQ** is an end-to-end causal experimentation and uplift modeling platform built to answer:
> *"Who should we target, and did the intervention actually cause the lift?"*

## Core Capabilities

1. **Experiment Analysis Engine (`src/upliftiq/experimentation/`)**
   - **Sample-Ratio-Mismatch (SRM)**: Chi-square goodness-of-fit check against expected traffic allocation.
   - **Power & Sample-Size Calculator**: Two-proportion normal approximation with unequal allocation support and achieved-power diagnostics.
   - **CUPED Variance Reduction**: Multi-covariate pooled OLS adjustment $Y_{\text{cuped}} = Y - (X - \bar{X})\theta$ with SE & p-value comparison.
   - **Scalable Bootstrap Confidence Intervals**: Exact Binomial stratified bootstrap for binary outcomes (scales to 14M rows in milliseconds) + Bag of Little Bootstraps for large continuous metrics.

2. **Causal Uplift Modeling & Qini Evaluation (`src/upliftiq/uplift/`)**
   - **S-Learner, T-Learner, X-Learner** (LightGBM base learners) and **Causal Forest** (`econml.dml.CausalForestDML`).
   - Evaluated via **Qini Curves**, **AUUC**, **Qini Coefficient**, and **Observed Uplift by Decile** (not classification accuracy).

3. **Budget-Constrained Targeting Policy (`src/upliftiq/uplift/policy.py`)**
   - Simulates targeting the top $k\%$ (default **20%**) of users under fixed unit economics.
   - Compares uplift-ranked targeting against **Propensity Targeting** ($P(Y=1 \mid X)$) and **Random Targeting**, reporting incremental conversions, incremental revenue, net value, and `% improvement over propensity`.

4. **Grounded LLM Decision-Memo Layer (`src/upliftiq/llm/`)**
   - Generates structured JSON `SHIP` / `DO_NOT_SHIP` / `EXTEND_TEST` memos (supports OpenAI, Gemini, Ollama, or zero-key deterministic grounded synthesis).
   - **Automated Numeric-Consistency Guardrail**: Extracts every numeric claim from the memo and verifies it against the canonical computed `stats_table`, flagging ungrounded/hallucinated figures and retrying on mismatch.

5. **Production App Stack**
   - **FastAPI** backend (`src/upliftiq/api/main.py`)
   - **Streamlit** interactive frontend (`src/upliftiq/ui/app.py`)
   - **MLflow** run tracking (`src/upliftiq/tracking/mlflow_logger.py`)
   - **Docker & Docker Compose** (`Dockerfile`, `docker-compose.yml`)

## Quickstart (Local Python 3.12)

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Run test suite
pytest -v

# 3. Start FastAPI backend
uvicorn upliftiq.api.main:app --reload --port 8000

# 4. Start Streamlit frontend (in a second terminal)
streamlit run src/upliftiq/ui/app.py --server.port 8501
```

## Datasets & Benchmarks

- **Hillstrom Email Dataset (64,000 rows)**:
  ```powershell
  python scripts/run_hillstrom_benchmark.py --outcome visit --budget 0.20
  ```
- **Criteo Uplift Prediction Dataset (~13.98M rows)**:
  Streams the compressed CSV into compact `float32`/`int8` ZSTD Parquet chunks (`data/processed/criteo_uplift.parquet`) and runs chunked scoring:
  ```powershell
  python scripts/run_criteo_benchmark.py --outcome visit --budget 0.20
  ```

## Docker Compose

```bash
docker compose up --build
```
- FastAPI Docs: `http://localhost:8000/docs`
- Streamlit App: `http://localhost:8501`
- MLflow UI: `http://localhost:5000`

## Cloud Deployment

- **Option 1 — Render Blueprint (Full Docker Stack: FastAPI + Streamlit)**
  1. Connect your GitHub repo on [Render](https://dashboard.render.com/) via **New → Blueprint** (auto-detects [`render.yaml`](render.yaml)).
  2. Set `GEMINI_API_KEY` in the Render service environment variables.
  3. Every push to `main` runs GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) and auto-deploys.

- **Option 2 — Streamlit Community Cloud (Always-On Free UI)**
  1. Deploy directly from `streamlit_app.py` (with `packages.txt` providing `libgomp1`).
  2. Add `GEMINI_API_KEY` and `GEMINI_MODEL = "gemini-flash-lite-latest"` under **App Settings → Secrets** (runs in Direct In-Process mode or connects to your FastAPI URL via `UPLIFTIQ_API_URL`).
