# UpLiftIQ

A causal uplift modeling and A/B testing web app built with Python, FastAPI, Streamlit, MLflow, and Docker.

Live demo: https://uplift-copilot.streamlit.app

## What it does
- Runs A/B test checks: Sample Ratio Mismatch (SRM), power calculation, CUPED variance reduction, and bootstrap confidence intervals.
- Trains uplift models (LightGBM S-, T-, and X-learners plus EconML CausalForestDML) and compares them to a propensity baseline using Qini, AUUC, and top-k% budget targeting.
- Generates a structured JSON decision memo (`SHIP`, `DO_NOT_SHIP`, `EXTEND_TEST`) using Gemini, OpenAI, Ollama, or a simple rule-based fallback, then checks that numbers in the memo match the computed stats.
- Logs runs to MLflow and serves everything through a FastAPI backend and Streamlit dashboard.

## Benchmark results (`outcome=visit`, `budget=20%`)

### Criteo Uplift (`13,979,592` rows)
Streamed from `.csv.gz` into ZSTD Parquet chunks before training.
- SRM: passed (`srm_detected = False`)
- Relative lift: `+27.07%` | CUPED variance reduction: `2.90%`
- Best 20% policy (`S-Learner`): `+7.39%` incremental visits vs propensity targeting (`+296.90%` vs random)
- Memo numeric check: `42/42` claims matched (MLflow run `86a56f6400a84971b92f9259174ab4d3`)

| Model | Qini | AUUC |
|---|---:|---:|
| S-Learner | 0.003838 | 0.009010 |
| X-Learner | 0.003457 | 0.008629 |
| Causal Forest (EconML) | 0.003361 | 0.008533 |
| T-Learner | 0.003340 | 0.008512 |

### Hillstrom Email (`64,000` rows)
- SRM: passed (`p = 0.8187`)
- Relative lift: `+57.35%` | CUPED variance reduction: `0.84%`
- Best 20% policy (`Causal Forest`): `+10.24%` incremental visits vs propensity targeting (`+47.05%` vs random)
- Memo numeric check: `42/42` claims matched

| Model | Qini | AUUC |
|---|---:|---:|
| Causal Forest (EconML) | 0.003665 | 0.034157 |
| X-Learner | 0.003645 | 0.034137 |
| S-Learner | 0.003555 | 0.034047 |
| T-Learner | 0.002597 | 0.033089 |

## How to run

With Docker Compose (copy `.env.example` to `.env`, optionally add `GEMINI_API_KEY`):
```bash
docker compose up -d --build
```
- Streamlit UI: `http://localhost:8501`
- FastAPI docs: `http://localhost:8000/docs`
- MLflow UI: `http://localhost:5000`

Locally with Python 3.12:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
pytest -v
python scripts/run_hillstrom_benchmark.py --outcome visit --budget 0.20
python scripts/run_criteo_benchmark.py --outcome visit --budget 0.20
```

## Deployment
- Streamlit Community Cloud: deployed from `streamlit_app.py` and `packages.txt` with `GEMINI_API_KEY` in secrets.
- Render: `render.yaml` deploys the FastAPI backend (`upliftiq-api`) and Streamlit UI (`upliftiq-ui`).
