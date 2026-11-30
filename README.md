<h1 align="center">ChurnGuard</h1>

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![DVC](https://img.shields.io/badge/DVC-945DD6?style=for-the-badge&logo=dvc&logoColor=white)](https://dvc.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](https://pytest.org/)
[![Ruff](https://img.shields.io/badge/Ruff-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)

ChurnGuard is an end-to-end machine-learning and MLOps project for predicting telecom customer churn. It takes Telco customer data through validation, reproducible preparation, model evaluation, governed promotion, API serving, and post-deployment monitoring.

The project makes the model lifecycle explicit: data and pipeline settings are versioned, candidates must clear measurable quality gates before promotion, and production behavior can be monitored for drift and realized performance.

## What it delivers

- **Reproducible data preparation** — Pandera validation, deterministic splits, DVC-tracked inputs, and parameterized pipeline settings.
- **Model development** — reusable preprocessing, feature-selection experiments, baseline comparisons, and hyperparameter tuning tracked in MLflow.
- **Governed promotion** — automated holdout-metric gates, MLflow registry aliases, a serving-ready model export, and rollback support.
- **Prediction API** — a FastAPI service for health checks, model metadata, single-customer predictions, and batch inference.
- **Operational monitoring** — data-drift checks, realized-performance calculations, PostgreSQL persistence, Evidently reports where available, and retraining triggers.
- **Engineering quality** — automated tests, Ruff linting, GitHub Actions CI, environment-based configuration, and clear local-development commands.

## Current production candidate

The checked-in production metadata describes an approved tuned Random Forest pipeline using correlation-filtered features.

| Metric | Holdout result | Minimum gate |
| --- | ---: | ---: |
| Accuracy | 0.7516 | — |
| Precision | 0.5211 | 0.48 |
| Recall | 0.7914 | 0.70 |
| F1 score | 0.6285 | 0.58 |
| ROC-AUC | 0.8441 | 0.80 |

The current metadata identifies the serving model as `churnguard-model` version `v2`. The production gates are configured in [`params.yaml`](params.yaml), so they remain reviewable and reproducible rather than being embedded in code.

## Architecture

```mermaid
flowchart LR
    source["Telco CSV<br/>(DVC)"] --> ingest["Validation and split"]
    ingest --> train_test["Train and test datasets"]
    ingest --> reference["Reference dataset"]
    train_test --> experiments["Feature selection and model experiments"]
    experiments --> tuning["Hyperparameter tuning"]
    experiments -. tracking .-> mlflow[("MLflow tracking")]
    tuning -. tracking .-> mlflow
    tuning --> gates{"Registry quality gates"}
    gates -->|Approved| artifact["Production model artifacts"]

    clients["Clients"] --> api["FastAPI"]
    api --> model["Production scikit-learn pipeline"]
    artifact --> model
    model --> predictions["Churn predictions"]
    predictions --> monitoring["Drift and performance monitoring"]
    reference --> monitoring
    monitoring --> postgres[("PostgreSQL")]
    postgres --> decision{"Retraining thresholds breached?"}
    decision -->|Yes| retraining["Retrain and re-evaluate"]
    retraining --> gates
```

## Repository layout

```text
.
├── .github/workflows/     # Continuous integration workflow
├── api/                   # FastAPI app, prediction logic, and Pydantic schemas
├── data/                  # DVC-tracked raw data and generated data products
├── database/schema.sql    # PostgreSQL/Supabase schema
├── docs/                  # Project documentation and images
├── models/                # Candidate and production pipeline exports/metadata
├── reports/               # Generated EDA, experiment, tuning, and monitoring reports
├── src/
│   ├── features/          # Feature selection and evaluation
│   ├── ingestion/         # Cleaning, schema validation, splitting, database helpers
│   ├── monitoring/        # Drift and realized-performance monitoring
│   ├── preprocessing/     # EDA and sklearn preprocessing
│   ├── registry/          # Validation, promotion, and rollback
│   └── training/          # Experiments, tuning, and retraining orchestration
├── tests/                 # Automated tests
├── dvc.yaml               # Reproducible DVC pipeline stage
├── params.yaml            # Data, modeling, registry, and retraining configuration
├── requirements.txt       # Python dependencies
└── runtime.txt            # Deployment Python runtime pin
```

## Prerequisites

- Python **3.12.7** (pinned in [`runtime.txt`](runtime.txt))
- Git
- [DVC](https://dvc.org/) access to the configured remote, when retrieving data externally
- PostgreSQL-compatible database access only for database seeding, monitoring, or retraining workflows

## Quick start

Run all commands from the repository root.

### 1. Create a virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

### 2. Configure environment variables

```powershell
Copy-Item .env.example .env
```

Edit `.env` to match the capabilities you will use. The file is excluded from source control; do not commit credentials.

| Variable | Required for | Notes |
| --- | --- | --- |
| `APP_ENV` | Application labeling | Defaults to the value in `.env.example`. |
| `MLFLOW_TRACKING_URI` | Remote MLflow tracking | Defaults to local `sqlite:///mlflow.db`. |
| `MLFLOW_EXPERIMENT_NAME` | Experiment organization | Used by experiment and tuning runs. |
| `SUPABASE_DB_URL` | Database seed, monitoring, and retraining | PostgreSQL-compatible connection URL. |
| `API_KEY` | Protecting inference endpoints | Use a strong secret in deployed environments. |

If `API_KEY` is unset or remains the example placeholder, the API allows unauthenticated local access. A real value requires the `X-API-Key` header on protected endpoints.

### 3. Retrieve versioned data

```powershell
dvc pull
```

The raw source is referenced by `data/raw/telco_customer_churn.csv.dvc`. Configure a DVC remote first if your clone does not already have one available.

### 4. Reproduce the data stage

```powershell
dvc repro
```

This runs the DVC ingestion stage and creates the configured train, test, and reference datasets. To run that stage directly instead, use:

```powershell
python -m src.ingestion.ingestion
```

## Model-development workflow

The commands below write reports and artifacts under the configured `reports/`, `models/`, and MLflow locations.

```powershell
# Explore churn segments and generate EDA outputs
python -m src.preprocessing.eda

# Evaluate correlation, RFE, and tree-importance feature selection
python -m src.features.selection

# Compare Decision Tree, Random Forest, and SVM alternatives
python -m src.training.experiments

# Tune the selected Random Forest candidate
python -m src.training.tune

# Validate gates, register the candidate, and export the serving model when approved
python -m src.registry.validate_and_register
```

The experiment workflow uses stratified cross-validation. Promotion evaluates the tuned candidate against the configured minimum recall, precision, F1, and ROC-AUC thresholds before it receives the production alias.

### MLflow

By default, MLflow data is stored locally in `mlflow.db`. To inspect it locally, start the UI against the same tracking store:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open `http://127.0.0.1:5000` in a browser. Set `MLFLOW_TRACKING_URI` to use a shared tracking server instead.

![MLflow experiment runs for ChurnGuard](docs/images/churnguard-experiments.png)

## Run the API

First ensure a production artifact exists at the configured model path, normally created by the registry step. Then start the service:

```powershell
uvicorn api.main:app --reload
```

The interactive OpenAPI interface is available at `http://127.0.0.1:8000/docs`.

### Endpoints

| Method | Path | Purpose | Authentication |
| --- | --- | --- |
| `GET` | `/health` | Service and model-readiness status | No |
| `GET` | `/model/info` | Active model metadata and holdout metrics | `X-API-Key` when configured |
| `POST` | `/predict` | One customer churn prediction | `X-API-Key` when configured |
| `POST` | `/predict/batch` | Up to 1,000 customer predictions | `X-API-Key` when configured |

### Health check

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

The service returns `status: "ok"` when the production model loads and `status: "degraded"` when it does not. Protected endpoints return HTTP `503` until a model is available.

### Single prediction

Save the following as `customer.json`:

```json
{
  "customerID": "0001-TEST",
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 85.0,
  "TotalCharges": 1020.0
}
```

Without API-key enforcement:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/predict `
  -ContentType 'application/json' `
  -InFile customer.json
```

When `API_KEY` is configured, add the header:

```powershell
$headers = @{ "X-API-Key" = $env:API_KEY }
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/predict `
  -Headers $headers `
  -ContentType 'application/json' `
  -InFile customer.json
```

A successful prediction includes the churn probability, binary prediction, `Low`/`Medium`/`High` risk category, and model version. Request validation is handled by Pydantic; malformed or out-of-range payloads return HTTP `422`.

For batch scoring, post an object in the form `{"customers": [<customer>, ...]}` to `/predict/batch`.

## Monitoring and retraining

The monitoring flow compares current customer snapshots with the reference dataset, records feature-level drift and window-level metrics in PostgreSQL, and writes a JSON summary under `reports/`. Where the installed Evidently API is compatible, it also saves an HTML drift report.

```powershell
# Requires SUPABASE_DB_URL and populated snapshot/prediction/outcome tables
python -m src.monitoring.drift_monitor --snapshot-month 2026-11-01

# Evaluate the latest monitoring record and retrain only when thresholds are breached
python -m src.training.retrain

# Intentionally force a complete retraining and registry-gate cycle
python -m src.training.retrain --force
```

Retraining can be triggered by excessive data drift, prediction drift, or degraded realized ROC-AUC/F1 once enough labeled observations exist. Thresholds live in the `retraining` section of [`params.yaml`](params.yaml).

### Database setup

Apply [`database/schema.sql`](database/schema.sql) to a PostgreSQL or Supabase database before using the database-backed workflows. It defines customer, snapshot, prediction, outcome, model-audit, monitoring-metric, and feature-drift tables.

## Configuration reference

[`params.yaml`](params.yaml) is the authoritative configuration for:

- data paths, target column, train/test ratio, and random seed;
- feature-selection and cross-validation parameters;
- model families and tuning search size;
- model registry names, aliases, artifact paths, and acceptance gates; and
- data-drift and realized-performance retraining thresholds.

Change configuration deliberately and rerun the relevant pipeline stages to preserve reproducibility.

## Testing and code quality

```powershell
ruff check src api tests
python -m pytest -v
```

The suite covers ingestion, preprocessing, feature selection, model registry gates, retraining triggers, and API behavior. API tests work both with `API_KEY` unset and with a real key configured. GitHub Actions runs Ruff and pytest on pushes and pull requests targeting `main`.

## Deployment notes

- Use Python 3.12.7 to match [`runtime.txt`](runtime.txt) and the CI workflow.
- Set `API_KEY` to a strong secret in every shared or public environment; do not expose it in source code, client-side bundles, or logs.
- Provide `SUPABASE_DB_URL` only to services that need database-backed monitoring or retraining.
- Ensure the promoted pipeline and metadata are available to the serving instance before starting the API.
- Treat generated model binaries, MLflow stores, reports, local databases, and `.env` files as deployment artifacts or secrets—not source files.

## Technology stack

Python 3.12, pandas, NumPy, SciPy, scikit-learn, Pandera, MLflow, DVC, FastAPI, Pydantic, SQLAlchemy, PostgreSQL/Supabase, Evidently, pytest, Ruff, Matplotlib, and Seaborn.
