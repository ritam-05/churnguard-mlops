# ChurnGuard

An end-to-end, reproducible machine-learning workflow for predicting telecom customer churn. ChurnGuard turns raw Telco customer data into a validated, versioned training set; compares feature-selection and model alternatives; tracks runs with MLflow; and promotes only models that satisfy explicit production gates.

The current candidate is an approved tuned Random Forest pipeline, selected for its strong holdout ROC-AUC and recall.

## Highlights

- Validated ingestion with Pandera schema checks and deterministic train/test splits
- Exploratory analysis with churn segmentation and saved visual reports
- Reusable preprocessing pipeline for numeric, categorical, and binary inputs
- Cross-validated comparison of Decision Tree, Random Forest, and SVM models
- Correlation, RFE, and tree-importance feature-selection strategies
- MLflow experiment tracking, hyperparameter tuning, registry promotion, and rollback support
- DVC-managed raw data and reproducible pipeline configuration
- Test coverage for ingestion, preprocessing, and feature-selection behavior

## Latest model result

The promoted candidate was tuned using 5-fold stratified cross-validation. Its holdout-set performance is recorded below.

| Metric | Result |
| --- | ---: |
| Accuracy | 0.7516 |
| Precision | 0.5211 |
| Recall | 0.7914 |
| F1 score | 0.6285 |
| ROC-AUC | 0.8441 |

The registry decision is **APPROVED**. It meets the configured minimum gates for recall (0.70), precision (0.48), F1 (0.58), and ROC-AUC (0.80).

## Model selection

Twelve model/feature-set combinations were evaluated with 5-fold stratified CV. The best baseline was a Random Forest with correlation-filtered features, with a CV ROC-AUC of 0.8458. Hyperparameter search improved this to 0.8479.

The selected tuned pipeline uses:

- Model: Random Forest classifier
- Feature set: correlation-filtered features
- Estimators: 500
- Maximum depth: 7
- Minimum samples per leaf: 15
- Class weighting: `balanced_subsample`

Generated experiment, tuning, feature-selection, EDA, and registry-decision reports are written under `reports/` during a run. MLflow stores run metadata and model artifacts locally unless configured otherwise.

## Repository layout

```text
.
├── data/                 # DVC-tracked raw data; generated processed/reference data
├── src/
│   ├── ingestion/        # Cleaning, schema validation, and data splitting
│   ├── preprocessing/    # EDA and sklearn preprocessing pipelines
│   ├── features/         # Feature-selection implementations and evaluation
│   ├── training/         # Experiment comparison and hyperparameter tuning
│   ├── registry/         # Model validation, promotion, and rollback
│   └── monitoring/       # Reserved for drift and production monitoring
├── reports/              # Generated EDA, experiment, tuning, and registry reports
├── models/               # Local candidate/production pipeline exports
├── tests/                # Automated tests
├── dvc.yaml              # DVC pipeline definition
├── params.yaml           # Reproducible data, training, and registry settings
└── requirements.txt      # Python dependencies
```

## Quick start

### 1. Create an environment and install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure local environment variables

```powershell
Copy-Item .env.example .env
```

Update `.env` if you use a remote MLflow tracking server or database. The local `.env` file is intentionally excluded from Git.

### 3. Retrieve versioned data

```powershell
dvc pull
```

The raw customer-churn source is referenced by `data/raw/telco_customer_churn.csv.dvc`. Configure a DVC remote before pulling if one is not already configured on your machine.

### 4. Run the workflow

Run commands from the repository root:

```powershell
# Validate, clean, split, and save train/test/reference datasets
python -m src.ingestion.ingestion

# Generate EDA summary and figures
python -m src.preprocessing.eda

# Compare feature-selection approaches
python -m src.features.selection

# Compare baseline model/feature-set combinations
python -m src.training.experiments

# Tune the selected candidate
python -m src.training.tune

# Enforce registry gates and promote an approved candidate
python -m src.registry.validate_and_register
```

To reproduce the defined DVC stage:

```powershell
dvc repro
```

## Configuration

All reproducible settings live in [`params.yaml`](params.yaml), including data paths, random seed, CV folds, feature-selection thresholds, tuning search parameters, and production acceptance thresholds.

Default acceptance gates are:

| Metric | Minimum |
| --- | ---: |
| Recall | 0.70 |
| Precision | 0.48 |
| F1 score | 0.58 |
| ROC-AUC | 0.80 |

## Experiment tracking and model registry

MLflow records parameters, metrics, and artifacts for experiment and tuning runs. The registration step validates a candidate against the configured thresholds, registers approved versions as `churnguard-model`, assigns the `production` alias, exports a serving-ready pipeline, and retains the previous production alias for rollback.

To roll back to the prior approved model, call `rollback_to_previous_production` from `src.registry.validate_and_register`.

## Testing

```powershell
python -m pytest
```

Using `python -m pytest` from the project root ensures Python can import the `src` package correctly.

## Data and artifacts

Large or regenerable artifacts are intentionally not committed to Git:

- Raw and processed data are managed with DVC.
- MLflow runs, local database files, and binary model exports remain local or in their configured artifact store.
- Generated reports, figures, and execution logs are excluded from source control and can be recreated with the workflow commands above.

## Tech stack

Python, pandas, scikit-learn, Pandera, MLflow, DVC, Evidently, FastAPI, SQLAlchemy, PostgreSQL, pytest, Ruff, Matplotlib, and Seaborn.
