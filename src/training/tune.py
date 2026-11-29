import json
import logging
import os
import time
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate

from src.training.experiments import build_experiment_pipeline
from src.preprocessing.preprocessor import split_features_target


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("churnguard.tune")


def load_params(params_path: Path = Path("params.yaml")) -> dict:
    """Load pipeline parameters from YAML."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """Compute standard binary classification metrics."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
    }


def load_baseline_metrics(run_name: str) -> dict:
    """Load the Phase 5 baseline metrics for the given run_name if available."""
    exp_path = Path("reports/experiment_comparison.json")
    if not exp_path.exists():
        return {}
    with open(exp_path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    for row in rows:
        if row.get("run_name") == run_name:
            return row
    return {}


def run_tuning(params_path: Path = Path("params.yaml")) -> dict:
    """Tune the winning pipeline on train.csv, log to MLflow, and evaluate once on test.csv."""
    load_dotenv()

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "churnguard-experiments")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    params = load_params(params_path)
    data_cfg = params["data"]
    feat_cfg = params["features"]
    tune_cfg = params["tuning"]

    train_df = pd.read_csv(data_cfg["train_path"])
    test_df = pd.read_csv(data_cfg["test_path"])

    X_train, y_train = split_features_target(
        train_df,
        target_col=data_cfg["target_column"],
        id_col=data_cfg["id_column"],
    )
    X_test, y_test = split_features_target(
        test_df,
        target_col=data_cfg["target_column"],
        id_col=data_cfg["id_column"],
    )

    random_state = data_cfg["random_state"]
    model_name = tune_cfg["model_name"]
    feature_set = tune_cfg["feature_set"]
    baseline_run_name = f"{model_name}__{feature_set}"

    base_pipeline = build_experiment_pipeline(
        model_name=model_name,
        feature_set=feature_set,
        feat_cfg=feat_cfg,
        random_state=random_state,
    )

    param_distributions = {
        "classifier__n_estimators": [150, 250, 350, 500],
        "classifier__max_depth": [5, 7, 9, 12, 15, None],
        "classifier__min_samples_split": [2, 5, 10, 20],
        "classifier__min_samples_leaf": [2, 4, 6, 10, 15],
        "classifier__max_features": ["sqrt", "log2", 0.5, 0.7],
        "classifier__class_weight": ["balanced", "balanced_subsample"],
    }

    cv = StratifiedKFold(
        n_splits=tune_cfg["cv_folds"],
        shuffle=True,
        random_state=random_state,
    )

    logger.info(
        "Starting RandomizedSearchCV (%d iterations, %d-fold CV) for %s...",
        tune_cfg["n_iter"],
        tune_cfg["cv_folds"],
        baseline_run_name,
    )
    start_time = time.perf_counter()

    search = RandomizedSearchCV(
        estimator=base_pipeline,
        param_distributions=param_distributions,
        n_iter=tune_cfg["n_iter"],
        scoring=tune_cfg["scoring"],
        cv=cv,
        random_state=random_state,
        refit=True,
        n_jobs=1,  # RandomForest already parallelizes internally via n_jobs=-1
        verbose=0,
    )
    search.fit(X_train, y_train)
    tuning_time_sec = round(time.perf_counter() - start_time, 3)

    best_pipeline = search.best_estimator_
    best_params = search.best_params_

    # Compute full 5-fold CV metrics for the tuned pipeline for an apples-to-apples comparison
    cv_scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    tuned_cv_out = cross_validate(
        best_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=cv_scoring,
        n_jobs=1,
    )
    tuned_cv_metrics = {
        "cv_accuracy": round(float(np.mean(tuned_cv_out["test_accuracy"])), 4),
        "cv_precision": round(float(np.mean(tuned_cv_out["test_precision"])), 4),
        "cv_recall": round(float(np.mean(tuned_cv_out["test_recall"])), 4),
        "cv_f1": round(float(np.mean(tuned_cv_out["test_f1"])), 4),
        "cv_roc_auc": round(float(np.mean(tuned_cv_out["test_roc_auc"])), 4),
    }

    # Final unbiased evaluation on the untouched holdout test set
    y_test_pred = best_pipeline.predict(X_test)
    y_test_proba = best_pipeline.predict_proba(X_test)[:, 1]
    holdout_metrics = evaluate_predictions(y_test, y_test_pred, y_test_proba)
    holdout_metrics_prefixed = {f"test_{k}": v for k, v in holdout_metrics.items()}

    # Save candidate pipeline locally for Phase 7 validation
    candidate_path = Path(tune_cfg["candidate_model_path"])
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, candidate_path)

    baseline = load_baseline_metrics(baseline_run_name)

    with mlflow.start_run(run_name=f"{baseline_run_name}__tuned") as run:
        mlflow.set_tag("stage", "hyperparameter_tuning")
        mlflow.set_tag("model_family", model_name)
        mlflow.set_tag("feature_set", feature_set)

        mlflow.log_params(
            {
                "model_name": model_name,
                "feature_set": feature_set,
                "n_iter": tune_cfg["n_iter"],
                "cv_folds": tune_cfg["cv_folds"],
                **{k: str(v) for k, v in best_params.items()},
            }
        )
        mlflow.log_metrics(
            {
                **tuned_cv_metrics,
                **holdout_metrics_prefixed,
                "tuning_time_sec": tuning_time_sec,
            }
        )
        mlflow.sklearn.log_model(
            sk_model=best_pipeline,
            artifact_path="model",
            input_example=X_train.iloc[:3],
        )

        report = {
            "mlflow_run_id": run.info.run_id,
            "model_name": model_name,
            "feature_set": feature_set,
            "tuning_time_sec": tuning_time_sec,
            "best_params": best_params,
            "baseline_cv_metrics": {
                k: baseline.get(k)
                for k in ["cv_accuracy", "cv_precision", "cv_recall", "cv_f1", "cv_roc_auc"]
            },
            "tuned_cv_metrics": tuned_cv_metrics,
            "holdout_test_metrics": holdout_metrics,
            "candidate_model_path": str(candidate_path),
        }

        report_path = Path("reports/tuning_report.json")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        mlflow.log_artifact(str(report_path))

    logger.info("Saved candidate model -> %s", candidate_path)
    logger.info("Saved tuning report   -> %s", report_path)

    print("\n=== PHASE 6 HYPERPARAMETER TUNING REPORT ===")
    print(f"MLflow Run ID   : {report['mlflow_run_id']}")
    print(f"Tuning Time (s) : {tuning_time_sec}")
    print(f"Best Params     : {best_params}\n")

    comparison_df = pd.DataFrame(
        [
            {"Stage": "Baseline (5-fold CV)", **report["baseline_cv_metrics"]},
            {"Stage": "Tuned (5-fold CV)", **tuned_cv_metrics},
            {
                "Stage": "Tuned (Holdout Test)",
                "cv_accuracy": holdout_metrics["accuracy"],
                "cv_precision": holdout_metrics["precision"],
                "cv_recall": holdout_metrics["recall"],
                "cv_f1": holdout_metrics["f1"],
                "cv_roc_auc": holdout_metrics["roc_auc"],
            },
        ]
    ).rename(
        columns={
            "cv_accuracy": "accuracy",
            "cv_precision": "precision",
            "cv_recall": "recall",
            "cv_f1": "f1",
            "cv_roc_auc": "roc_auc",
        }
    )
    print(comparison_df.to_string(index=False))

    return report


if __name__ == "__main__":
    run_tuning()