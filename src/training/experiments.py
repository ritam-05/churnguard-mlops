import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List

import mlflow
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.features.selection import build_feature_selector
from src.preprocessing.preprocessor import build_preprocessor, split_features_target


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("churnguard.experiments")


def load_params(params_path: Path = Path("params.yaml")) -> dict:
    """Load pipeline parameters from YAML."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(model_name: str, random_state: int = 42) -> BaseEstimator:
    """Return an unfitted baseline classifier with balanced class weights."""
    if model_name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=random_state,
        )

    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )

    if model_name == "svm":
        return SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced",
            probability=True,
            random_state=random_state,
        )

    raise ValueError(f"Unknown model name: '{model_name}'")


def build_experiment_pipeline(
    model_name: str,
    feature_set: str,
    feat_cfg: dict,
    random_state: int = 42,
) -> Pipeline:
    """Assemble a leak-free Pipeline: preprocessor -> [optional selector] -> model."""
    steps = [("preprocessor", build_preprocessor())]

    if feature_set != "full":
        selector = build_feature_selector(
            method=feature_set,
            random_state=random_state,
            corr_threshold=feat_cfg["corr_threshold"],
            rfe_n_features=feat_cfg["rfe_n_features"],
            tree_threshold=feat_cfg["tree_importance_threshold"],
        )
        steps.append(("selector", selector))

    steps.append(("classifier", build_model(model_name, random_state=random_state)))
    return Pipeline(steps=steps)


def run_experiments(params_path: Path = Path("params.yaml")) -> List[Dict]:
    """Run 5-fold StratifiedKFold experiments across all models and feature sets."""
    load_dotenv()

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "churnguard-experiments")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    logger.info("MLflow tracking URI: %s | Experiment: %s", tracking_uri, experiment_name)

    params = load_params(params_path)
    data_cfg = params["data"]
    feat_cfg = params["features"]
    exp_cfg = params["experiments"]

    train_df = pd.read_csv(data_cfg["train_path"])
    X_train, y_train = split_features_target(
        train_df,
        target_col=data_cfg["target_column"],
        id_col=data_cfg["id_column"],
    )

    random_state = data_cfg["random_state"]
    cv = StratifiedKFold(
        n_splits=exp_cfg["cv_folds"],
        shuffle=True,
        random_state=random_state,
    )
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    results: List[Dict] = []

    for model_name in exp_cfg["models"]:
        for feature_set in exp_cfg["feature_sets"]:
            run_name = f"{model_name}__{feature_set}"
            logger.info("Running 5-fold CV for: %s", run_name)

            pipeline = build_experiment_pipeline(
                model_name=model_name,
                feature_set=feature_set,
                feat_cfg=feat_cfg,
                random_state=random_state,
            )

            start_time = time.perf_counter()
            cv_out = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                return_train_score=False,
                n_jobs=1,  # Keep deterministic timing and avoid nested thread contention
            )
            elapsed_sec = round(time.perf_counter() - start_time, 3)

            metrics = {
                "cv_accuracy": round(float(np.mean(cv_out["test_accuracy"])), 4),
                "cv_precision": round(float(np.mean(cv_out["test_precision"])), 4),
                "cv_recall": round(float(np.mean(cv_out["test_recall"])), 4),
                "cv_f1": round(float(np.mean(cv_out["test_f1"])), 4),
                "cv_roc_auc": round(float(np.mean(cv_out["test_roc_auc"])), 4),
                "cv_roc_auc_std": round(float(np.std(cv_out["test_roc_auc"])), 4),
                "train_time_sec": elapsed_sec,
            }

            with mlflow.start_run(run_name=run_name):
                mlflow.set_tag("stage", "baseline_experiment")
                mlflow.set_tag("model_family", model_name)
                mlflow.set_tag("feature_set", feature_set)

                mlflow.log_params(
                    {
                        "model_name": model_name,
                        "feature_set": feature_set,
                        "cv_folds": exp_cfg["cv_folds"],
                        "random_state": random_state,
                        "class_weight": "balanced",
                    }
                )
                mlflow.log_metrics(metrics)

            row = {"run_name": run_name, "model": model_name, "feature_set": feature_set, **metrics}
            results.append(row)

    # Sort best to worst by ROC-AUC, then F1
    results_sorted = sorted(
        results, key=lambda r: (r["cv_roc_auc"], r["cv_f1"]), reverse=True
    )

    report_path = Path("reports/experiment_comparison.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results_sorted, f, indent=2)

    logger.info("Saved experiment comparison -> %s", report_path)

    print("\n=== PHASE 5 EXPERIMENT RESULTS (5-FOLD STRATIFIED CV, SORTED BY ROC-AUC) ===")
    summary_df = pd.DataFrame(results_sorted)[
        [
            "run_name",
            "cv_roc_auc",
            "cv_f1",
            "cv_recall",
            "cv_precision",
            "cv_accuracy",
            "train_time_sec",
        ]
    ]
    print(summary_df.to_string(index=False))

    return results_sorted


if __name__ == "__main__":
    run_experiments()