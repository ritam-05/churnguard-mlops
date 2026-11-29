import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlflow
import yaml
from dotenv import load_dotenv
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("churnguard.registry")


def load_params(params_path: Path = Path("params.yaml")) -> dict:
    """Load pipeline parameters from YAML."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_minimum_thresholds(metrics: Dict[str, float], thresholds: Dict[str, float]) -> List[str]:
    """Return a list of threshold failure reasons (empty list means all passed)."""
    failures: List[str] = []
    checks = [
        ("recall", "min_recall"),
        ("precision", "min_precision"),
        ("f1", "min_f1"),
        ("roc_auc", "min_roc_auc"),
    ]
    for metric_key, thresh_key in checks:
        val = metrics.get(metric_key, 0.0)
        min_req = thresholds[thresh_key]
        if val < min_req:
            failures.append(f"{metric_key}={val:.4f} < required {min_req:.4f}")
    return failures


def get_current_production_info(
    client: MlflowClient, model_name: str, prod_alias: str
) -> Tuple[Optional[str], Optional[float]]:
    """Fetch current production model version and its test_roc_auc from MLflow."""
    try:
        mv = client.get_model_version_by_alias(name=model_name, alias=prod_alias)
        run = client.get_run(mv.run_id)
        prod_roc_auc = run.data.metrics.get("test_roc_auc")
        return mv.version, prod_roc_auc
    except MlflowException:
        return None, None


def evaluate_and_register_candidate(
    params_path: Path = Path("params.yaml"),
    tuning_report_path: Path = Path("reports/tuning_report.json"),
) -> dict:
    """Validate candidate metrics, compare with production, and register/promote in MLflow."""
    load_dotenv()

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    params = load_params(params_path)
    reg_cfg = params["registry"]
    thresholds = reg_cfg["thresholds"]

    if not tuning_report_path.exists():
        raise FileNotFoundError(
            f"Tuning report not found at '{tuning_report_path}'. Run hyperparameter tuning first."
        )

    with open(tuning_report_path, "r", encoding="utf-8") as f:
        tuning_report = json.load(f)

    run_id = tuning_report["mlflow_run_id"]
    candidate_metrics = tuning_report["holdout_test_metrics"]
    candidate_model_path = Path(tuning_report["candidate_model_path"])
    model_name = reg_cfg["registered_model_name"]
    prod_alias = reg_cfg["production_alias"]
    prev_alias = reg_cfg["previous_alias"]

    # 1. Check absolute minimum thresholds
    threshold_failures = check_minimum_thresholds(candidate_metrics, thresholds)

    # 2. Compare against current production model (if one exists)
    current_prod_version, current_prod_roc_auc = get_current_production_info(
        client, model_name, prod_alias
    )
    comparison_failures: List[str] = []
    if current_prod_version is not None and current_prod_roc_auc is not None:
        required_roc_auc = current_prod_roc_auc + thresholds["min_roc_auc_improvement"]
        if candidate_metrics["roc_auc"] < required_roc_auc:
            comparison_failures.append(
                f"Candidate roc_auc={candidate_metrics['roc_auc']:.4f} "
                f"< production v{current_prod_version} ({current_prod_roc_auc:.4f}) "
                f"+ margin ({thresholds['min_roc_auc_improvement']:.4f})"
            )

    all_failures = threshold_failures + comparison_failures
    approved = len(all_failures) == 0

    # 3. Always register the candidate version in MLflow for full audit lineage
    model_uri = f"runs:/{run_id}/model"
    registered = mlflow.register_model(model_uri=model_uri, name=model_name)
    new_version = registered.version

    client.set_model_version_tag(
        name=model_name,
        version=new_version,
        key="approval_status",
        value="approved" if approved else "rejected",
    )

    decision_time = datetime.now(timezone.utc).isoformat()
    if approved:
        # Preserve previous production version for instant rollback
        if current_prod_version is not None and current_prod_version != new_version:
            client.set_registered_model_alias(
                name=model_name, alias=prev_alias, version=current_prod_version
            )
            logger.info(
                "Saved previous production model v%s under alias '@%s'.",
                current_prod_version,
                prev_alias,
            )

        client.set_registered_model_alias(
            name=model_name, alias=prod_alias, version=new_version
        )
        logger.info("PROMOTED model '%s' v%s to '@%s'.", model_name, new_version, prod_alias)

        # Export approved production pipeline + metadata for FastAPI serving
        prod_model_path = Path(reg_cfg["production_model_path"])
        prod_meta_path = Path(reg_cfg["production_metadata_path"])
        prod_model_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate_model_path, prod_model_path)

        prod_metadata = {
            "model_name": model_name,
            "model_version": f"v{new_version}",
            "mlflow_run_id": run_id,
            "algorithm": tuning_report["model_name"],
            "feature_set": tuning_report["feature_set"],
            "promoted_at_utc": decision_time,
            "holdout_test_metrics": candidate_metrics,
            "best_params": tuning_report["best_params"],
        }
        with open(prod_meta_path, "w", encoding="utf-8") as f:
            json.dump(prod_metadata, f, indent=2)
    else:
        logger.warning(
            "REJECTED model '%s' v%s. Reasons: %s",
            model_name,
            new_version,
            "; ".join(all_failures),
        )

    decision_report = {
        "decision": "APPROVED" if approved else "REJECTED",
        "decided_at_utc": decision_time,
        "model_name": model_name,
        "candidate_version": f"v{new_version}",
        "mlflow_run_id": run_id,
        "previous_production_version": f"v{current_prod_version}" if current_prod_version else None,
        "previous_production_roc_auc": current_prod_roc_auc,
        "candidate_metrics": candidate_metrics,
        "thresholds": thresholds,
        "failure_reasons": all_failures,
    }

    report_path = Path("reports/registry_decision.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(decision_report, f, indent=2)

    print("\n===MODEL APPROVAL GATE DECISION ===")
    print(f"Decision          : {decision_report['decision']}")
    print(f"Registered Model  : {model_name} (v{new_version})")
    print(f"MLflow Run ID     : {run_id}")
    print(f"Previous Prod     : {decision_report['previous_production_version'] or 'None (initial)'}")
    print(f"Candidate Metrics : {candidate_metrics}")
    if all_failures:
        print(f"Rejection Reasons : {all_failures}")

    return decision_report


def rollback_to_previous_production(params_path: Path = Path("params.yaml")) -> str:
    """Point the '@production' alias back to '@previous_production' in MLflow."""
    load_dotenv()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    client = MlflowClient(tracking_uri=tracking_uri)

    reg_cfg = load_params(params_path)["registry"]
    model_name = reg_cfg["registered_model_name"]
    prod_alias = reg_cfg["production_alias"]
    prev_alias = reg_cfg["previous_alias"]

    prev_mv = client.get_model_version_by_alias(name=model_name, alias=prev_alias)
    client.set_registered_model_alias(
        name=model_name, alias=prod_alias, version=prev_mv.version
    )
    logger.info(
        "ROLLBACK COMPLETE: '%s' '@%s' now points back to v%s.",
        model_name,
        prod_alias,
        prev_mv.version,
    )
    return prev_mv.version


if __name__ == "__main__":
    evaluate_and_register_candidate()
