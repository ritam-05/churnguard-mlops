import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from src.ingestion.db import get_db_connection
from src.ingestion.seed_db import upsert_production_model_metadata
from src.registry.validate_and_register import evaluate_and_register_candidate
from src.training.tune import run_tuning


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("churnguard.retrain")


def load_params(params_path: Path = Path("params.yaml")) -> dict:
    """Load pipeline parameters from YAML."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_latest_monitoring_row() -> Optional[dict]:
    """Fetch the most recent monitoring_metrics row from Supabase PostgreSQL."""
    query = """
        SELECT
            monitoring_id,
            model_version,
            window_start,
            window_end,
            current_row_count,
            data_drift_share,
            drifted_feature_count,
            prediction_drift_score,
            missing_value_rate,
            labeled_sample_count,
            real_accuracy,
            real_precision,
            real_recall,
            real_f1,
            real_roc_auc,
            evaluated_at
        FROM monitoring_metrics
        ORDER BY evaluated_at DESC, monitoring_id DESC
        LIMIT 1;
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query)
                row = cur.fetchone()
                if row is None:
                    return None
                cols = [d[0] for d in cur.description]
                return dict(zip(cols, row))
    except Exception as exc:
        logger.warning("Could not query monitoring_metrics from DB: %s", exc)
        return None


def evaluate_retrain_trigger(
    latest_metrics: Optional[dict],
    retrain_cfg: dict,
    force: bool = False,
) -> tuple[bool, List[str]]:
    """Determine whether retraining should run based on monitoring metrics or --force."""
    if force:
        return True, ["Forced retraining requested via --force"]

    if latest_metrics is None:
        return False, ["No monitoring_metrics rows found; skipping retraining"]

    reasons: List[str] = []

    drift_share = float(latest_metrics.get("data_drift_share") or 0.0)
    max_drift_share = float(retrain_cfg["max_data_drift_share"])
    if drift_share >= max_drift_share:
        reasons.append(f"data_drift_share={drift_share:.4f} >= {max_drift_share:.4f}")

    pred_drift = float(latest_metrics.get("prediction_drift_score") or 0.0)
    max_pred_drift = float(retrain_cfg["max_prediction_drift_score"])
    if pred_drift >= max_pred_drift:
        reasons.append(f"prediction_drift_score={pred_drift:.4f} >= {max_pred_drift:.4f}")

    labeled_count = int(latest_metrics.get("labeled_sample_count") or 0)
    min_labeled = int(retrain_cfg["min_labeled_samples"])
    if labeled_count >= min_labeled:
        real_auc = latest_metrics.get("real_roc_auc")
        min_auc = float(retrain_cfg["min_real_roc_auc"])
        if real_auc is not None and float(real_auc) < min_auc:
            reasons.append(f"real_roc_auc={float(real_auc):.4f} < {min_auc:.4f}")

        real_f1 = latest_metrics.get("real_f1")
        min_f1 = float(retrain_cfg["min_real_f1"])
        if real_f1 is not None and float(real_f1) < min_f1:
            reasons.append(f"real_f1={float(real_f1):.4f} < {min_f1:.4f}")

    return len(reasons) > 0, reasons


def run_retraining_pipeline(
    force: bool = False,
    params_path: Path = Path("params.yaml"),
) -> Dict:
    """Evaluate drift/performance triggers, tune candidate if triggered, and run registry gate."""
    params = load_params(params_path)
    retrain_cfg = params["retraining"]

    latest_mon = fetch_latest_monitoring_row()
    should_retrain, reasons = evaluate_retrain_trigger(
        latest_metrics=latest_mon,
        retrain_cfg=retrain_cfg,
        force=force,
    )

    decided_at = datetime.now(timezone.utc).isoformat()
    tuning_summary: Optional[dict] = None
    registry_decision: Optional[dict] = None

    if should_retrain:
        logger.info("Retraining TRIGGERED: %s", "; ".join(reasons))
        tuning_summary = run_tuning(params_path=params_path)
        registry_decision = evaluate_and_register_candidate(params_path=params_path)
        if registry_decision.get("decision") == "APPROVED":
            try:
                with get_db_connection() as conn:
                    upsert_production_model_metadata(conn)
            except Exception as exc:
                logger.warning("Could not sync updated model_metadata to Supabase: %s", exc)
    else:
        logger.info("Retraining NOT triggered: %s", "; ".join(reasons))

    report = {
        "decided_at_utc": decided_at,
        "retrain_triggered": should_retrain,
        "trigger_reasons": reasons,
        "latest_monitoring_id": latest_mon["monitoring_id"] if latest_mon else None,
        "registry_decision": registry_decision["decision"] if registry_decision else None,
        "candidate_version": registry_decision["candidate_version"] if registry_decision else None,
        "tuning_run_id": tuning_summary["mlflow_run_id"] if tuning_summary else None,
    }

    report_path = Path("reports/retraining_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info("Saved retraining report -> %s", report_path)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate monitoring triggers and run automated model retraining + gate."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force retraining and registry evaluation regardless of drift thresholds.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    out = run_retraining_pipeline(force=args.force)
    print("\n=== AUTOMATED RETRAINING SUMMARY ===")
    for k, v in out.items():
        print(f"  - {k:24s}: {v}")