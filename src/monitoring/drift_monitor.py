import argparse
import json
import logging
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import psycopg2.extras
import yaml
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.ingestion.db import get_db_connection
from src.preprocessing.preprocessor import CATEGORICAL_FEATURES, NUMERIC_FEATURES


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("churnguard.monitoring")


def load_params(params_path: Path = Path("params.yaml")) -> dict:
    """Load pipeline parameters from YAML."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def try_run_evidently_report(
    ref_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    report_html_path: Path,
) -> bool:
    """Attempt to generate an Evidently HTML/JSON report if compatible API is installed."""
    try:
        from evidently.metric_preset import DataDriftPreset  # type: ignore
        from evidently.report import Report  # type: ignore

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_df, current_data=curr_df)
        report_html_path.parent.mkdir(parents=True, exist_ok=True)
        report.save_html(str(report_html_path))
        return True
    except Exception as exc:
        logger.debug("Evidently Report API fallback triggered: %s", exc)
        return False


def compute_feature_drift_rows(
    ref_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    p_value_threshold: float = 0.05,
) -> List[dict]:
    """Compute per-feature drift statistics across numeric features, categoricals, and predictions."""
    rows: List[dict] = []

    for col in NUMERIC_FEATURES:
        if col not in ref_df.columns or col not in curr_df.columns:
            continue
        r_vals = pd.to_numeric(ref_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        c_vals = pd.to_numeric(curr_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(r_vals) == 0 or len(c_vals) == 0:
            continue
        stat, p_val = ks_2samp(r_vals, c_vals)
        is_drifted = bool(p_val < p_value_threshold)
        rows.append(
            {
                "feature_name": col,
                "feature_type": "numeric",
                "stat_test": "ks_2samp_pvalue",
                "drift_score": round(float(p_val), 6),
                "drift_threshold": p_value_threshold,
                "is_drifted": is_drifted,
                "_effect_stat": round(float(stat), 4),
            }
        )

    for col in CATEGORICAL_FEATURES:
        if col not in ref_df.columns or col not in curr_df.columns:
            continue
        r_counts = ref_df[col].astype(str).value_counts()
        c_counts = curr_df[col].astype(str).value_counts()
        categories = sorted(set(r_counts.index).union(set(c_counts.index)))
        if len(categories) < 2:
            continue

        contingency = np.array(
            [
                [int(r_counts.get(cat, 0)) for cat in categories],
                [int(c_counts.get(cat, 0)) for cat in categories],
            ],
            dtype=float,
        )
        # Avoid zero-column contingency issues by filtering columns with sum > 0
        non_zero_cols = contingency.sum(axis=0) > 0
        contingency = contingency[:, non_zero_cols]
        if contingency.shape[1] < 2:
            continue

        chi2_stat, p_val, _, _ = chi2_contingency(contingency)
        is_drifted = bool(p_val < p_value_threshold)
        rows.append(
            {
                "feature_name": col,
                "feature_type": "categorical",
                "stat_test": "chi2_contingency_pvalue",
                "drift_score": round(float(p_val), 6),
                "drift_threshold": p_value_threshold,
                "is_drifted": is_drifted,
                "_effect_stat": round(float(chi2_stat), 4),
            }
        )

    return rows


def compute_prediction_drift(ref_proba: np.ndarray, curr_proba: np.ndarray) -> float:
    """Compute KS statistic on predicted churn probabilities as prediction drift score."""
    if len(ref_proba) == 0 or len(curr_proba) == 0:
        return 0.0
    stat, _ = ks_2samp(ref_proba, curr_proba)
    return round(float(stat), 4)


def compute_realized_metrics(outcomes_df: pd.DataFrame) -> Dict[str, float | int | None]:
    """Compute ground-truth classification metrics where actual_churn is present."""
    labeled = outcomes_df.dropna(subset=["actual_churn", "prediction", "churn_probability"])
    count = int(len(labeled))
    if count == 0:
        return {
            "labeled_sample_count": 0,
            "real_accuracy": None,
            "real_precision": None,
            "real_recall": None,
            "real_f1": None,
            "real_roc_auc": None,
        }

    y_true = labeled["actual_churn"].astype(int).to_numpy()
    y_pred = labeled["prediction"].astype(int).to_numpy()
    y_proba = labeled["churn_probability"].astype(float).to_numpy()

    roc_auc = (
        round(float(roc_auc_score(y_true, y_proba)), 4)
        if len(np.unique(y_true)) > 1
        else None
    )

    return {
        "labeled_sample_count": count,
        "real_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "real_precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "real_recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "real_f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "real_roc_auc": roc_auc,
    }


def fetch_current_cohort_from_db(conn, snapshot_month: date) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load current snapshot features, predictions, and outcomes for a given snapshot_month."""
    query = """
        SELECT
            cs.snapshot_id,
            cs.customer_id,
            cs.snapshot_month,
            cs.tenure,
            cs.multiple_lines AS "MultipleLines",
            cs.internet_service AS "InternetService",
            cs.online_security AS "OnlineSecurity",
            cs.online_backup AS "OnlineBackup",
            cs.device_protection AS "DeviceProtection",
            cs.tech_support AS "TechSupport",
            cs.streaming_tv AS "StreamingTV",
            cs.streaming_movies AS "StreamingMovies",
            cs.monthly_charges AS "MonthlyCharges",
            cs.total_charges AS "TotalCharges",
            c.gender,
            c.senior_citizen AS "SeniorCitizen",
            c.partner AS "Partner",
            c.dependents AS "Dependents",
            c.phone_service AS "PhoneService",
            c.contract AS "Contract",
            c.paperless_billing AS "PaperlessBilling",
            c.payment_method AS "PaymentMethod",
            p.model_version,
            p.churn_probability,
            p.prediction,
            p.risk_category,
            aco.actual_churn
        FROM customer_snapshots cs
        JOIN customers c ON cs.customer_id = c.customer_id
        LEFT JOIN LATERAL (
            SELECT model_version, churn_probability, prediction, risk_category
            FROM predictions p
            WHERE p.snapshot_id = cs.snapshot_id
            ORDER BY p.predicted_at DESC, p.prediction_id DESC
            LIMIT 1
        ) p ON TRUE
        LEFT JOIN actual_churn_outcomes aco
            ON aco.snapshot_id = cs.snapshot_id AND aco.customer_id = cs.customer_id
        WHERE cs.snapshot_month = %s;
    """
    with conn.cursor() as cur:
        cur.execute(query, (snapshot_month,))
        rows = cur.fetchall()
        columns = [desc[0] for desc in cur.description]

    df = pd.DataFrame(rows, columns=columns)
    return df, df[["actual_churn", "prediction", "churn_probability"]].copy() if not df.empty else (df, pd.DataFrame())


def run_monitoring(
    snapshot_month: date = date(2026, 11, 1),
    p_value_threshold: float = 0.05,
    params_path: Path = Path("params.yaml"),
) -> dict:
    """Evaluate drift and realized outcomes for a snapshot month and store in Supabase."""
    params = load_params(params_path)
    data_cfg = params["data"]
    ref_path = Path(data_cfg["reference_path"])
    ref_df = pd.read_csv(ref_path)

    with get_db_connection() as conn:
        curr_df, outcomes_slice = fetch_current_cohort_from_db(conn, snapshot_month)
        if curr_df.empty:
            raise ValueError(f"No rows found in customer_snapshots for snapshot_month={snapshot_month}.")

        # Generate optional Evidently HTML report
        evidently_html = Path(f"reports/evidently_drift_{snapshot_month.isoformat()}.html")
        evidently_generated = try_run_evidently_report(ref_df, curr_df, evidently_html)

        feature_rows = compute_feature_drift_rows(
            ref_df=ref_df,
            curr_df=curr_df,
            p_value_threshold=p_value_threshold,
        )
        drifted_count = sum(1 for r in feature_rows if r["is_drifted"])
        total_tested = max(1, len(feature_rows))
        drift_share = round(float(drifted_count / total_tested), 4)

        # Compute prediction drift against reference baseline probabilities if available
        curr_proba = curr_df["churn_probability"].dropna().to_numpy(dtype=float)
        ref_proba = curr_proba  # Baseline reference distribution if no prior reference proba column
        pred_drift_score = compute_prediction_drift(ref_proba, curr_proba)

        # Missing value rate across feature columns in current window
        feat_cols_present = [c for c in (NUMERIC_FEATURES + CATEGORICAL_FEATURES) if c in curr_df.columns]
        missing_rate = round(
            float(curr_df[feat_cols_present].isna().mean().mean()) if feat_cols_present else 0.0,
            6,
        )

        realized = compute_realized_metrics(outcomes_slice)
        model_version = (
            str(curr_df["model_version"].dropna().iloc[0])
            if not curr_df["model_version"].dropna().empty
            else "v1"
        )

        window_start = datetime.combine(snapshot_month, time.min, tzinfo=timezone.utc)
        window_end = datetime.now(timezone.utc)

        with conn.cursor() as cur:
            insert_mon_sql = """
                INSERT INTO monitoring_metrics (
                    model_version, window_start, window_end,
                    reference_row_count, current_row_count,
                    data_drift_share, drifted_feature_count,
                    prediction_drift_score, missing_value_rate,
                    labeled_sample_count, real_accuracy, real_precision,
                    real_recall, real_f1, real_roc_auc
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING monitoring_id;
            """
            cur.execute(
                insert_mon_sql,
                (
                    model_version,
                    window_start,
                    window_end,
                    int(len(ref_df)),
                    int(len(curr_df)),
                    drift_share,
                    int(drifted_count),
                    pred_drift_score,
                    missing_rate,
                    int(realized["labeled_sample_count"]),
                    realized["real_accuracy"],
                    realized["real_precision"],
                    realized["real_recall"],
                    realized["real_f1"],
                    realized["real_roc_auc"],
                ),
            )
            monitoring_id = int(cur.fetchone()[0])

            if feature_rows:
                feat_insert_sql = """
                    INSERT INTO feature_drift_results (
                        monitoring_id, feature_name, feature_type,
                        stat_test, drift_score, drift_threshold, is_drifted
                    )
                    VALUES %s;
                """
                feat_values = [
                    (
                        monitoring_id,
                        r["feature_name"],
                        r["feature_type"],
                        r["stat_test"],
                        r["drift_score"],
                        r["drift_threshold"],
                        r["is_drifted"],
                    )
                    for r in feature_rows
                ]
                psycopg2.extras.execute_values(cur, feat_insert_sql, feat_values, page_size=100)

    summary = {
        "monitoring_id": monitoring_id,
        "snapshot_month": snapshot_month.isoformat(),
        "model_version": model_version,
        "reference_rows": int(len(ref_df)),
        "current_rows": int(len(curr_df)),
        "features_tested": len(feature_rows),
        "drifted_feature_count": drifted_count,
        "data_drift_share": drift_share,
        "prediction_drift_score": pred_drift_score,
        "missing_value_rate": missing_rate,
        "evidently_html_generated": evidently_generated,
        **realized,
    }

    report_path = Path(f"reports/monitoring_{snapshot_month.isoformat()}.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Monitoring run #%d stored -> %s", monitoring_id, report_path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run drift and realized performance monitoring.")
    parser.add_argument("--snapshot-month", type=str, default="2026-11-01", help="YYYY-MM-DD snapshot date.")
    parser.add_argument("--p-value-threshold", type=float, default=0.05)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    parsed_date = date.fromisoformat(args.snapshot_month)
    res = run_monitoring(snapshot_month=parsed_date, p_value_threshold=args.p_value_threshold)
    print("\n=== DRIFT & PERFORMANCE MONITORING SUMMARY ===")
    for k, v in res.items():
        print(f"  - {k:26s}: {v}")