import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict

import pandas as pd
import psycopg2.extras
import yaml

from src.ingestion.db import get_db_connection


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("churnguard.seed")


def load_params(params_path: Path = Path("params.yaml")) -> dict:
    """Load pipeline parameters from YAML."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_combined_processed_df(data_cfg: dict) -> pd.DataFrame:
    """Load and combine train.csv and test.csv cleanly for baseline seeding."""
    train_df = pd.read_csv(data_cfg["train_path"])
    test_df = pd.read_csv(data_cfg["test_path"])
    combined = pd.concat([train_df, test_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=[data_cfg["id_column"]], keep="last")
    return combined


def upsert_customers_and_snapshots(
    conn,
    df: pd.DataFrame,
    snapshot_month: date = date(2026, 10, 1),
    data_source: str = "kaggle_telco",
    is_simulated: bool = False,
) -> Dict[str, int]:
    """Upsert customers, baseline snapshots, and historical ground-truth outcomes."""
    customer_rows = []
    outcome_rows = []

    for row in df.itertuples(index=False):
        customer_rows.append(
            (
                str(row.customerID),
                str(row.gender),
                int(row.SeniorCitizen),
                str(row.Partner),
                str(row.Dependents),
                str(row.PhoneService),
                str(row.Contract),
                str(row.PaperlessBilling),
                str(row.PaymentMethod),
            )
        )
        if hasattr(row, "Churn") and pd.notna(row.Churn):
            outcome_rows.append((str(row.customerID), int(row.Churn), is_simulated, data_source))

    customer_sql = """
        INSERT INTO customers (
            customer_id, gender, senior_citizen, partner, dependents,
            phone_service, contract, paperless_billing, payment_method
        )
        VALUES %s
        ON CONFLICT (customer_id) DO UPDATE SET
            gender = EXCLUDED.gender,
            senior_citizen = EXCLUDED.senior_citizen,
            partner = EXCLUDED.partner,
            dependents = EXCLUDED.dependents,
            phone_service = EXCLUDED.phone_service,
            contract = EXCLUDED.contract,
            paperless_billing = EXCLUDED.paperless_billing,
            payment_method = EXCLUDED.payment_method,
            updated_at = NOW();
    """

    with conn.cursor() as cur:
        psycopg2.extras.execute_values(cur, customer_sql, customer_rows, page_size=500)

        # Fetch existing snapshot_ids for this snapshot_month & data_source
        cur.execute(
            """
            SELECT snapshot_id, customer_id
            FROM customer_snapshots
            WHERE snapshot_month = %s AND data_source = %s;
            """,
            (snapshot_month, data_source),
        )
        existing_snap_map = {r[1]: r[0] for r in cur.fetchall()}

        new_snapshot_rows = []
        for row in df.itertuples(index=False):
            cid = str(row.customerID)
            if cid not in existing_snap_map:
                new_snapshot_rows.append(
                    (
                        cid,
                        snapshot_month,
                        data_source,
                        is_simulated,
                        int(row.tenure),
                        str(row.MultipleLines),
                        str(row.InternetService),
                        str(row.OnlineSecurity),
                        str(row.OnlineBackup),
                        str(row.DeviceProtection),
                        str(row.TechSupport),
                        str(row.StreamingTV),
                        str(row.StreamingMovies),
                        float(row.MonthlyCharges),
                        float(row.TotalCharges),
                    )
                )

        if new_snapshot_rows:
            snapshot_sql = """
                INSERT INTO customer_snapshots (
                    customer_id, snapshot_month, data_source, is_simulated,
                    tenure, multiple_lines, internet_service, online_security,
                    online_backup, device_protection, tech_support, streaming_tv,
                    streaming_movies, monthly_charges, total_charges
                )
                VALUES %s
                ON CONFLICT (customer_id, snapshot_month, data_source) DO UPDATE SET
                    tenure = EXCLUDED.tenure,
                    multiple_lines = EXCLUDED.multiple_lines,
                    internet_service = EXCLUDED.internet_service,
                    online_security = EXCLUDED.online_security,
                    online_backup = EXCLUDED.online_backup,
                    device_protection = EXCLUDED.device_protection,
                    tech_support = EXCLUDED.tech_support,
                    streaming_tv = EXCLUDED.streaming_tv,
                    streaming_movies = EXCLUDED.streaming_movies,
                    monthly_charges = EXCLUDED.monthly_charges,
                    total_charges = EXCLUDED.total_charges,
                    is_simulated = EXCLUDED.is_simulated;
            """
            psycopg2.extras.execute_values(
                cur, snapshot_sql, new_snapshot_rows, page_size=500
            )

        cur.execute(
            """
            SELECT snapshot_id, customer_id
            FROM customer_snapshots
            WHERE snapshot_month = %s AND data_source = %s;
            """,
            (snapshot_month, data_source),
        )
        snap_map = {r[1]: r[0] for r in cur.fetchall()}

        outcome_insert_rows = [
            (cid, snap_map.get(cid), actual_churn, sim_flag, src_name)
            for cid, actual_churn, sim_flag, src_name in outcome_rows
        ]
        if outcome_insert_rows:
            outcome_sql = """
                INSERT INTO actual_churn_outcomes (
                    customer_id, snapshot_id, actual_churn, is_simulated, source
                )
                VALUES %s
                ON CONFLICT (customer_id, snapshot_id) DO UPDATE SET
                    actual_churn = EXCLUDED.actual_churn,
                    source = EXCLUDED.source;
            """
            psycopg2.extras.execute_values(
                cur, outcome_sql, outcome_insert_rows, page_size=500
            )

    return {
        "customers_upserted": len(customer_rows),
        "new_snapshots_inserted": len(new_snapshot_rows),
        "total_snapshots_in_month": len(snap_map),
        "outcomes_upserted": len(outcome_insert_rows),
    }


def upsert_production_model_metadata(
    conn,
    metadata_path: Path = Path("models/production_metadata.json"),
) -> None:
    """Upsert active production model metadata into model_metadata table."""
    if not metadata_path.exists():
        logger.warning("Production metadata not found at %s; skipping model_metadata seed.", metadata_path)
        return

    with open(metadata_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    metrics = meta.get("holdout_test_metrics", {})
    promoted_str = meta.get("promoted_at_utc")
    promoted_dt = (
        datetime.fromisoformat(promoted_str) if promoted_str else datetime.now(timezone.utc)
    )

    sql = """
        INSERT INTO model_metadata (
            model_name, model_version, mlflow_run_id, algorithm, feature_set,
            lifecycle_status, test_roc_auc, test_f1, test_recall, test_precision, promoted_at
        )
        VALUES (%s, %s, %s, %s, %s, 'production', %s, %s, %s, %s, %s)
        ON CONFLICT (model_name, model_version) DO UPDATE SET
            mlflow_run_id = EXCLUDED.mlflow_run_id,
            algorithm = EXCLUDED.algorithm,
            feature_set = EXCLUDED.feature_set,
            lifecycle_status = 'production',
            test_roc_auc = EXCLUDED.test_roc_auc,
            test_f1 = EXCLUDED.test_f1,
            test_recall = EXCLUDED.test_recall,
            test_precision = EXCLUDED.test_precision,
            promoted_at = EXCLUDED.promoted_at;
    """
    with conn.cursor() as cur:
        cur.execute(
            sql,
            (
                meta.get("model_name", "churnguard-model"),
                meta.get("model_version", "v1"),
                meta.get("mlflow_run_id", "unknown"),
                meta.get("algorithm", "random_forest"),
                meta.get("feature_set", "correlation"),
                metrics.get("roc_auc"),
                metrics.get("f1"),
                metrics.get("recall"),
                metrics.get("precision"),
                promoted_dt,
            ),
        )


def run_seed(params_path: Path = Path("params.yaml")) -> dict:
    """Execute idempotent baseline seeding into Supabase PostgreSQL."""
    params = load_params(params_path)
    data_cfg = params["data"]

    combined_df = load_combined_processed_df(data_cfg)
    with get_db_connection() as conn:
        counts = upsert_customers_and_snapshots(conn, combined_df)
        upsert_production_model_metadata(conn)

    logger.info("Seed completed: %s", counts)
    print("\n=== SUPABASE SEED SUMMARY ===")
    for k, v in counts.items():
        print(f"  - {k:26s}: {v}")
    return counts


if __name__ == "__main__":
    run_seed()