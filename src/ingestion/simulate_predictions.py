import argparse
import logging
from datetime import date
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import psycopg2.extras
import yaml

from api.model_loader import load_production_model
from api.predict import classify_risk, customers_to_dataframe
from api.schemas import CustomerFeatures
from src.ingestion.db import get_db_connection


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("churnguard.simulate")

VALID_DRIFT_MODES = ("baseline", "gradual_drift", "sudden_drift")


def load_params(params_path: Path = Path("params.yaml")) -> dict:
    """Load pipeline parameters from YAML."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_drift_scenario(
    df: pd.DataFrame,
    drift_mode: str = "baseline",
    random_state: int = 42,
) -> pd.DataFrame:
    """Apply controlled synthetic shifts to a customer cohort for monitoring tests."""
    if drift_mode not in VALID_DRIFT_MODES:
        raise ValueError(f"Unsupported drift_mode '{drift_mode}'. Choose from {VALID_DRIFT_MODES}.")

    rng = np.random.default_rng(random_state)
    sim_df = df.copy()

    if drift_mode == "baseline":
        sim_df["tenure"] = np.clip(sim_df["tenure"] + 1, 0, 120).astype(int)
        sim_df["TotalCharges"] = np.round(
            np.maximum(0.0, sim_df["TotalCharges"] + sim_df["MonthlyCharges"]), 2
        )
        return sim_df

    if drift_mode == "gradual_drift":
        # Moderate upward shift in monthly charges and shift toward month-to-month contracts
        charge_multiplier = rng.normal(loc=1.08, scale=0.05, size=len(sim_df))
        sim_df["MonthlyCharges"] = np.round(
            np.clip(sim_df["MonthlyCharges"] * np.clip(charge_multiplier, 0.85, 1.4), 0.0, 10000.0),
            2,
        )
        sim_df["tenure"] = np.clip(sim_df["tenure"] - rng.integers(0, 4, size=len(sim_df)), 0, 120).astype(int)
        sim_df["TotalCharges"] = np.round(
            np.maximum(0.0, sim_df["tenure"] * sim_df["MonthlyCharges"]), 2
        )

        flip_mask = rng.random(len(sim_df)) < 0.15
        sim_df.loc[flip_mask, "Contract"] = "Month-to-month"
        return sim_df

    # sudden_drift: pronounced shift in charges, fiber/electronic billing, and short tenure
    charge_multiplier = rng.normal(loc=1.22, scale=0.08, size=len(sim_df))
    sim_df["MonthlyCharges"] = np.round(
        np.clip(sim_df["MonthlyCharges"] * np.clip(charge_multiplier, 0.9, 1.7), 0.0, 10000.0),
        2,
    )
    sim_df["tenure"] = np.clip(rng.integers(1, 13, size=len(sim_df)), 0, 120).astype(int)
    sim_df["TotalCharges"] = np.round(
        np.maximum(0.0, sim_df["tenure"] * sim_df["MonthlyCharges"]), 2
    )

    contract_mask = rng.random(len(sim_df)) < 0.35
    sim_df.loc[contract_mask, "Contract"] = "Month-to-month"

    internet_mask = rng.random(len(sim_df)) < 0.30
    sim_df.loc[internet_mask, "InternetService"] = "Fiber optic"
    return sim_df


def build_customer_schemas(df: pd.DataFrame) -> List[CustomerFeatures]:
    """Validate and convert rows into Pydantic CustomerFeatures objects."""
    records: List[CustomerFeatures] = []
    for row in df.itertuples(index=False):
        records.append(
            CustomerFeatures(
                customerID=str(row.customerID),
                gender=str(row.gender),
                SeniorCitizen=int(row.SeniorCitizen),
                Partner=str(row.Partner),
                Dependents=str(row.Dependents),
                tenure=int(row.tenure),
                PhoneService=str(row.PhoneService),
                MultipleLines=str(row.MultipleLines),
                InternetService=str(row.InternetService),
                OnlineSecurity=str(row.OnlineSecurity),
                OnlineBackup=str(row.OnlineBackup),
                DeviceProtection=str(row.DeviceProtection),
                TechSupport=str(row.TechSupport),
                StreamingTV=str(row.StreamingTV),
                StreamingMovies=str(row.StreamingMovies),
                Contract=str(row.Contract),
                PaperlessBilling=str(row.PaperlessBilling),
                PaymentMethod=str(row.PaymentMethod),
                MonthlyCharges=float(row.MonthlyCharges),
                TotalCharges=float(row.TotalCharges),
            )
        )
    return records


def simulate_and_predict(
    snapshot_month: date = date(2026, 11, 1),
    cohort_size: int = 500,
    drift_mode: str = "baseline",
    with_outcomes: bool = True,
    random_state: int = 42,
    params_path: Path = Path("params.yaml"),
) -> Dict[str, int]:
    """Generate a monthly cohort, upsert snapshots, run model inference, and log predictions."""
    params = load_params(params_path)
    data_cfg = params["data"]
    rng = np.random.default_rng(random_state)

    source_df = pd.read_csv(data_cfg["test_path"])
    sample_n = min(cohort_size, len(source_df))
    cohort_df = source_df.sample(n=sample_n, random_state=random_state).reset_index(drop=True)
    drifted_df = apply_drift_scenario(cohort_df, drift_mode=drift_mode, random_state=random_state)

    customers = build_customer_schemas(drifted_df)
    feature_df = customers_to_dataframe(customers)

    pipeline, metadata = load_production_model()
    model_version = metadata.get("model_version", "v1")
    probas = pipeline.predict_proba(feature_df)[:, 1]

    data_source = "simulated_monthly"
    is_simulated = True

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            snapshot_rows = [
                (
                    c.customerID,
                    snapshot_month,
                    data_source,
                    is_simulated,
                    c.tenure,
                    c.MultipleLines,
                    c.InternetService,
                    c.OnlineSecurity,
                    c.OnlineBackup,
                    c.DeviceProtection,
                    c.TechSupport,
                    c.StreamingTV,
                    c.StreamingMovies,
                    c.MonthlyCharges,
                    c.TotalCharges,
                )
                for c in customers
            ]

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
            psycopg2.extras.execute_values(cur, snapshot_sql, snapshot_rows, page_size=500)

            cur.execute(
                """
                SELECT snapshot_id, customer_id
                FROM customer_snapshots
                WHERE snapshot_month = %s AND data_source = %s;
                """,
                (snapshot_month, data_source),
            )
            snap_map = {r[1]: r[0] for r in cur.fetchall()}

            # Avoid duplicate batch prediction rows for the same (customer_id, snapshot_id, model_version)
            cur.execute(
                """
                SELECT customer_id, snapshot_id
                FROM predictions
                WHERE snapshot_id = ANY(%s) AND model_version = %s AND inference_mode = 'batch';
                """,
                (list(snap_map.values()), model_version),
            )
            already_predicted = {(r[0], r[1]) for r in cur.fetchall()}

            prediction_rows = []
            high_risk_count = 0
            for cust, raw_p in zip(customers, probas):
                prob = float(raw_p)
                pred = int(prob >= 0.50)
                risk = classify_risk(prob)
                if risk == "High":
                    high_risk_count += 1

                snap_id = snap_map.get(cust.customerID)
                if (cust.customerID, snap_id) not in already_predicted:
                    prediction_rows.append(
                        (
                            cust.customerID,
                            snap_id,
                            model_version,
                            "batch",
                            is_simulated,
                            round(prob, 4),
                            pred,
                            risk,
                        )
                    )

            if prediction_rows:
                pred_sql = """
                    INSERT INTO predictions (
                        customer_id, snapshot_id, model_version, inference_mode,
                        is_simulated, churn_probability, prediction, risk_category
                    )
                    VALUES %s;
                """
                psycopg2.extras.execute_values(cur, pred_sql, prediction_rows, page_size=500)

            outcomes_inserted = 0
            if with_outcomes:
                outcome_rows = []
                for cust, raw_p in zip(customers, probas):
                    snap_id = snap_map.get(cust.customerID)
                    # Draw delayed ground-truth label correlated with probability + scenario noise
                    noise = 0.12 if drift_mode == "sudden_drift" else 0.03
                    effective_p = float(np.clip(raw_p + rng.normal(0.0, noise), 0.01, 0.99))
                    actual_churn = int(rng.random() < effective_p)
                    outcome_rows.append(
                        (cust.customerID, snap_id, actual_churn, is_simulated, f"sim_{drift_mode}")
                    )

                outcome_sql = """
                    INSERT INTO actual_churn_outcomes (
                        customer_id, snapshot_id, actual_churn, is_simulated, source
                    )
                    VALUES %s
                    ON CONFLICT (customer_id, snapshot_id) DO UPDATE SET
                        actual_churn = EXCLUDED.actual_churn,
                        source = EXCLUDED.source;
                """
                psycopg2.extras.execute_values(cur, outcome_sql, outcome_rows, page_size=500)
                outcomes_inserted = len(outcome_rows)

    summary = {
        "cohort_size": sample_n,
        "snapshots_upserted": len(snapshot_rows),
        "new_predictions_inserted": len(prediction_rows),
        "high_risk_customers": high_risk_count,
        "outcomes_upserted": outcomes_inserted,
    }
    logger.info("Simulation (%s, %s) complete: %s", snapshot_month, drift_mode, summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate monthly customer snapshots and churn predictions.")
    parser.add_argument("--snapshot-month", type=str, default="2026-11-01", help="YYYY-MM-DD snapshot date.")
    parser.add_argument("--cohort-size", type=int, default=400, help="Number of customers in cohort.")
    parser.add_argument("--drift-mode", type=str, default="baseline", choices=VALID_DRIFT_MODES)
    parser.add_argument("--no-outcomes", action="store_true", help="Skip inserting ground-truth outcomes.")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    parsed_date = date.fromisoformat(args.snapshot_month)
    result = simulate_and_predict(
        snapshot_month=parsed_date,
        cohort_size=args.cohort_size,
        drift_mode=args.drift_mode,
        with_outcomes=not args.no_outcomes,
        random_state=args.random_state,
    )
    print("\n=== SIMULATION & PREDICTION SUMMARY ===")
    for k, v in result.items():
        print(f"  - {k:26s}: {v}")