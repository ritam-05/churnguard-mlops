from typing import Any, List

import pandas as pd

from api.schemas import CustomerFeatures, PredictionResponse
from src.preprocessing.preprocessor import ALL_FEATURE_COLUMNS


def classify_risk(probability: float) -> str:
    """Map churn probability [0.0, 1.0] into an actionable business risk tier."""
    if probability >= 0.70:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"


def customers_to_dataframe(customers: List[CustomerFeatures]) -> pd.DataFrame:
    """Convert validated Pydantic customer records into a feature DataFrame."""
    rows = []
    for item in customers:
        payload = item.model_dump()
        payload.pop("customerID", None)
        rows.append(payload)

    df = pd.DataFrame(rows, columns=ALL_FEATURE_COLUMNS)
    return df


def predict_single(
    pipeline: Any,
    model_version: str,
    customer: CustomerFeatures,
    threshold: float = 0.50,
) -> PredictionResponse:
    """Generate a churn prediction for a single customer."""
    df = customers_to_dataframe([customer])
    proba = float(pipeline.predict_proba(df)[0, 1])
    pred = int(proba >= threshold)
    risk = classify_risk(proba)

    return PredictionResponse(
        customerID=customer.customerID,
        churn_probability=round(proba, 4),
        prediction=pred,
        risk_category=risk,
        model_version=model_version,
    )


def predict_batch(
    pipeline: Any,
    model_version: str,
    customers: List[CustomerFeatures],
    threshold: float = 0.50,
) -> List[PredictionResponse]:
    """Generate churn predictions for a batch of customers."""
    df = customers_to_dataframe(customers)
    probas = pipeline.predict_proba(df)[:, 1]

    results: List[PredictionResponse] = []
    for customer, raw_proba in zip(customers, probas):
        proba = float(raw_proba)
        pred = int(proba >= threshold)
        results.append(
            PredictionResponse(
                customerID=customer.customerID,
                churn_probability=round(proba, 4),
                prediction=pred,
                risk_category=classify_risk(proba),
                model_version=model_version,
            )
        )
    return results