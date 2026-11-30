import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app


SAMPLE_CUSTOMER = {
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
    "TotalCharges": 1020.0,
}


@pytest.mark.skipif(
    not Path("models/production_pipeline.joblib").exists(),
    reason="Production model artifact not generated yet.",
)
def test_health_and_model_info() -> None:
    """Health and model/info endpoints should report v1 readiness."""
    api_key = os.getenv("API_KEY")
    headers = {"X-API-Key": api_key} if api_key else None
    with TestClient(app) as client:
        health = client.get("/health", headers=headers)
        assert health.status_code == 200
        health_data = health.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True
        assert health_data["model_version"] == "v1"

        info = client.get("/model/info", headers=headers)
        assert info.status_code == 200
        info_data = info.json()
        assert info_data["model_name"] == "churnguard-model"
        assert info_data["model_version"] == "v1"


@pytest.mark.skipif(
    not Path("models/production_pipeline.joblib").exists(),
    reason="Production model artifact not generated yet.",
)
def test_predict_single_and_batch() -> None:
    """Single and batch prediction endpoints must return valid probabilities and risk tiers."""
    api_key = os.getenv("API_KEY")
    headers = {"X-API-Key": api_key} if api_key else None
    with TestClient(app) as client:
        single_resp = client.post("/predict", json=SAMPLE_CUSTOMER, headers=headers)
        assert single_resp.status_code == 200
        single_data = single_resp.json()
        assert 0.0 <= single_data["churn_probability"] <= 1.0
        assert single_data["prediction"] in (0, 1)
        assert single_data["risk_category"] in ("Low", "Medium", "High")
        assert single_data["model_version"] == "v1"

        second_customer = {**SAMPLE_CUSTOMER, "customerID": "0002-TEST", "tenure": 60}
        batch_resp = client.post(
            "/predict/batch",
            json={"customers": [SAMPLE_CUSTOMER, second_customer]},
            headers=headers,
        )
        assert batch_resp.status_code == 200
        batch_data = batch_resp.json()
        assert batch_data["count"] == 2
        assert len(batch_data["predictions"]) == 2


def test_predict_rejects_invalid_payload() -> None:
    """Invalid input values (e.g., negative tenure) must return 422."""
    bad_payload = {**SAMPLE_CUSTOMER, "tenure": -5}
    api_key = os.getenv("API_KEY")
    headers = {"X-API-Key": api_key} if api_key else None
    with TestClient(app) as client:
        resp = client.post("/predict", json=bad_payload, headers=headers)
        assert resp.status_code == 422


def test_api_key_enforcement_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """When API_KEY is set to a real secret, missing/wrong X-API-Key must return 401."""
    monkeypatch.setenv("API_KEY", "super-secret-test-key-123")
    with TestClient(app) as client:
        unauthorized = client.get("/model/info")
        assert unauthorized.status_code == 401

        authorized = client.get("/model/info", headers={"X-API-Key": "super-secret-test-key-123"})
        # 200 if model loaded, 503 if model artifact absent in a clean test runner
        assert authorized.status_code in (200, 503)
