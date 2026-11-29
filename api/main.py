import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, status

from api.model_loader import load_production_model
from api.predict import predict_batch, predict_single
from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerFeatures,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)


load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("churnguard.api")


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    """Validate X-API-Key header when API_KEY environment variable is configured."""
    expected_key = os.getenv("API_KEY", "").strip()
    if not expected_key or expected_key == "change_me_to_a_strong_random_key":
        # Allow local unauthenticated access only when no real API_KEY is set
        return

    if not x_api_key or x_api_key != expected_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the production model pipeline once on application startup."""
    try:
        pipeline, metadata = load_production_model()
        app.state.pipeline = pipeline
        app.state.metadata = metadata
        app.state.model_loaded = True
    except Exception as exc:
        logger.error("Failed to load production model at startup: %s", exc)
        app.state.pipeline = None
        app.state.metadata = {}
        app.state.model_loaded = False

    yield

    logger.info("Shutting down ChurnGuard inference service.")


app = FastAPI(
    title="ChurnGuard Inference API",
    description="Customer churn prediction service backed by a Scikit-learn MLflow pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service health and model readiness status."""
    model_loaded = bool(getattr(app.state, "model_loaded", False))
    metadata = getattr(app.state, "metadata", {}) or {}
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_version=metadata.get("model_version"),
    )


@app.get(
    "/model/info",
    response_model=ModelInfoResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["Model"],
)
def get_model_info() -> ModelInfoResponse:
    """Return metadata and holdout evaluation metrics of the active production model."""
    if not getattr(app.state, "model_loaded", False):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Production model is not loaded.",
        )
    meta = app.state.metadata
    return ModelInfoResponse(
        model_name=meta.get("model_name", "churnguard-model"),
        model_version=meta.get("model_version", "v1"),
        mlflow_run_id=meta.get("mlflow_run_id", "unknown"),
        algorithm=meta.get("algorithm", "random_forest"),
        feature_set=meta.get("feature_set", "correlation"),
        promoted_at_utc=meta.get("promoted_at_utc", "unknown"),
        holdout_test_metrics=meta.get("holdout_test_metrics", {}),
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["Inference"],
)
def predict_customer(customer: CustomerFeatures) -> PredictionResponse:
    """Predict churn probability and risk category for a single customer."""
    if not getattr(app.state, "model_loaded", False):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Production model is not loaded.",
        )
    version = app.state.metadata.get("model_version", "v1")
    return predict_single(app.state.pipeline, version, customer)


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["Inference"],
)
def predict_customer_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predict churn probability and risk category for a batch of customers."""
    if not getattr(app.state, "model_loaded", False):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Production model is not loaded.",
        )
    version = app.state.metadata.get("model_version", "v1")
    preds = predict_batch(app.state.pipeline, version, request.customers)
    return BatchPredictionResponse(
        model_version=version,
        count=len(preds),
        predictions=preds,
    )