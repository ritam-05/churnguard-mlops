from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    """Input schema for a single Telco customer record."""

    model_config = ConfigDict(str_strip_whitespace=True)

    customerID: Optional[str] = Field(default=None, min_length=1, max_length=64)
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(..., ge=0, le=120)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., ge=0.0, le=10000.0)
    TotalCharges: float = Field(..., ge=0.0, le=1000000.0)


class BatchPredictionRequest(BaseModel):
    """Request schema for batch customer churn predictions."""

    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    """Response schema for a single customer churn prediction."""

    customerID: Optional[str] = None
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    prediction: int = Field(..., ge=0, le=1)
    risk_category: Literal["Low", "Medium", "High"]
    model_version: str


class BatchPredictionResponse(BaseModel):
    """Response schema for batch churn predictions."""

    model_version: str
    count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str
    model_loaded: bool
    model_version: Optional[str] = None


class ModelInfoResponse(BaseModel):
    """Metadata response describing the active production model."""

    model_name: str
    model_version: str
    mlflow_run_id: str
    algorithm: str
    feature_set: str
    promoted_at_utc: str
    holdout_test_metrics: dict[str, float]