import numpy as np
import pandas as pd
import pytest

from src.preprocessing.preprocessor import (
    ALL_FEATURE_COLUMNS,
    build_preprocessor,
    get_feature_names,
    split_features_target,
)


@pytest.fixture
def sample_cleaned_df() -> pd.DataFrame:
    """Return a small cleaned Telco DataFrame for preprocessing unit tests."""
    return pd.DataFrame(
        [
            {
                "customerID": "0001-AAAAA",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 55.5,
                "TotalCharges": 666.0,
                "Churn": 0,
            },
            {
                "customerID": "0002-BBBBB",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "Yes",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "No",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 95.0,
                "TotalCharges": 190.0,
                "Churn": 1,
            },
        ]
    )


def test_split_features_target_drops_id_and_target(sample_cleaned_df: pd.DataFrame) -> None:
    """split_features_target must drop customerID and Churn from X."""
    X, y = split_features_target(sample_cleaned_df)
    assert "customerID" not in X.columns
    assert "Churn" not in X.columns
    assert set(X.columns) == set(ALL_FEATURE_COLUMNS)
    assert list(y) == [0, 1]


def test_preprocessor_fit_transform_no_nans(sample_cleaned_df: pd.DataFrame) -> None:
    """Fitted preprocessor must output a dense numeric array with zero NaNs."""
    X, _ = split_features_target(sample_cleaned_df)
    preprocessor = build_preprocessor()
    X_out = preprocessor.fit_transform(X)
    names = get_feature_names(preprocessor)

    assert X_out.shape[0] == 2
    assert X_out.shape[1] == len(names)
    assert np.isnan(X_out).sum() == 0


def test_preprocessor_handles_unseen_category_gracefully(sample_cleaned_df: pd.DataFrame) -> None:
    """Unseen categories at inference time must not crash transform()."""
    X_train, _ = split_features_target(sample_cleaned_df)
    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)

    X_unseen = X_train.iloc[[0]].copy()
    X_unseen["Contract"] = "Three year"  # Unseen category

    X_out = preprocessor.transform(X_unseen)
    assert X_out.shape[0] == 1
    assert np.isnan(X_out).sum() == 0