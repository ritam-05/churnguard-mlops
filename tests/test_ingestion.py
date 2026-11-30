from pathlib import Path

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from src.ingestion.ingestion import clean_telco_dataframe, validate_dataframe


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Return a minimal valid raw Telco DataFrame (2 rows) for unit testing."""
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
                "TotalCharges": "666.0",
                "Churn": "No",
            },
            {
                "customerID": "0002-BBBBB",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 89.9,
                "TotalCharges": " ",  # Blank string for tenure == 0
                "Churn": "Yes",
            },
        ]
    )


def test_clean_and_validate_valid_data(sample_raw_df: pd.DataFrame) -> None:
    """Valid raw data should clean, impute tenure==0 TotalCharges, and pass Pandera."""
    cleaned = clean_telco_dataframe(sample_raw_df, include_target=True)
    validated = validate_dataframe(cleaned, include_target=True)

    assert len(validated) == 2
    assert validated.loc[validated["customerID"] == "0002-BBBBB", "TotalCharges"].iloc[0] == 0.0
    assert set(validated["Churn"].unique()) == {0, 1}


def test_deduplication_keeps_latest_customer_row(sample_raw_df: pd.DataFrame) -> None:
    """Duplicate customerIDs should be deduplicated, keeping the last occurrence."""
    dup_row = sample_raw_df.iloc[[0]].copy()
    dup_row["MonthlyCharges"] = 99.99
    df_with_dupe = pd.concat([sample_raw_df, dup_row], ignore_index=True)

    cleaned = clean_telco_dataframe(df_with_dupe, include_target=True)
    assert len(cleaned) == 2
    assert cleaned.loc[cleaned["customerID"] == "0001-AAAAA", "MonthlyCharges"].iloc[0] == 99.99


def test_invalid_category_fails_validation(sample_raw_df: pd.DataFrame) -> None:
    """Unexpected category values (e.g., invalid Contract) must raise SchemaErrors."""
    bad_df = sample_raw_df.copy()
    bad_df.loc[0, "Contract"] = "Three year"
    cleaned = clean_telco_dataframe(bad_df, include_target=True)

    with pytest.raises(SchemaErrors):
        validate_dataframe(cleaned, include_target=True)


def test_negative_monthly_charges_fails_validation(sample_raw_df: pd.DataFrame) -> None:
    """Negative MonthlyCharges must be rejected by Pandera."""
    bad_df = sample_raw_df.copy()
    bad_df.loc[0, "MonthlyCharges"] = -10.0
    cleaned = clean_telco_dataframe(bad_df, include_target=True)

    with pytest.raises(SchemaErrors):
        validate_dataframe(cleaned, include_target=True)


def test_inference_schema_without_target(sample_raw_df: pd.DataFrame) -> None:
    """Unlabeled inference data (no Churn column) should validate when include_target=False."""
    inference_df = sample_raw_df.drop(columns=["Churn"])
    cleaned = clean_telco_dataframe(inference_df, include_target=False)
    validated = validate_dataframe(cleaned, include_target=False)

    assert "Churn" not in validated.columns
    assert len(validated) == 2


@pytest.mark.skipif(
    not (Path("data/processed/train.csv").exists() and Path("data/processed/test.csv").exists()),
    reason="Processed train/test splits are DVC-tracked and not present in this environment.",
)
def test_train_test_splits_have_no_leakage_and_preserve_ratio() -> None:
    """Saved train/test splits must have zero overlapping customerIDs and matching churn rates."""
    train_path = Path("data/processed/train.csv")
    test_path = Path("data/processed/test.csv")

    assert train_path.exists(), "train.csv missing — run dvc repro first."
    assert test_path.exists(), "test.csv missing — run dvc repro first."

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    overlap = set(train_df["customerID"]).intersection(set(test_df["customerID"]))
    assert len(overlap) == 0, f"Found {len(overlap)} overlapping customerIDs between train and test!"

    train_rate = train_df["Churn"].mean()
    test_rate = test_df["Churn"].mean()
    assert abs(train_rate - test_rate) < 0.01
