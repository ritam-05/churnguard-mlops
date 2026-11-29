import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("churnguard.preprocessor")

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

NUMERIC_FEATURES: List[str] = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

BINARY_NUMERIC_FEATURES: List[str] = [
    "SeniorCitizen",
]

CATEGORICAL_FEATURES: List[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ALL_FEATURE_COLUMNS: List[str] = (
    NUMERIC_FEATURES + BINARY_NUMERIC_FEATURES + CATEGORICAL_FEATURES
)


def split_features_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    id_col: str = ID_COLUMN,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate model input features (X) from the target (y), dropping customerID."""
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame.")

    drop_cols = [c for c in [id_col, target_col] if c in df.columns]
    X = df.drop(columns=drop_cols).copy()
    y = df[target_col].astype(int).copy()
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Build an unfitted, leak-free ColumnTransformer for Telco customer features.

    Returns:
        An unfitted scikit-learn ColumnTransformer ready to be placed inside a Pipeline.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("bin", binary_pipeline, BINARY_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return preprocessor


def get_feature_names(fitted_preprocessor: ColumnTransformer) -> List[str]:
    """Extract clean output feature names from a fitted ColumnTransformer."""
    return list(fitted_preprocessor.get_feature_names_out())


if __name__ == "__main__":
    train_path = Path("data/processed/train.csv")
    train_df = pd.read_csv(train_path)

    X_train, y_train = split_features_target(train_df)
    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X_train)
    feature_names = get_feature_names(preprocessor)

    logger.info("Raw X_train shape        : %s", X_train.shape)
    logger.info("Transformed X_train shape: %s", X_transformed.shape)
    logger.info("Total NaNs after transform: %d", int(np.isnan(X_transformed).sum()))
    logger.info("Sample transformed features (first 8): %s", feature_names[:8])