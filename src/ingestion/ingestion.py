import logging
from pathlib import Path
from typing import Tuple

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.ingestion.schema import get_telco_schema


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("churnguard.ingestion")


def load_params(params_path: Path = Path("params.yaml")) -> dict:
    """Load pipeline parameters from YAML."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clean_telco_dataframe(df: pd.DataFrame, include_target: bool = True) -> pd.DataFrame:
    """Clean raw Telco customer data without introducing data leakage.

    Steps:
    1. Strip leading/trailing whitespace from all string columns.
    2. Drop exact duplicate rows and duplicate customerIDs (keeping the latest row).
    3. Coerce TotalCharges to numeric; fill tenure==0 blanks with 0.0, drop any other unparseable rows.
    4. Map Churn ('Yes'/'No') to binary integers (1/0) when include_target=True.
    """
    cleaned = df.copy()

    # 1. Strip whitespace on object/string columns
    for col in cleaned.select_dtypes(include="object").columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # 2. Deduplicate
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    if "customerID" in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=["customerID"], keep="last")
    removed_dupes = before_dedup - len(cleaned)
    if removed_dupes > 0:
        logger.warning("Removed %d duplicate rows.", removed_dupes)

    # 3. Clean TotalCharges
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    zero_tenure_mask = cleaned["TotalCharges"].isna() & (cleaned["tenure"] == 0)
    if zero_tenure_mask.any():
        logger.info(
            "Imputing %d blank TotalCharges rows with 0.0 (tenure == 0).",
            int(zero_tenure_mask.sum()),
        )
        cleaned.loc[zero_tenure_mask, "TotalCharges"] = 0.0

    remaining_nulls = cleaned["TotalCharges"].isna().sum()
    if remaining_nulls > 0:
        logger.warning(
            "Dropping %d rows with unrecoverable null TotalCharges.", int(remaining_nulls)
        )
        cleaned = cleaned.dropna(subset=["TotalCharges"])

    # 4. Encode target column if present
    if include_target and "Churn" in cleaned.columns:
        if cleaned["Churn"].dtype == "object":
            cleaned["Churn"] = cleaned["Churn"].map({"Yes": 1, "No": 0})
        if cleaned["Churn"].isna().any():
            raise ValueError("Unexpected values found in 'Churn' column during encoding.")
        cleaned["Churn"] = cleaned["Churn"].astype(int)

    return cleaned.reset_index(drop=True)


def validate_dataframe(df: pd.DataFrame, include_target: bool = True) -> pd.DataFrame:
    """Validate a cleaned DataFrame against the Pandera contract."""
    schema = get_telco_schema(include_target=include_target)
    return schema.validate(df, lazy=True)


def run_ingestion(params_path: Path = Path("params.yaml")) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Execute full ingestion: load -> clean -> validate -> stratified split -> save."""
    params = load_params(params_path)["data"]

    raw_path = Path(params["raw_path"])
    train_path = Path(params["train_path"])
    test_path = Path(params["test_path"])
    reference_path = Path(params["reference_path"])
    target_col = params["target_column"]
    test_size = params["test_size"]
    random_state = params["random_state"]

    logger.info("Loading raw dataset from %s", raw_path)
    raw_df = pd.read_csv(raw_path)
    logger.info("Loaded %d rows and %d columns.", raw_df.shape[0], raw_df.shape[1])

    cleaned_df = clean_telco_dataframe(raw_df, include_target=True)
    validated_df = validate_dataframe(cleaned_df, include_target=True)
    logger.info("Pandera schema validation passed for %d rows.", len(validated_df))

    train_df, test_df = train_test_split(
        validated_df,
        test_size=test_size,
        random_state=random_state,
        stratify=validated_df[target_col],
    )

    train_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    # Save training split as the initial reference baseline for Evidently drift monitoring
    train_df.to_csv(reference_path, index=False)

    logger.info(
        "Saved train (%d rows, churn=%.2f%%) -> %s",
        len(train_df),
        train_df[target_col].mean() * 100,
        train_path,
    )
    logger.info(
        "Saved test  (%d rows, churn=%.2f%%) -> %s",
        len(test_df),
        test_df[target_col].mean() * 100,
        test_path,
    )
    logger.info("Saved monitoring reference baseline -> %s", reference_path)

    return train_df, test_df


if __name__ == "__main__":
    run_ingestion()