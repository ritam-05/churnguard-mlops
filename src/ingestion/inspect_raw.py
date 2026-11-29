from pathlib import Path
import pandas as pd


RAW_DATA_PATH = Path("data/raw/telco_customer_churn.csv")


def inspect_raw_dataset(file_path: Path = RAW_DATA_PATH) -> None:
    """Inspect the raw Telco Customer Churn CSV for shape, types, nulls, and quirks."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{file_path}'. "
            "Download WA_Fn-UseC_-Telco-Customer-Churn.csv from Kaggle and save it there."
        )

    df = pd.read_csv(file_path)

    print("=== DATASET SHAPE ===")
    print(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}\n")

    print("=== COLUMNS & DATA TYPES ===")
    print(df.dtypes.to_string())
    print()

    print("=== STANDARD NULL COUNTS ===")
    print(df.isnull().sum()[df.isnull().sum() > 0].to_string() or "No standard NaN values found.")
    print()

    print("=== BLANK / WHITESPACE-ONLY STRINGS ===")
    blank_counts = {}
    for col in df.select_dtypes(include="object").columns:
        count = df[col].astype(str).str.strip().eq("").sum()
        if count > 0:
            blank_counts[col] = int(count)
    print(blank_counts if blank_counts else "No blank strings found.")
    print()

    print("=== DUPLICATE CHECK ===")
    print(f"Full-row duplicates: {df.duplicated().sum()}")
    print(f"Duplicate customerIDs: {df['customerID'].duplicated().sum()}\n")

    print("=== TARGET DISTRIBUTION (Churn) ===")
    counts = df["Churn"].value_counts()
    pcts = df["Churn"].value_counts(normalize=True).mul(100).round(2)
    target_summary = pd.DataFrame({"count": counts, "percent": pcts})
    print(target_summary.to_string())


if __name__ == "__main__":
    inspect_raw_dataset()