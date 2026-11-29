import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless/scripted execution
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import yaml


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("churnguard.eda")

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
KEY_CATEGORICAL_COLS = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "PaperlessBilling",
    "SeniorCitizen",
]


def load_params(params_path: Path = Path("params.yaml")) -> dict:
    """Load pipeline parameters from YAML."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_iqr_outliers(series: pd.Series) -> dict:
    """Calculate IQR bounds and outlier count for a numeric Series."""
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_count = int(((series < lower) | (series > upper)).sum())
    return {
        "q1": round(q1, 2),
        "q3": round(q3, 2),
        "iqr": round(iqr, 2),
        "lower_bound": round(lower, 2),
        "upper_bound": round(upper, 2),
        "outlier_count": outlier_count,
    }


def save_eda_plots(df: pd.DataFrame, target_col: str, figures_dir: Path) -> None:
    """Generate and save core EDA visualizations to reports/figures/."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Target class distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[target_col].value_counts().sort_index()
    ax.bar(["No Churn (0)", "Churn (1)"], counts.values, color=["#4C72B0", "#DD8452"])
    ax.set_title("Training Set Churn Distribution")
    ax.set_ylabel("Customer Count")
    for idx, val in enumerate(counts.values):
        ax.text(idx, val + 50, f"{val} ({val / len(df) * 100:.1f}%)", ha="center")
    fig.tight_layout()
    fig.savefig(figures_dir / "churn_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Numeric distributions by churn status
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, NUMERIC_COLS):
        sns.histplot(data=df, x=col, hue=target_col, kde=True, bins=30, ax=ax)
        ax.set_title(f"{col} by Churn")
    fig.tight_layout()
    fig.savefig(figures_dir / "numeric_distributions.png", dpi=150)
    plt.close(fig)

    # 3. Churn rate by Contract and InternetService
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col in zip(axes, ["Contract", "InternetService"]):
        rates = df.groupby(col)[target_col].mean().sort_values(ascending=False) * 100
        sns.barplot(x=rates.index, y=rates.values, ax=ax, color="#DD8452")
        ax.set_title(f"Churn Rate (%) by {col}")
        ax.set_ylabel("Churn Rate (%)")
        ax.set_ylim(0, 60)
        for idx, val in enumerate(rates.values):
            ax.text(idx, val + 1.2, f"{val:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(figures_dir / "churn_by_contract_internet.png", dpi=150)
    plt.close(fig)


def run_eda(params_path: Path = Path("params.yaml")) -> dict:
    """Run leak-free EDA on the training split and save summary report + plots."""
    params = load_params(params_path)["data"]
    train_path = Path(params["train_path"])
    target_col = params["target_column"]

    logger.info("Loading training data for EDA from %s", train_path)
    df = pd.read_csv(train_path)

    # 1. Class balance
    churn_counts = df[target_col].value_counts().to_dict()
    churn_rate = round(float(df[target_col].mean() * 100), 2)

    # 2. Numeric summary & IQR outliers
    numeric_stats = {}
    for col in NUMERIC_COLS:
        numeric_stats[col] = {
            "mean": round(float(df[col].mean()), 2),
            "median": round(float(df[col].median()), 2),
            "std": round(float(df[col].std()), 2),
            "min": round(float(df[col].min()), 2),
            "max": round(float(df[col].max()), 2),
            "skew": round(float(df[col].skew()), 2),
            "outliers": compute_iqr_outliers(df[col]),
        }

    # 3. Numeric correlations
    corr_matrix = df[NUMERIC_COLS + [target_col]].corr().round(3).to_dict()

    # 4. Churn rate by key categorical segments
    segment_churn_rates = {}
    for col in KEY_CATEGORICAL_COLS:
        rates = (df.groupby(col)[target_col].mean() * 100).round(2).to_dict()
        segment_churn_rates[col] = {str(k): float(v) for k, v in rates.items()}

    summary = {
        "dataset": str(train_path),
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "class_balance": {
            "no_churn_0": int(churn_counts.get(0, 0)),
            "churn_1": int(churn_counts.get(1, 0)),
            "churn_rate_pct": churn_rate,
        },
        "numeric_stats": numeric_stats,
        "numeric_correlations": corr_matrix,
        "segment_churn_rates_pct": segment_churn_rates,
    }

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = reports_dir / "eda_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_eda_plots(df, target_col, reports_dir / "figures")

    logger.info("Saved EDA summary -> %s", summary_path)
    logger.info("Saved EDA plots   -> %s", reports_dir / "figures")

    print("\n=== EDA KEY FINDINGS (TRAIN SET ONLY) ===")
    print(f"Rows: {summary['row_count']} | Churn Rate: {churn_rate}%")
    print("\nNumeric Outliers (IQR method):")
    for col, stats in numeric_stats.items():
        print(
            f"  - {col:15s}: mean={stats['mean']:7.2f}, median={stats['median']:7.2f}, "
            f"skew={stats['skew']:5.2f}, outliers={stats['outliers']['outlier_count']}"
        )
    print("\nChurn Rate (%) by Contract:")
    for k, v in segment_churn_rates["Contract"].items():
        print(f"  - {k:16s}: {v:.2f}%")
    print("\nChurn Rate (%) by InternetService:")
    for k, v in segment_churn_rates["InternetService"].items():
        print(f"  - {k:16s}: {v:.2f}%")
    print("\nNumeric Correlations with Churn:")
    for col in NUMERIC_COLS:
        print(f"  - {col:15s}: {corr_matrix[target_col][col]:+.3f}")
    print(
        f"\nTenure vs TotalCharges correlation: "
        f"{corr_matrix['tenure']['TotalCharges']:+.3f}"
    )

    return summary


if __name__ == "__main__":
    run_eda()