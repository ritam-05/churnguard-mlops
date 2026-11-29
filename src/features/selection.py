import json
import logging
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.preprocessing.preprocessor import (
    build_preprocessor,
    get_feature_names,
    split_features_target,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("churnguard.features")


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer that drops highly correlated features.

    Fits strictly on training data inside a Pipeline to prevent data leakage.
    """

    def __init__(self, threshold: float = 0.85) -> None:
        self.threshold = threshold

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "CorrelationFilter":
        X_arr = np.asarray(X, dtype=float)
        n_features = X_arr.shape[1]

        # Compute absolute correlation matrix safely (handle zero-variance columns)
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.abs(np.corrcoef(X_arr, rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0)

        keep_mask = np.ones(n_features, dtype=bool)
        for i in range(n_features):
            if not keep_mask[i]:
                continue
            for j in range(i + 1, n_features):
                if keep_mask[j] and corr[i, j] > self.threshold:
                    keep_mask[j] = False

        self.support_mask_ = keep_mask
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        return X_arr[:, self.support_mask_]

    def get_support(self) -> np.ndarray:
        return self.support_mask_


def build_feature_selector(
    method: str,
    random_state: int = 42,
    corr_threshold: float = 0.85,
    rfe_n_features: int = 20,
    tree_threshold: str = "median",
) -> BaseEstimator:
    """Factory returning an unfitted feature selector for use inside a Pipeline.

    Args:
        method: One of 'correlation', 'rfe', or 'tree_importance'.
    """
    if method == "correlation":
        return CorrelationFilter(threshold=corr_threshold)

    if method == "rfe":
        base_lr = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        )
        return RFE(estimator=base_lr, n_features_to_select=rfe_n_features, step=1)

    if method == "tree_importance":
        base_rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        return SelectFromModel(estimator=base_rf, threshold=tree_threshold)

    raise ValueError(f"Unknown feature selection method: '{method}'")


def load_params(params_path: Path = Path("params.yaml")) -> dict:
    """Load pipeline parameters from YAML."""
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_selectors_in_cv(params_path: Path = Path("params.yaml")) -> Dict[str, dict]:
    """Run all 3 feature selectors strictly inside StratifiedKFold training folds.

    Measures how many features each method selects and which features are
    consistently selected across all folds (fold stability).
    """
    params = load_params(params_path)
    data_cfg = params["data"]
    feat_cfg = params["features"]

    train_df = pd.read_csv(data_cfg["train_path"])
    X, y = split_features_target(
        train_df,
        target_col=data_cfg["target_column"],
        id_col=data_cfg["id_column"],
    )

    cv_folds = feat_cfg["cv_folds"]
    random_state = data_cfg["random_state"]
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    methods = ["correlation", "rfe", "tree_importance"]
    results: Dict[str, dict] = {}

    for method in methods:
        logger.info("Evaluating selector '%s' across %d CV folds...", method, cv_folds)
        fold_counts: List[int] = []
        selection_counter: Counter = Counter()

        for fold_idx, (tr_idx, _) in enumerate(skf.split(X, y), start=1):
            X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]

            pipe = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "selector",
                        build_feature_selector(
                            method=method,
                            random_state=random_state,
                            corr_threshold=feat_cfg["corr_threshold"],
                            rfe_n_features=feat_cfg["rfe_n_features"],
                            tree_threshold=feat_cfg["tree_importance_threshold"],
                        ),
                    ),
                ]
            )
            pipe.fit(X_tr, y_tr)

            feature_names = get_feature_names(pipe.named_steps["preprocessor"])
            support_mask = pipe.named_steps["selector"].get_support()
            selected_in_fold = [
                name for name, keep in zip(feature_names, support_mask) if keep
            ]

            fold_counts.append(len(selected_in_fold))
            selection_counter.update(selected_in_fold)

        # Features selected in ALL cv_folds (100% stable)
        stable_features = sorted(
            [feat for feat, cnt in selection_counter.items() if cnt == cv_folds]
        )
        # Features selected in at least majority of folds (>= 3 of 5)
        majority_features = sorted(
            [feat for feat, cnt in selection_counter.items() if cnt >= (cv_folds // 2 + 1)]
        )

        results[method] = {
            "cv_folds": cv_folds,
            "avg_selected_count": round(float(np.mean(fold_counts)), 2),
            "fold_selected_counts": fold_counts,
            "stable_all_folds_count": len(stable_features),
            "stable_all_folds_features": stable_features,
            "majority_folds_count": len(majority_features),
            "majority_folds_features": majority_features,
        }

    # Compute overlap across all 3 methods (using majority-fold features)
    corr_set = set(results["correlation"]["majority_folds_features"])
    rfe_set = set(results["rfe"]["majority_folds_features"])
    tree_set = set(results["tree_importance"]["majority_folds_features"])

    comparison = {
        "methods": results,
        "overlap": {
            "all_three_count": len(corr_set & rfe_set & tree_set),
            "all_three_features": sorted(corr_set & rfe_set & tree_set),
            "rfe_and_tree_count": len(rfe_set & tree_set),
            "rfe_and_tree_features": sorted(rfe_set & tree_set),
        },
    }

    report_path = Path("reports/feature_selection_summary.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    logger.info("Saved feature selection comparison -> %s", report_path)

    print("\n=== FEATURE SELECTION COMPARISON (5-FOLD CV, TRAIN SET ONLY) ===")
    for method, info in results.items():
        print(
            f"  - {method:16s}: avg_selected={info['avg_selected_count']:5.1f} | "
            f"100%-stable={info['stable_all_folds_count']:2d} | "
            f"majority(>=3/5)={info['majority_folds_count']:2d}"
        )
    print(
        f"\nConsensus features (selected by ALL 3 methods): "
        f"{comparison['overlap']['all_three_count']}"
    )
    print(
        f"Supervised consensus (RFE & Tree Importance): "
        f"{comparison['overlap']['rfe_and_tree_count']}"
    )
    print("Top RFE & Tree consensus features:", comparison["overlap"]["rfe_and_tree_features"][:10])

    return comparison


if __name__ == "__main__":
    evaluate_selectors_in_cv()