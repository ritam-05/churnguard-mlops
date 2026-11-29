import json
import logging
import os
from pathlib import Path
from typing import Any, Tuple

import joblib


logger = logging.getLogger("churnguard.api.loader")

DEFAULT_MODEL_PATH = Path("models/production_pipeline.joblib")
DEFAULT_METADATA_PATH = Path("models/production_metadata.json")


def load_production_model(
    model_path: Path | None = None,
    metadata_path: Path | None = None,
) -> Tuple[Any, dict]:
    """Load the approved Scikit-learn Pipeline and its metadata from disk."""
    env_model = os.getenv("PRODUCTION_MODEL_PATH")
    env_meta = os.getenv("PRODUCTION_METADATA_PATH")

    resolved_model_path = Path(env_model) if env_model else (model_path or DEFAULT_MODEL_PATH)
    resolved_meta_path = Path(env_meta) if env_meta else (metadata_path or DEFAULT_METADATA_PATH)

    if not resolved_model_path.exists():
        raise FileNotFoundError(
            f"Production model artifact not found at '{resolved_model_path}'."
        )

    pipeline = joblib.load(resolved_model_path)

    if resolved_meta_path.exists():
        with open(resolved_meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    else:
        metadata = {
            "model_name": "churnguard-model",
            "model_version": os.getenv("MODEL_VERSION", "v1"),
            "mlflow_run_id": "unknown",
            "algorithm": "random_forest",
            "feature_set": "correlation",
            "promoted_at_utc": "unknown",
            "holdout_test_metrics": {},
        }

    logger.info(
        "Loaded production model '%s' (%s) from %s",
        metadata.get("model_name", "churnguard-model"),
        metadata.get("model_version", "v1"),
        resolved_model_path,
    )
    return pipeline, metadata