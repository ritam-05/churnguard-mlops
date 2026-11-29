from src.registry.validate_and_register import check_minimum_thresholds


DEFAULT_THRESHOLDS = {
    "min_recall": 0.70,
    "min_precision": 0.48,
    "min_f1": 0.58,
    "min_roc_auc": 0.80,
}


def test_check_minimum_thresholds_passes_when_all_met() -> None:
    """Metrics meeting or exceeding all thresholds must return zero failures."""
    metrics = {
        "recall": 0.70,      # Exact boundary
        "precision": 0.52,
        "f1": 0.62,
        "roc_auc": 0.84,
    }
    failures = check_minimum_thresholds(metrics, DEFAULT_THRESHOLDS)
    assert failures == []


def test_check_minimum_thresholds_rejects_low_recall_and_auc() -> None:
    """Metrics below required thresholds must report specific failure reasons."""
    metrics = {
        "recall": 0.55,      # Below 0.70
        "precision": 0.52,
        "f1": 0.53,        # Below 0.58
        "roc_auc": 0.75,     # Below 0.80
    }
    failures = check_minimum_thresholds(metrics, DEFAULT_THRESHOLDS)
    assert len(failures) == 3
    assert any("recall=" in f for f in failures)
    assert any("f1=" in f for f in failures)
    assert any("roc_auc=" in f for f in failures)