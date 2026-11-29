from src.training.retrain import evaluate_retrain_trigger


RETRAIN_CFG = {
    "max_data_drift_share": 0.30,
    "max_prediction_drift_score": 0.20,
    "min_labeled_samples": 50,
    "min_real_roc_auc": 0.78,
    "min_real_f1": 0.55,
}


def test_retrain_not_triggered_when_healthy() -> None:
    """Healthy drift and realized metrics must not trigger retraining."""
    metrics = {
        "data_drift_share": 0.16,
        "prediction_drift_score": 0.05,
        "labeled_sample_count": 400,
        "real_roc_auc": 0.83,
        "real_f1": 0.65,
    }
    triggered, reasons = evaluate_retrain_trigger(metrics, RETRAIN_CFG, force=False)
    assert triggered is False
    assert reasons == []


def test_retrain_triggered_on_drift_or_low_realized_auc() -> None:
    """High drift share or degraded realized ROC-AUC must trigger retraining."""
    drifted = {
        "data_drift_share": 0.45,
        "prediction_drift_score": 0.05,
        "labeled_sample_count": 20,
        "real_roc_auc": None,
        "real_f1": None,
    }
    triggered, reasons = evaluate_retrain_trigger(drifted, RETRAIN_CFG, force=False)
    assert triggered is True
    assert any("data_drift_share" in r for r in reasons)

    degraded = {
        "data_drift_share": 0.10,
        "prediction_drift_score": 0.04,
        "labeled_sample_count": 200,
        "real_roc_auc": 0.71,
        "real_f1": 0.62,
    }
    triggered_deg, reasons_deg = evaluate_retrain_trigger(degraded, RETRAIN_CFG, force=False)
    assert triggered_deg is True
    assert any("real_roc_auc" in r for r in reasons_deg)


def test_retrain_forced_always_triggers() -> None:
    """Passing force=True must trigger retraining even with no monitoring history."""
    triggered, reasons = evaluate_retrain_trigger(None, RETRAIN_CFG, force=True)
    assert triggered is True
    assert len(reasons) == 1