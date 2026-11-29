import numpy as np
import pytest

from src.features.selection import CorrelationFilter, build_feature_selector


def test_correlation_filter_drops_collinear_feature() -> None:
    """CorrelationFilter must drop one column from a perfectly correlated pair."""
    rng = np.random.default_rng(42)
    x1 = rng.normal(size=100)
    x2 = x1 * 2.0 + 1.0  # Perfect linear correlation (+1.0) with x1
    x3 = rng.normal(size=100)  # Independent feature

    X = np.column_stack([x1, x2, x3])

    corr_filter = CorrelationFilter(threshold=0.85)
    X_out = corr_filter.fit_transform(X)

    assert X_out.shape == (100, 2)
    assert corr_filter.get_support().tolist() == [True, False, True]


def test_correlation_filter_handles_constant_column() -> None:
    """Zero-variance columns must not cause NaN crashes during correlation calculation."""
    rng = np.random.default_rng(42)
    X = np.column_stack([rng.normal(size=50), np.ones(50), rng.normal(size=50)])

    corr_filter = CorrelationFilter(threshold=0.85)
    X_out = corr_filter.fit_transform(X)

    assert X_out.shape == (50, 3)
    assert not np.isnan(X_out).any()


@pytest.mark.parametrize("method", ["correlation", "rfe", "tree_importance"])
def test_build_feature_selector_reduces_features(method: str) -> None:
    """All 3 selector methods must fit, transform, and expose a boolean support mask."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 10))
    # Make column 0 strongly predictive of y
    y = (X[:, 0] > 0).astype(int)

    selector = build_feature_selector(
        method=method,
        random_state=42,
        corr_threshold=0.85,
        rfe_n_features=5,
        tree_threshold="median",
    )
    X_transformed = selector.fit_transform(X, y)
    mask = selector.get_support()

    assert X_transformed.shape[0] == 80
    assert X_transformed.shape[1] == int(mask.sum())
    assert 1 <= X_transformed.shape[1] <= 10


def test_build_feature_selector_rejects_unknown_method() -> None:
    """Passing an unknown selector name must raise ValueError."""
    with pytest.raises(ValueError, match="Unknown feature selection method"):
        build_feature_selector(method="invalid_method")