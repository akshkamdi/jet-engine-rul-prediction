"""Tests for NASA asymmetric scoring and regression metrics."""

import numpy as np

from turbofan_rul.metrics import evaluate_rul_predictions, nasa_asymmetric_score


def test_nasa_score_penalizes_late_predictions_more_than_early() -> None:
    y_true = np.array([50.0])
    early_pred = np.array([40.0])  # d = -10 (early warning)
    late_pred = np.array([60.0])  # d = +10 (late / dangerous)

    early_score = nasa_asymmetric_score(y_true, early_pred)
    late_score = nasa_asymmetric_score(y_true, late_pred)

    assert early_score < late_score
    assert nasa_asymmetric_score(y_true, y_true) == 0.0


def test_evaluate_rul_predictions_perfect_fit() -> None:
    y_true = np.array([10.0, 25.0, 50.0])
    metrics = evaluate_rul_predictions("Ideal", y_true, y_true)

    assert metrics.rmse == 0.0
    assert metrics.mae == 0.0
    assert metrics.r2 == 1.0
    assert metrics.nasa_score == 0.0
