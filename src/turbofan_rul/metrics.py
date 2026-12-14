"""Evaluation metrics including the NASA asymmetric RUL scoring function."""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


@dataclass(frozen=True)
class RulMetrics:
    """Regression and asymmetric maintenance metrics for RUL prediction."""

    model_name: str
    rmse: float
    mae: float
    r2: float
    nasa_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def nasa_asymmetric_score(
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
) -> float:
    """Compute the NASA CMAPSS asymmetric score (penalizes late predictions harder).

    d = y_pred - y_true
    For d < 0 (early prediction): exp(-d / 13) - 1
    For d >= 0 (late prediction): exp(d / 10) - 1
    """
    diff = y_pred - y_true
    # Clip exponent to avoid overflow on extreme outliers while preserving ordering
    early = np.exp(np.clip(-diff[diff < 0] / 13.0, -50.0, 50.0)) - 1.0
    late = np.exp(np.clip(diff[diff >= 0] / 10.0, -50.0, 50.0)) - 1.0
    return float(np.sum(early) + np.sum(late))


def evaluate_rul_predictions(
    model_name: str,
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
) -> RulMetrics:
    """Compute RMSE, MAE, R2, and NASA asymmetric score."""
    return RulMetrics(
        model_name=model_name,
        rmse=float(root_mean_squared_error(y_true, y_pred)),
        mae=float(mean_absolute_error(y_true, y_pred)),
        r2=float(r2_score(y_true, y_pred)),
        nasa_score=nasa_asymmetric_score(y_true, y_pred),
    )
