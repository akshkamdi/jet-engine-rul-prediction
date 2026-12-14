"""GroupKFold cross-validation and model training for CMAPSS RUL."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from turbofan_rul.config import ProjectConfig
from turbofan_rul.data import SENSOR_COLS
from turbofan_rul.features import add_rolling_features, select_informative_sensors
from turbofan_rul.metrics import RulMetrics, evaluate_rul_predictions


@dataclass
class TrainingResult:
    """Trained models, CV metrics, and out-of-fold predictions."""

    best_model_name: str
    best_model: Any
    informative_sensors: list[str]
    feature_cols: list[str]
    cv_metrics: list[RulMetrics]
    oof_predictions: dict[str, NDArray[np.float64]]
    train_featured: pd.DataFrame


def build_candidate_models(random_state: int) -> dict[str, Any]:
    """Create linear baseline and tree-based regressors."""
    return {
        "Ridge": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1,
        ),
    }


def train_with_group_cv(
    train_df: pd.DataFrame,
    config: ProjectConfig,
) -> TrainingResult:
    """Train candidate models using GroupKFold by unit_id to prevent data leakage."""
    informative_sensors = select_informative_sensors(train_df, SENSOR_COLS)
    train_featured, feature_cols = add_rolling_features(
        train_df,
        informative_sensors,
        windows=config.rolling_windows,
    )

    X = train_featured[feature_cols]
    y: NDArray[np.float64] = train_featured["rul"].to_numpy(dtype=np.float64)
    groups: NDArray[np.int_] = train_featured["unit_id"].to_numpy(dtype=int)

    gkf = GroupKFold(n_splits=config.cv_folds)
    candidates = build_candidate_models(config.random_state)

    cv_metrics: list[RulMetrics] = []
    oof_predictions: dict[str, NDArray[np.float64]] = {}
    fitted_models: dict[str, Any] = {}

    for name, estimator in candidates.items():
        oof_pred = np.zeros(len(X), dtype=np.float64)
        for train_idx, val_idx in gkf.split(X, y, groups):
            fold_model = build_candidate_models(config.random_state)[name]
            fold_model.fit(X.iloc[train_idx], y[train_idx])
            preds = np.asarray(fold_model.predict(X.iloc[val_idx]), dtype=np.float64)
            oof_pred[val_idx] = np.clip(preds, 0.0, float(config.rul_cap))

        oof_predictions[name] = oof_pred
        cv_metrics.append(evaluate_rul_predictions(name, y, oof_pred))

        estimator.fit(X, y)
        fitted_models[name] = estimator

    best_cv = min(cv_metrics, key=lambda m: m.rmse)
    return TrainingResult(
        best_model_name=best_cv.model_name,
        best_model=fitted_models[best_cv.model_name],
        informative_sensors=informative_sensors,
        feature_cols=feature_cols,
        cv_metrics=cv_metrics,
        oof_predictions=oof_predictions,
        train_featured=train_featured,
    )
