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
from turbofan_rul.features import (
    RegimeNormalizer,
    add_rolling_features,
    select_informative_sensors,
)
from turbofan_rul.metrics import RulMetrics, evaluate_rul_predictions


@dataclass
class TrainingResult:
    """Trained models, CV metrics, and out-of-fold predictions."""

    best_model_name: str
    best_model: Any
    informative_sensors: list[str]
    regime_normalizer: RegimeNormalizer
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
            n_estimators=100,
            max_depth=10,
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
    """Train candidate models using GroupKFold by unit_id with fold-isolated normalization."""
    informative_sensors = select_informative_sensors(train_df, SENSOR_COLS)
    n_regimes = config.n_regimes()

    gkf = GroupKFold(n_splits=config.cv_folds)
    groups: NDArray[np.int_] = train_df["unit_id"].to_numpy(dtype=int)
    y_all: NDArray[np.float64] = train_df["rul"].to_numpy(dtype=np.float64)

    candidate_names = list(build_candidate_models(config.random_state).keys())
    oof_predictions: dict[str, NDArray[np.float64]] = {
        name: np.zeros(len(train_df), dtype=np.float64) for name in candidate_names
    }

    for train_idx, val_idx in gkf.split(train_df, y_all, groups):
        fold_norm = RegimeNormalizer(
            informative_sensors,
            n_regimes=n_regimes,
            random_state=config.random_state,
        ).fit(train_df.iloc[train_idx])

        tr_norm = fold_norm.transform(train_df.iloc[train_idx])
        val_norm = fold_norm.transform(train_df.iloc[val_idx])

        tr_feat, feat_cols = add_rolling_features(
            tr_norm, informative_sensors, windows=config.rolling_windows
        )
        val_feat, _ = add_rolling_features(
            val_norm, informative_sensors, windows=config.rolling_windows
        )

        X_tr = tr_feat[feat_cols]
        y_tr = tr_feat["rul"].to_numpy(dtype=np.float64)
        X_val = val_feat[feat_cols]

        fold_models = build_candidate_models(config.random_state)
        for name, model in fold_models.items():
            model.fit(X_tr, y_tr)
            preds = np.asarray(model.predict(X_val), dtype=np.float64)
            oof_predictions[name][val_idx] = np.clip(preds, 0.0, float(config.rul_cap))

    cv_metrics = [
        evaluate_rul_predictions(name, y_all, oof_predictions[name]) for name in candidate_names
    ]

    full_normalizer = RegimeNormalizer(
        informative_sensors,
        n_regimes=n_regimes,
        random_state=config.random_state,
    ).fit(train_df)
    train_norm = full_normalizer.transform(train_df)
    train_featured, feature_cols = add_rolling_features(
        train_norm, informative_sensors, windows=config.rolling_windows
    )

    X_full = train_featured[feature_cols]
    y_full = train_featured["rul"].to_numpy(dtype=np.float64)

    fitted_models: dict[str, Any] = {}
    for name, model in build_candidate_models(config.random_state).items():
        model.fit(X_full, y_full)
        fitted_models[name] = model

    best_cv = min(cv_metrics, key=lambda m: m.rmse)
    return TrainingResult(
        best_model_name=best_cv.model_name,
        best_model=fitted_models[best_cv.model_name],
        informative_sensors=informative_sensors,
        regime_normalizer=full_normalizer,
        feature_cols=feature_cols,
        cv_metrics=cv_metrics,
        oof_predictions=oof_predictions,
        train_featured=train_featured,
    )
