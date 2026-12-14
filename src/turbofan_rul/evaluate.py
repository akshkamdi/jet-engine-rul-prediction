"""Test-set evaluation and diagnostic visualizations for CMAPSS RUL."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from turbofan_rul.features import RegimeNormalizer, add_rolling_features
from turbofan_rul.metrics import RulMetrics, evaluate_rul_predictions


def evaluate_on_test_set(
    model: Any,
    model_name: str,
    test_df: pd.DataFrame,
    y_test_rul: pd.Series,
    informative_sensors: list[str],
    feature_cols: list[str],
    rolling_windows: tuple[int, ...],
    rul_cap: int,
    regime_normalizer: RegimeNormalizer | None = None,
) -> tuple[RulMetrics, NDArray[np.float64], NDArray[np.float64]]:
    """Predict RUL at the last observed cycle of each test engine."""
    test_input = regime_normalizer.transform(test_df) if regime_normalizer is not None else test_df
    test_featured, _ = add_rolling_features(
        test_input,
        informative_sensors,
        windows=rolling_windows,
    )
    last_cycles = test_featured.groupby("unit_id", sort=True).tail(1)
    y_true = y_test_rul.to_numpy(dtype=np.float64)
    raw_pred = np.asarray(model.predict(last_cycles[feature_cols]), dtype=np.float64)
    y_pred = np.clip(raw_pred, 0.0, float(rul_cap))

    metrics = evaluate_rul_predictions(model_name, y_true, y_pred)
    return metrics, y_true, y_pred


def plot_predicted_vs_actual(
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
    model_name: str,
    output_path: Path,
) -> Path:
    """Save scatter plot of predicted vs. true RUL and residual histogram."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(y_true, y_pred, alpha=0.7, edgecolors="k", linewidth=0.5)
    lims = [0.0, max(float(np.max(y_true)), float(np.max(y_pred))) + 5.0]
    axes[0].plot(lims, lims, "r--", label="Ideal (y = x)")
    axes[0].set_title(f"{model_name}: Predicted vs. Actual RUL (Test Engines)")
    axes[0].set_xlabel("Actual RUL (cycles)")
    axes[0].set_ylabel("Predicted RUL (cycles)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    residuals = y_pred - y_true
    axes[1].hist(residuals, bins=20, edgecolor="black", alpha=0.75)
    axes[1].axvline(0.0, color="r", linestyle="--", label="Zero error")
    axes[1].set_title("Prediction Error Distribution (Pred - Actual)")
    axes[1].set_xlabel("Error (cycles; positive = late prediction)")
    axes[1].set_ylabel("Engine Count")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_engine_degradation_curves(
    train_featured: pd.DataFrame,
    oof_pred: NDArray[np.float64],
    output_path: Path,
    unit_ids: tuple[int, ...] = (1, 17, 42, 88),
) -> Path:
    """Save out-of-fold predicted vs. true RUL trajectories for sample engines."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    available = set(train_featured["unit_id"].unique())
    selected = [uid for uid in unit_ids if uid in available]
    if not selected:
        selected = sorted(available)[:4]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    flat_axes = axes.ravel()

    df_plot = train_featured[["unit_id", "cycle", "rul"]].copy()
    df_plot["pred_rul"] = oof_pred

    for idx, ax in enumerate(flat_axes):
        if idx >= len(selected):
            ax.set_visible(False)
            continue
        uid = selected[idx]
        sub = df_plot[df_plot["unit_id"] == uid]
        ax.plot(sub["cycle"], sub["rul"], label="Actual RUL", linewidth=2)
        ax.plot(sub["cycle"], sub["pred_rul"], label="OOF Predicted RUL", alpha=0.85)
        ax.set_title(f"Engine Unit {uid}")
        ax.set_xlabel("Flight Cycle")
        ax.set_ylabel("RUL (cycles)")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_feature_importance(
    model: Any,
    feature_cols: list[str],
    output_path: Path,
    top_n: int = 15,
) -> list[tuple[str, float]]:
    """Save top sensor/rolling feature importances for tree-based models."""
    if not hasattr(model, "feature_importances_"):
        return []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    importances = np.asarray(model.feature_importances_, dtype=np.float64)
    ranked = sorted(
        zip(feature_cols, importances, strict=True),
        key=lambda pair: pair[1],
        reverse=True,
    )[:top_n]

    names = [name for name, _ in reversed(ranked)]
    vals = [val for _, val in reversed(ranked)]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(names, vals)
    ax.set_title(f"Top {len(ranked)} Sensor Features by Importance")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return [(name, float(val)) for name, val in ranked]
