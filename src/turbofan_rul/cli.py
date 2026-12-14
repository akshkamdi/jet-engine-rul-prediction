"""CLI entry point to run the NASA CMAPSS FD001 RUL pipeline end-to-end."""

import json

from turbofan_rul.config import ProjectConfig
from turbofan_rul.data import (
    add_piecewise_rul,
    download_cmapss_fd001,
    load_cmapss_split,
    load_test_rul_targets,
)
from turbofan_rul.evaluate import (
    evaluate_on_test_set,
    plot_engine_degradation_curves,
    plot_feature_importance,
    plot_predicted_vs_actual,
)
from turbofan_rul.train import train_with_group_cv


def run_pipeline(config: ProjectConfig | None = None) -> dict[str, object]:
    """Execute download, GroupKFold CV, test evaluation, and plot generation."""
    cfg = config or ProjectConfig()
    raw_dir = download_cmapss_fd001(cfg.resolved_raw_dir())

    train_raw = load_cmapss_split(raw_dir / "train_FD001.txt")
    train_df = add_piecewise_rul(train_raw, rul_cap=cfg.rul_cap)
    test_raw = load_cmapss_split(raw_dir / "test_FD001.txt")
    y_test_rul = load_test_rul_targets(raw_dir / "RUL_FD001.txt", rul_cap=cfg.rul_cap)

    train_res = train_with_group_cv(train_df, cfg)

    test_metrics, y_true, y_pred = evaluate_on_test_set(
        model=train_res.best_model,
        model_name=train_res.best_model_name,
        test_df=test_raw,
        y_test_rul=y_test_rul,
        informative_sensors=train_res.informative_sensors,
        feature_cols=train_res.feature_cols,
        rolling_windows=cfg.rolling_windows,
        rul_cap=cfg.rul_cap,
    )

    figures_dir = cfg.resolved_figures_dir()
    plot_predicted_vs_actual(
        y_true,
        y_pred,
        train_res.best_model_name,
        figures_dir / "predicted_vs_actual_rul.png",
    )
    plot_engine_degradation_curves(
        train_res.train_featured,
        train_res.oof_predictions[train_res.best_model_name],
        figures_dir / "engine_degradation_curves.png",
    )
    top_features = plot_feature_importance(
        train_res.best_model,
        train_res.feature_cols,
        figures_dir / "sensor_feature_importance.png",
    )

    summary: dict[str, object] = {
        "train_engines": int(train_df["unit_id"].nunique()),
        "train_cycles": int(len(train_df)),
        "test_engines": int(test_raw["unit_id"].nunique()),
        "informative_sensors": train_res.informative_sensors,
        "best_model": train_res.best_model_name,
        "cv_metrics": [m.to_dict() for m in train_res.cv_metrics],
        "test_metrics": test_metrics.to_dict(),
        "top_features": [{"feature": name, "importance": imp} for name, imp in top_features],
    }

    metrics_path = cfg.resolved_metrics_path()
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """Print a concise summary of CV and FD001 test metrics."""
    summary = run_pipeline()
    print(
        f"Train engines: {summary['train_engines']} ({summary['train_cycles']} cycles) | "
        f"Test engines: {summary['test_engines']}"
    )
    print(f"Best model: {summary['best_model']}")
    print("\n5-Fold GroupKFold CV Results:")
    for m in summary["cv_metrics"]:  # type: ignore[attr-defined]
        print(
            f"  {m['model_name']:14s} | RMSE={m['rmse']:.2f} | MAE={m['mae']:.2f} | "
            f"R2={m['r2']:.3f} | NASA_Score={m['nasa_score']:.1f}"
        )
    tm: dict[str, object] = summary["test_metrics"]  # type: ignore[assignment]
    print(
        f"\nTest FD001 ({tm['model_name']}): RMSE={tm['rmse']:.2f} | MAE={tm['mae']:.2f} | "
        f"R2={tm['r2']:.3f} | NASA_Score={tm['nasa_score']:.1f}"
    )


if __name__ == "__main__":
    main()
