"""CLI entry point to run NASA CMAPSS FD001-FD004 RUL pipelines end-to-end."""

import argparse
import json
from typing import cast

from turbofan_rul.config import CMAPSSSubset, ProjectConfig
from turbofan_rul.data import (
    add_piecewise_rul,
    download_cmapss_subset,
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

ALL_SUBSETS: tuple[CMAPSSSubset, ...] = ("FD001", "FD002", "FD003", "FD004")


def run_pipeline(config: ProjectConfig | None = None) -> dict[str, object]:
    """Execute download, GroupKFold CV, test evaluation, and plot generation for one subset."""
    cfg = config or ProjectConfig()
    raw_dir = download_cmapss_subset(cfg.resolved_raw_dir(), subset=cfg.subset)

    train_raw = load_cmapss_split(raw_dir / f"train_{cfg.subset}.txt")
    train_df = add_piecewise_rul(train_raw, rul_cap=cfg.rul_cap)
    test_raw = load_cmapss_split(raw_dir / f"test_{cfg.subset}.txt")
    y_test_rul = load_test_rul_targets(raw_dir / f"RUL_{cfg.subset}.txt", rul_cap=cfg.rul_cap)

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
        regime_normalizer=train_res.regime_normalizer,
    )

    figures_dir = cfg.resolved_figures_dir()
    prefix = "" if cfg.subset == "FD001" else f"{cfg.subset.lower()}_"
    plot_predicted_vs_actual(
        y_true,
        y_pred,
        f"{cfg.subset} {train_res.best_model_name}",
        figures_dir / f"{prefix}predicted_vs_actual_rul.png",
    )
    plot_engine_degradation_curves(
        train_res.train_featured,
        train_res.oof_predictions[train_res.best_model_name],
        figures_dir / f"{prefix}engine_degradation_curves.png",
    )
    top_features = plot_feature_importance(
        train_res.best_model,
        train_res.feature_cols,
        figures_dir / f"{prefix}sensor_feature_importance.png",
    )

    summary: dict[str, object] = {
        "subset": cfg.subset,
        "regimes": cfg.n_regimes(),
        "train_engines": int(train_df["unit_id"].nunique()),
        "train_cycles": int(len(train_df)),
        "test_engines": int(test_raw["unit_id"].nunique()),
        "informative_sensors": train_res.informative_sensors,
        "best_model": train_res.best_model_name,
        "cv_metrics": [m.to_dict() for m in train_res.cv_metrics],
        "test_metrics": test_metrics.to_dict(),
        "top_features": [{"feature": name, "importance": imp} for name, imp in top_features],
    }

    if cfg.subset == "FD001":
        metrics_path = cfg.resolved_metrics_path()
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """Parse CLI arguments and run one or all CMAPSS subsets."""
    parser = argparse.ArgumentParser(description="NASA CMAPSS Turbofan RUL Pipeline")
    parser.add_argument(
        "--subset",
        choices=["FD001", "FD002", "FD003", "FD004", "ALL"],
        default="FD001",
        help="CMAPSS subset to run (default: FD001).",
    )
    args = parser.parse_args()

    subsets: tuple[CMAPSSSubset, ...] = (
        ALL_SUBSETS if args.subset == "ALL" else (cast(CMAPSSSubset, args.subset),)
    )
    all_summaries: list[dict[str, object]] = []

    for sub in subsets:
        summary = run_pipeline(ProjectConfig(subset=sub))
        all_summaries.append(summary)
        tm: dict[str, object] = summary["test_metrics"]  # type: ignore[assignment]
        print(
            f"[{sub} | regimes={summary['regimes']}] "
            f"Best={summary['best_model']} | "
            f"Test RMSE={tm['rmse']:.2f} | MAE={tm['mae']:.2f} | "
            f"R2={tm['r2']:.3f} | NASA_Score={tm['nasa_score']:.1f}"
        )

    if len(all_summaries) > 1:
        out_path = ProjectConfig().resolved_metrics_path().parent / "metrics_all.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
