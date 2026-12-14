"""Integration tests for GroupKFold RUL training, test evaluation, and plots."""

from pathlib import Path

from turbofan_rul.config import ProjectConfig
from turbofan_rul.data import add_piecewise_rul, load_cmapss_split, load_test_rul_targets
from turbofan_rul.evaluate import (
    evaluate_on_test_set,
    plot_engine_degradation_curves,
    plot_feature_importance,
    plot_predicted_vs_actual,
)
from turbofan_rul.train import train_with_group_cv


def test_end_to_end_group_cv_and_plots(tmp_path: Path, synthetic_cmapss_dir: Path) -> None:
    train_raw = load_cmapss_split(synthetic_cmapss_dir / "train_FD001.txt")
    train_df = add_piecewise_rul(train_raw, rul_cap=60)
    test_raw = load_cmapss_split(synthetic_cmapss_dir / "test_FD001.txt")
    y_test = load_test_rul_targets(synthetic_cmapss_dir / "RUL_FD001.txt", rul_cap=60)

    cfg = ProjectConfig(
        root_dir=tmp_path,
        rul_cap=60,
        rolling_windows=(5,),
        cv_folds=4,
        random_state=42,
    )

    train_res = train_with_group_cv(train_df, cfg)
    assert train_res.best_model_name in {"Ridge", "RandomForest", "LightGBM"}
    assert len(train_res.cv_metrics) == 3

    test_metrics, y_true, y_pred = evaluate_on_test_set(
        model=train_res.best_model,
        model_name=train_res.best_model_name,
        test_df=test_raw,
        y_test_rul=y_test,
        informative_sensors=train_res.informative_sensors,
        feature_cols=train_res.feature_cols,
        rolling_windows=cfg.rolling_windows,
        rul_cap=cfg.rul_cap,
    )
    assert test_metrics.rmse >= 0.0

    figs = tmp_path / "figures"
    plot_predicted_vs_actual(y_true, y_pred, train_res.best_model_name, figs / "pred.png")
    plot_engine_degradation_curves(
        train_res.train_featured,
        train_res.oof_predictions[train_res.best_model_name],
        figs / "curves.png",
    )
    plot_feature_importance(train_res.best_model, train_res.feature_cols, figs / "imp.png")

    assert (figs / "pred.png").exists()
    assert (figs / "curves.png").exists()
