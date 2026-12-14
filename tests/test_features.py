"""Tests for sensor variance filtering and causal rolling features."""

import pandas as pd

from turbofan_rul.data import SENSOR_COLS
from turbofan_rul.features import (
    RegimeNormalizer,
    add_rolling_features,
    select_informative_sensors,
)


def test_select_informative_sensors_drops_constant_columns(
    synthetic_cmapss_df: pd.DataFrame,
) -> None:
    informative = select_informative_sensors(synthetic_cmapss_df, SENSOR_COLS)
    for const_idx in (1, 5, 10, 16, 18, 19):
        assert f"sensor_{const_idx}" not in informative
    assert "sensor_2" in informative


def test_rolling_features_are_causal_per_engine(
    synthetic_cmapss_df: pd.DataFrame,
) -> None:
    informative = ["sensor_2", "sensor_3"]
    featured, cols = add_rolling_features(synthetic_cmapss_df, informative, windows=(5,))

    assert "sensor_2_roll_mean_5" in cols
    assert "sensor_2_roll_std_5" in cols
    assert not featured[cols].isna().any().any()

    # Modifying future cycles of engine 1 must not change cycle 1's rolling mean
    modified = synthetic_cmapss_df.copy()
    mask_future = (modified["unit_id"] == 1) & (modified["cycle"] > 1)
    modified.loc[mask_future, "sensor_2"] = 9999.0
    featured_mod, _ = add_rolling_features(modified, informative, windows=(5,))

    val_orig = float(
        featured.loc[
            (featured["unit_id"] == 1) & (featured["cycle"] == 1), "sensor_2_roll_mean_5"
        ].iloc[0]
    )
    val_mod = float(
        featured_mod.loc[
            (featured_mod["unit_id"] == 1) & (featured_mod["cycle"] == 1),
            "sensor_2_roll_mean_5",
        ].iloc[0]
    )
    assert val_orig == val_mod


def test_regime_normalizer_centers_each_operating_cluster() -> None:
    df = pd.DataFrame(
        {
            "op_setting_1": [0.0, 0.0, 20.0, 20.0],
            "op_setting_2": [0.0, 0.0, 0.8, 0.8],
            "op_setting_3": [100.0, 100.0, 60.0, 60.0],
            "sensor_2": [10.0, 12.0, 100.0, 102.0],
        }
    )
    norm = RegimeNormalizer(["sensor_2"], n_regimes=2, random_state=42).fit(df)
    transformed = norm.transform(df)

    # Within each regime, [10, 12] and [100, 102] normalize symmetrically to [-1, +1]
    assert abs(float(transformed["sensor_2"].iloc[0]) + 1.0) < 1e-6
    assert abs(float(transformed["sensor_2"].iloc[1]) - 1.0) < 1e-6
    assert abs(float(transformed["sensor_2"].iloc[2]) + 1.0) < 1e-6
    assert abs(float(transformed["sensor_2"].iloc[3]) - 1.0) < 1e-6
