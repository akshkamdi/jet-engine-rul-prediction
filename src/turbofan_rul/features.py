"""Causal per-engine rolling sensor feature engineering."""

import pandas as pd


def select_informative_sensors(
    train_df: pd.DataFrame,
    sensor_cols: list[str],
    variance_threshold: float = 1e-6,
) -> list[str]:
    """Identify non-constant sensors using training data only to prevent leakage."""
    variances = train_df[sensor_cols].var()
    return [col for col in sensor_cols if float(variances[col]) > variance_threshold]


def add_rolling_features(
    df: pd.DataFrame,
    sensor_cols: list[str],
    windows: tuple[int, ...] = (5, 15),
) -> tuple[pd.DataFrame, list[str]]:
    """Add causal per-engine rolling mean and std features without future leakage."""
    out = df.sort_values(["unit_id", "cycle"]).copy()
    feature_cols: list[str] = ["cycle", *sensor_cols]
    new_cols: dict[str, pd.Series] = {}

    grouped = out.groupby("unit_id", sort=False)
    for window in windows:
        for col in sensor_cols:
            mean_name = f"{col}_roll_mean_{window}"
            std_name = f"{col}_roll_std_{window}"
            new_cols[mean_name] = grouped[col].transform(
                lambda s, w=window: s.rolling(window=w, min_periods=1).mean()
            )
            new_cols[std_name] = (
                grouped[col]
                .transform(lambda s, w=window: s.rolling(window=w, min_periods=1).std())
                .fillna(0.0)
            )
            feature_cols.extend([mean_name, std_name])

    out = pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)
    return out, feature_cols
