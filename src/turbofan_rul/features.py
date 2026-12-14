"""Operating-regime normalization and causal per-engine rolling sensor features."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.cluster import KMeans

from turbofan_rul.data import SETTING_COLS


class RegimeNormalizer:
    """Z-score normalize sensors within operating-condition clusters (fit on train only)."""

    def __init__(
        self,
        sensor_cols: list[str],
        n_regimes: int = 1,
        random_state: int = 42,
    ) -> None:
        self.sensor_cols = list(sensor_cols)
        self.n_regimes = n_regimes
        self.random_state = random_state
        self._kmeans: KMeans | None = None
        self._means: dict[int, NDArray[np.float64]] = {}
        self._stds: dict[int, NDArray[np.float64]] = {}

    def _assign_regimes(self, df: pd.DataFrame, fit: bool) -> NDArray[np.int_]:
        if self.n_regimes <= 1:
            return np.zeros(len(df), dtype=int)
        settings = df[SETTING_COLS].to_numpy(dtype=np.float64)
        if fit:
            self._kmeans = KMeans(
                n_clusters=self.n_regimes,
                n_init=10,
                random_state=self.random_state,
            )
            return np.asarray(self._kmeans.fit_predict(settings), dtype=int)
        if self._kmeans is None:
            raise RuntimeError("RegimeNormalizer must be fit before calling transform.")
        return np.asarray(self._kmeans.predict(settings), dtype=int)

    def fit(self, train_df: pd.DataFrame) -> "RegimeNormalizer":
        """Learn operating-regime clusters and per-regime sensor mean/std on training data."""
        regimes = self._assign_regimes(train_df, fit=True)
        values = train_df[self.sensor_cols].to_numpy(dtype=np.float64)
        global_mean = np.mean(values, axis=0)
        global_std = np.maximum(np.std(values, axis=0), 1e-6)

        self._means.clear()
        self._stds.clear()
        for regime_id in range(max(self.n_regimes, 1)):
            mask = regimes == regime_id
            if np.any(mask):
                self._means[regime_id] = np.mean(values[mask], axis=0)
                self._stds[regime_id] = np.maximum(np.std(values[mask], axis=0), 1e-6)
            else:
                self._means[regime_id] = global_mean
                self._stds[regime_id] = global_std
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply learned per-regime z-score normalization without mutating input."""
        if not self._means:
            raise RuntimeError("RegimeNormalizer must be fit before calling transform.")
        out = df.copy()
        regimes = self._assign_regimes(out, fit=False)
        values = out[self.sensor_cols].to_numpy(dtype=np.float64)
        normalized = np.empty_like(values)

        for regime_id in np.unique(regimes):
            mask = regimes == int(regime_id)
            normalized[mask] = (values[mask] - self._means[int(regime_id)]) / self._stds[
                int(regime_id)
            ]

        out[self.sensor_cols] = normalized
        return out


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
