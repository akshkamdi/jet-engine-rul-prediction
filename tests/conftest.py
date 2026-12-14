"""Shared pytest fixtures with synthetic CMAPSS-like multi-engine time-series data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from turbofan_rul.data import SENSOR_COLS, SETTING_COLS


@pytest.fixture
def synthetic_cmapss_df() -> pd.DataFrame:
    """Create 12 synthetic engines with degrading and constant sensors."""
    rng = np.random.default_rng(42)
    rows: list[dict[str, float | int]] = []

    for unit_id in range(1, 13):
        total_cycles = int(rng.integers(40, 80))
        for cycle in range(1, total_cycles + 1):
            frac = cycle / total_cycles
            row: dict[str, float | int] = {
                "unit_id": unit_id,
                "cycle": cycle,
                SETTING_COLS[0]: 0.001,
                SETTING_COLS[1]: 0.0002,
                SETTING_COLS[2]: 100.0,
            }
            for idx, col in enumerate(SENSOR_COLS, start=1):
                if idx in {1, 5, 10, 16, 18, 19}:
                    # Constant sensors like in FD001
                    row[col] = 100.0
                else:
                    # Degrading trend + noise
                    row[col] = float(50.0 + idx * 0.5 + 15.0 * frac + rng.normal(0.0, 0.3))
            rows.append(row)

    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_cmapss_dir(tmp_path: Path, synthetic_cmapss_df: pd.DataFrame) -> Path:
    """Write synthetic train, test, and RUL files in CMAPSS whitespace format."""
    train_df = synthetic_cmapss_df[synthetic_cmapss_df["unit_id"] <= 8]
    test_full = synthetic_cmapss_df[synthetic_cmapss_df["unit_id"] > 8].copy()

    # Truncate test engines mid-life and record true remaining cycles
    test_parts: list[pd.DataFrame] = []
    true_ruls: list[int] = []
    for _, group in test_full.groupby("unit_id"):
        max_c = int(group["cycle"].max())
        cutoff = max_c - 10
        test_parts.append(group[group["cycle"] <= cutoff])
        true_ruls.append(10)

    test_df = pd.concat(test_parts, ignore_index=True)

    train_df.to_csv(tmp_path / "train_FD001.txt", sep=" ", header=False, index=False)
    test_df.to_csv(tmp_path / "test_FD001.txt", sep=" ", header=False, index=False)
    pd.Series(true_ruls).to_csv(tmp_path / "RUL_FD001.txt", sep=" ", header=False, index=False)
    return tmp_path
