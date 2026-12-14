"""Tests for CMAPSS loading and piecewise linear RUL generation."""

from pathlib import Path

import pandas as pd

from turbofan_rul.data import add_piecewise_rul, load_cmapss_split, load_test_rul_targets


def test_add_piecewise_rul_caps_early_cycles(synthetic_cmapss_df: pd.DataFrame) -> None:
    out = add_piecewise_rul(synthetic_cmapss_df, rul_cap=25)
    assert out["rul"].max() == 25
    assert out.groupby("unit_id")["rul"].min().eq(0).all()


def test_load_cmapss_and_rul_targets(synthetic_cmapss_dir: Path) -> None:
    train_df = load_cmapss_split(synthetic_cmapss_dir / "train_FD001.txt")
    test_df = load_cmapss_split(synthetic_cmapss_dir / "test_FD001.txt")
    rul = load_test_rul_targets(synthetic_cmapss_dir / "RUL_FD001.txt", rul_cap=125)

    assert train_df["unit_id"].nunique() == 8
    assert test_df["unit_id"].nunique() == 4
    assert len(rul) == 4
    assert (rul == 10.0).all()
