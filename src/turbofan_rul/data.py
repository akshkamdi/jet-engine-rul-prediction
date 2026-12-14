"""NASA CMAPSS FD001 dataset download, loading, and piecewise RUL target generation."""

import urllib.request
from pathlib import Path

import pandas as pd

CMAPSS_BASE_URL = (
    "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData"
)

INDEX_COLS = ["unit_id", "cycle"]
SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

FD001_FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")


def download_cmapss_fd001(raw_dir: Path, base_url: str = CMAPSS_BASE_URL) -> Path:
    """Download train_FD001.txt, test_FD001.txt, and RUL_FD001.txt if missing."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for filename in FD001_FILES:
        dest = raw_dir / filename
        if dest.exists() and dest.stat().st_size > 0:
            continue
        urllib.request.urlretrieve(f"{base_url}/{filename}", dest)
    return raw_dir


def load_cmapss_split(file_path: Path) -> pd.DataFrame:
    """Load a space-delimited CMAPSS train or test file into a typed DataFrame."""
    if not file_path.exists():
        raise FileNotFoundError(f"CMAPSS file not found: {file_path}")

    df = pd.read_csv(file_path, sep=r"\s+", header=None, names=ALL_COLS)
    df["unit_id"] = df["unit_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)


def add_piecewise_rul(df: pd.DataFrame, rul_cap: int = 125) -> pd.DataFrame:
    """Compute Remaining Useful Life per engine and cap early-life cycles."""
    out = df.copy()
    max_cycle = out.groupby("unit_id")["cycle"].transform("max")
    out["rul"] = (max_cycle - out["cycle"]).clip(upper=rul_cap)
    return out


def load_test_rul_targets(rul_path: Path, rul_cap: int = 125) -> pd.Series:
    """Load ground-truth RUL values for the final cycle of each test engine."""
    if not rul_path.exists():
        raise FileNotFoundError(f"RUL target file not found: {rul_path}")

    rul = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["rul"])["rul"]
    return rul.astype(float).clip(upper=rul_cap)
