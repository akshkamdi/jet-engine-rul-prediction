"""Configuration dataclasses for the NASA CMAPSS RUL pipeline."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    """Paths and hyperparameters for CMAPSS FD001 training and evaluation."""

    root_dir: Path = Path(".")
    raw_dir: Path = Path("data/raw")
    figures_dir: Path = Path("reports/figures")
    metrics_path: Path = Path("reports/metrics.json")
    rul_cap: int = 125
    rolling_windows: tuple[int, ...] = (5, 15)
    cv_folds: int = 5
    random_state: int = 42

    def resolved_raw_dir(self) -> Path:
        return self.root_dir / self.raw_dir

    def resolved_figures_dir(self) -> Path:
        return self.root_dir / self.figures_dir

    def resolved_metrics_path(self) -> Path:
        return self.root_dir / self.metrics_path
