# Jet Engine Remaining Useful Life (RUL) Prediction (NASA CMAPSS FD001–FD004)

A predictive maintenance project estimating the Remaining Useful Life (in flight cycles) of turbofan jet engines from multivariate sensor readings (`21` sensors + `3` operational settings) across all four NASA CMAPSS subsets (`FD001`–`FD004`).

---

## 1. Problem Statement & Motivation

In aviation and industrial maintenance, replacing a component too early wastes usable hardware, while replacing it too late risks in-flight failure. Estimating **Remaining Useful Life (RUL)** from onboard sensor telemetry enables condition-based maintenance: scheduling part replacement shortly before degradation reaches failure.

Key engineering challenges addressed here:
1. **No time-series data leakage:** Splitting must happen by `unit_id` (engine), never by random rows.
2. **Multi-regime operating conditions (`FD002`, `FD004`):** Engines operate across 6 distinct altitude/Mach/throttle regimes, which shift raw sensor baselines far more than degradation itself.
3. **Early-life flatlining:** Healthy engines show negligible degradation in early flight cycles, so RUL is modeled with standard piecewise linear capping (`RUL_cap = 125` cycles).
4. **Asymmetric failure cost:** Predicting more cycles left than reality (late prediction) is far worse than predicting fewer cycles left (early warning), captured by the **NASA Asymmetric Scoring Function**.

---

## 2. Dataset & Feature Engineering

- **Source:** NASA CMAPSS (`FD001`–`FD004`):
  - `FD001` / `FD003`: `100` train engines, `100` test engines, `1` operating condition.
  - `FD002`: `260` train engines, `259` test engines, `6` operating conditions.
  - `FD004`: `249` train engines, `248` test engines, `6` operating conditions.
- **Sensor Filtering (Train-Only):** Constant/near-constant sensors are dropped dynamically based on training-split variance.
- **Operating-Regime Normalization (`RegimeNormalizer`):** For multi-condition subsets (`FD002`, `FD004`), `KMeans(n_clusters=6)` is fit on `op_setting_1..3` **strictly on the training fold**, and each sensor is z-score normalized within its assigned operating cluster.
- **Causal Rolling Features:** For each engine (`unit_id`) sorted by `cycle`, computed causal rolling mean and rolling standard deviation over windows of `5` and `15` cycles (`min_periods=1`) so no future cycle information leaks backward.

---

## 3. Methodology & Evaluation Metrics

All models (`Ridge`, `RandomForestRegressor`, `LGBMRegressor`) are compared using **5-fold `GroupKFold` cross-validation** grouped by `unit_id`, with fold-isolated normalization.

### Metrics Reported
- **RMSE** & **MAE** (in flight cycles)
- **$R^2$** (explained variance)
- **NASA Asymmetric Score:**
  $$S = \sum_{i} \begin{cases} \exp(-d_i / 13) - 1 & d_i < 0 \text{ (early)} \\ \exp(d_i / 10) - 1 & d_i \ge 0 \text{ (late)} \end{cases}, \quad d_i = \hat{y}_i - y_i$$

---

## 4. Benchmark Results Across All Subsets (`FD001`–`FD004`)

| Subset | Operating Regimes | Best Model | Test RMSE (cycles) | Test MAE (cycles) | Test $R^2$ | NASA Score |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **FD001** | 1 | LightGBM | 17.43 | 12.33 | 0.811 | 554.2 |
| **FD002** | 6 | LightGBM | 15.69 | 11.63 | 0.867 | 1163.4 |
| **FD003** | 1 | LightGBM | 16.13 | 11.53 | 0.830 | 625.4 |
| **FD004** | 6 | LightGBM | 17.11 | 12.08 | 0.842 | 1619.1 |

![FD001 Predicted vs Actual RUL](reports/figures/predicted_vs_actual_rul.png)
![FD001 Engine Degradation Curves](reports/figures/engine_degradation_curves.png)
![FD002 Predicted vs Actual RUL](reports/figures/fd002_predicted_vs_actual_rul.png)

---

## 5. Conclusions & Takeaways

1. **Operating-regime normalization unlocks `FD002` and `FD004`:** Grouping flight conditions with `KMeans` and z-scoring sensors per cluster (fit on train only) removes altitude/throttle shifts, enabling `LightGBM` to reach **$R^2 = 0.867$** on `FD002` and **$R^2 = 0.842$** on `FD004` with the exact same rolling feature pipeline.
2. **Simple causal rolling statistics go a long way:** Without deep learning, 5-cycle and 15-cycle rolling mean/std features achieve **11.5–12.3 cycles MAE** across all four subsets.
3. **Engine-level splitting is non-negotiable:** Splitting by `unit_id` via `GroupKFold` prevents adjacent flight cycles of the same engine from leaking between train and validation.

---

## 6. Project Structure & How to Run

```text
jet-engine-rul-prediction/
├── pyproject.toml
├── src/turbofan_rul/
│   ├── config.py        # Subset configs (FD001-FD004) & hyperparameters
│   ├── data.py          # CMAPSS download, loading, RUL capping
│   ├── features.py      # RegimeNormalizer, variance filter, causal rolling stats
│   ├── metrics.py       # RMSE, MAE, R2, NASA asymmetric score
│   ├── train.py         # 5-fold GroupKFold CV & model comparison
│   ├── evaluate.py      # Test evaluation & degradation plots
│   └── cli.py           # End-to-end runner (--subset FD001..FD004|ALL)
├── tests/               # Pytest unit & integration suite
└── reports/
    ├── metrics.json     # FD001 summary
    ├── metrics_all.json # Full FD001-FD004 benchmark summary
    └── figures/         # Generated diagnostic & degradation plots
```

### Commands

```bash
# Install dependencies (requires uv)
uv sync --dev

# Run FD001 (default) or all 4 subsets (FD001-FD004)
uv run python -m turbofan_rul.cli --subset FD001
uv run python -m turbofan_rul.cli --subset ALL

# Run code quality & test checks
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests --strict
uv run pytest -v --tb=short
```
