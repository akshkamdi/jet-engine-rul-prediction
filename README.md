# Jet Engine Remaining Useful Life (RUL) Prediction (NASA CMAPSS FD001)

A predictive maintenance project estimating the Remaining Useful Life (in flight cycles) of turbofan jet engines from multivariate sensor readings (`21` sensors + `3` operational settings) using NASA's CMAPSS `FD001` dataset.

---

## 1. Problem Statement & Motivation

In aviation and industrial maintenance, replacing a component too early wastes usable hardware, while replacing it too late risks in-flight failure. Estimating **Remaining Useful Life (RUL)** from onboard sensor telemetry enables condition-based maintenance: scheduling part replacement shortly before degradation reaches failure.

Key engineering challenges addressed here:
1. **No time-series data leakage:** Splitting must happen by `unit_id` (engine), never by random rows.
2. **Early-life flatlining:** Healthy engines show negligible degradation in early flight cycles, so RUL is modeled with standard piecewise linear capping (`RUL_cap = 125` cycles).
3. **Asymmetric failure cost:** Predicting more cycles left than reality (late prediction) is far worse than predicting fewer cycles left (early warning), which is captured by the **NASA Asymmetric Scoring Function**.

---

## 2. Dataset & Feature Engineering

- **Source:** NASA CMAPSS `FD001` (`100` run-to-failure training engines, `20,631` total cycles; `100` truncated test engines with ground-truth `RUL_FD001.txt`).
- **Sensor Filtering (Train-Only):** Out of `21` sensors, `6` constant/near-constant sensors (`sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`) were dropped dynamically based on training-split variance, leaving **15 informative sensors**.
- **Causal Rolling Features:** For each engine (`unit_id`) sorted by `cycle`, computed causal rolling mean and rolling standard deviation over windows of `5` and `15` cycles (`min_periods=1`) so no future cycle information leaks backward.

---

## 3. Methodology & Evaluation Metrics

All models were compared using **5-fold `GroupKFold` cross-validation** grouped by `unit_id` (ensuring all cycles of a validation engine remain unseen during training):

1. **Ridge** (`StandardScaler` + `Ridge(alpha=10.0)`): Linear baseline.
2. **RandomForestRegressor** (`n_estimators=200`, `max_depth=12`): Bagging tree baseline.
3. **LGBMRegressor** (`n_estimators=300`, `learning_rate=0.05`): Gradient boosted trees.

### Metrics Reported
- **RMSE** & **MAE** (in flight cycles)
- **$R^2$** (explained variance)
- **NASA Asymmetric Score:**
  $$S = \sum_{i} \begin{cases} \exp(-d_i / 13) - 1 & d_i < 0 \text{ (early)} \\ \exp(d_i / 10) - 1 & d_i \ge 0 \text{ (late)} \end{cases}, \quad d_i = \hat{y}_i - y_i$$

---

## 4. Results

### 5-Fold GroupKFold CV (`100` Training Engines, `20,631` Cycles)

| Model | RMSE (cycles) | MAE (cycles) | $R^2$ |
| :--- | :---: | :---: | :---: |
| Ridge (Linear Baseline) | 18.04 | 13.73 | 0.813 |
| RandomForest | 16.65 | 11.18 | 0.840 |
| **LightGBM** (Selected) | **16.59** | **11.16** | **0.842** |

### Held-Out Test Set (`FD001`, `100` Engines at Final Observed Cycle)

| Model | RMSE (cycles) | MAE (cycles) | $R^2$ | NASA Score |
| :--- | :---: | :---: | :---: | :---: |
| **LightGBM** | **16.84** | **12.27** | **0.823** | **479.0** |

### Top Informative Features
1. `cycle` (flight cycle count)
2. `sensor_14_roll_mean_15` (15-cycle rolling mean of corrected core speed)
3. `sensor_9_roll_mean_15` (15-cycle rolling mean of physical core speed)
4. `sensor_6_roll_std_15` (15-cycle rolling variability)
5. `sensor_14_roll_mean_5` (5-cycle rolling mean)

![Predicted vs Actual RUL](reports/figures/predicted_vs_actual_rul.png)
![Engine Degradation Curves](reports/figures/engine_degradation_curves.png)
![Sensor Feature Importance](reports/figures/sensor_feature_importance.png)

---

## 5. Conclusions & Takeaways

1. **Simple causal rolling statistics go a long way:** Without deep learning, adding 5-cycle and 15-cycle rolling mean/std features on top of `LightGBM` reduces test error to **12.27 cycles MAE** (`R² = 0.823`) across 100 unseen engines.
2. **Engine-level splitting is non-negotiable:** Splitting by `unit_id` via `GroupKFold` prevents adjacent flight cycles of the same engine from leaking between train and validation, keeping CV RMSE (`16.59`) closely aligned with held-out test RMSE (`16.84`).
3. **Rolling smoothed sensors dominate raw snapshots:** 15-cycle rolling averages (`sensor_14_roll_mean_15`, `sensor_9_roll_mean_15`) outrank raw single-cycle readings because they filter out flight-to-flight sensor noise.
4. **Next steps:** Extend the same pipeline to multi-operating-condition subsets (`FD002` and `FD004`) by normalizing sensor readings within operating-regime clusters.

---

## 6. Project Structure & How to Run

```text
jet-engine-rul-prediction/
├── pyproject.toml
├── src/turbofan_rul/
│   ├── config.py        # Paths and hyperparameters
│   ├── data.py          # CMAPSS FD001 download, loading, RUL capping
│   ├── features.py      # Variance filtering & causal rolling features
│   ├── metrics.py       # RMSE, MAE, R2, NASA asymmetric score
│   ├── train.py         # 5-fold GroupKFold CV & model comparison
│   ├── evaluate.py      # FD001 test evaluation & degradation plots
│   └── cli.py           # End-to-end runner
├── tests/               # Pytest unit & integration suite
└── reports/
    ├── metrics.json     # Reproducible CV/test metrics & feature rankings
    └── figures/         # Generated diagnostic & degradation plots
```

### Commands

```bash
# Install dependencies (requires uv)
uv sync --dev

# Run the full pipeline (downloads FD001, trains, evaluates, generates plots)
uv run python -m turbofan_rul.cli

# Run code quality & test checks
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests --strict
uv run pytest -v --tb=short
```
