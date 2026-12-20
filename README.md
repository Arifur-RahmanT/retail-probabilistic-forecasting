# Retail Probabilistic Demand Forecasting

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://retail-probabilistic-forecasting-favorita.streamlit.app/)

[![CI](https://github.com/<YOUR_GITHUB_USERNAME>/retail-probabilistic-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/<YOUR_GITHUB_USERNAME>/retail-probabilistic-forecasting/actions/workflows/ci.yml)

**Live Dashboard:** [retail-probabilistic-forecasting-favorita.streamlit.app](https://retail-probabilistic-forecasting-favorita.streamlit.app/) — interactive replay of the `lgbm_mondrian_cqr_v2` holdout forecasts (`2017-07-31` to `2017-08-15`), 8-origin rolling backtest, and `q50` vs. `q90` planning simulation.

An end-to-end, leak-free **probabilistic demand forecasting pipeline** built on the **Corporación Favorita** retail dataset. Instead of predicting only a single point forecast, this system produces calibrated **80% prediction intervals ($q_{0.10}, q_{0.50}, q_{0.90}$)** over a 16-day forecast horizon, backed by a layered PostgreSQL data warehouse, versioned model artifacts, and automated `pytest` verification.

![Forecast Comparison — Store 1 GROCERY I](docs/images/forecast_comparison_store1_grocery.png)

---

## Key Highlights

* **24.7% lower RMSLE** than the strongest rolling baseline (`0.55023` → **`0.41456`** with `lgbm_quantile_v1`)
* **25.1% lower Pinball Loss ($q_{0.50}$)** than the strongest seasonal baseline (`46.3582` → **`34.7213`** with `lgbm_mondrian_cqr_v2`)
* **Unmasked regime-level under-coverage** via leak-free demand-regime diagnostics (`4_continuous` at **`76.4%`** and `3_lumpy` at **`76.6%`**, masked by `2_intermittent` at **`85.6%`** and `1_dead_series` at **`100.0%`**)
* **Fixed high-volume under-coverage with Mondrian (per-regime) Split CQR in `log1p` space**, lifting `4_continuous` coverage from **`76.8%` → `79.0%`** (`+2.2 pp`) and overall coverage from **`79.25%` → `80.48%`** with only **`+2.7%` extra mean width** (`201.40` → `206.76` units) and leaving slow movers untouched (`Q_hat = +0.000000`)
* **Memory-safe PostgreSQL streaming** using `COPY TO/FROM STDOUT/STDIN` + `float32` dtypes to avoid Python OOM spikes on ~1M+ rows
* **Automated data & warehouse quality checks** via `pytest` (**27/27 passing** across all 3 persisted model versions: row counts, date window, non-negativity, zero quantile crossings, dead-series rules, rounded interval consistency, and `.joblib` artifact loading)

---

## Architecture Overview

```text
Corporación Favorita CSVs
          │
          ▼
PostgreSQL (retail_dw)
 ├── raw schema         ──► Validated bulk ingestion
 ├── staging schema     ──► Dense calendar grid, gap-filled oil, holiday recovery
 ├── features schema    ──► features.training_panel (leak-free 16-day horizon features)
 └── predictions schema ──► predictions.val_quantile_forecasts (versioned q10/q50/q90 outputs)
          │
          ▼
Python Pipeline (uv + COPY streaming)
 ├── Baselines          ──► naive_lag_16, seasonal_lag_21, roll28_mean_lag16
 ├── Quantile Models    ──► LightGBM (winner) vs. XGBoost (challenger) on log1p_sales
 ├── Diagnostics        ──► Leak-free demand regime breakdown (continuous/lumpy/intermittent/dead)
 ├── Calibration        ──► Global & Mondrian (per-regime) Split CQR in log1p space
 ├── Persistence        ──► artifacts/models/{model_version}/*.joblib + metadata.json
 ├── Visualization      ──► Model & regime comparison charts (docs/images/)
 └── Verification       ──► Parametrized pytest suite (27 checks across 3 model versions)
```

### Feature Engineering & Leakage Prevention
All rolling and lag features in `features.training_panel` respect a strict **16-day forecast horizon**:
* **Lags & Rolling Stats:** `sales_lag_16/17/21/28/35`, 7- and 28-day rolling mean/std lagged by 16 days, `zero_rate_roll28_lag16`, `tx_lag_16`, `tx_roll7_mean_lag16`, `oil_lag_16`, `oil_diff_16_30`
* **Calendar & Cyclical Features:** `day_of_week`, `day_of_month`, `month`, `year`, `is_weekend`, `is_payday`, `is_national_holiday`, `is_makeup_workday`, `dow_sin/cos`, `doy_sin/cos`
* **Promotions & Metadata:** `onpromotion` (and lagged/rolling views), `store_nbr`, `family`, `city`, `state`, `store_type`, `store_cluster`
* **Dead-Series Handling:** Series with zero historical sales in the training window are excluded from model training and explicitly forecasted as `0.0` at evaluation time.

### Validation Split
| Window | Date Range | Purpose | Rows |
|---|---|---|---|
| **Train** | `2016-01-01` to `2017-07-30` | Fit `v1` & `xgb_quantile_v1` (active series only) | `997,633` |
| **Validation** | `2017-07-31` to `2017-08-15` | 16-day holdout evaluation (all series) | `28,512` |

*(For the CQR experiments and `lgbm_mondrian_cqr_v2`, the final 16 days before validation—`2017-07-15` to `2017-07-30`—are held out as a dedicated non-overlapping calibration set, leaving `969,969` active training rows and `27,664` active calibration rows.)*

---

## Model Comparison (`2017-07-31` to `2017-08-15`, 28,512 rows)

All three ML versions are persisted in PostgreSQL (`predictions.val_quantile_forecasts`) with **28,512 rows each and 0 quantile crossings**:

| Model | RMSLE ($q_{0.50}$) | Pinball ($q_{0.10}$) | Pinball ($q_{0.50}$) | Pinball ($q_{0.90}$) | 80% Coverage | Mean Width | Median Width |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive_lag_16` | 0.69667 | — | 72.6127 | — | — | — | — |
| `seasonal_lag_21 (same DOW)` | 0.63299 | — | 46.3582 | — | — | — | — |
| `roll28_mean_lag16` | 0.55023 | — | 49.5203 | — | — | — | — |
| `xgb_quantile_v1` (Challenger) | 0.42308 | 19.2937 | 35.2936 | 20.7080 | 88.80% | 295.78 | 36.90 |
| `lgbm_quantile_v1` (Raw) | **0.41456** | **14.6102** | 35.3571 | **18.8717** | 79.25% | **201.40** | **29.19** |
| **`lgbm_mondrian_cqr_v2` (Selected)** | 0.41533 | 14.6631 | **34.7213** | 19.5070 | **80.48%** | 206.76 | 30.06 |

### Model Selection Summary
* **LightGBM vs. XGBoost:** While `xgb_quantile_v1` slightly edged raw `v1` on median Pinball Loss (`-0.0636`), it suffered from **over-conservative intervals** (**`88.80%`** coverage vs. `80.0%` target, **+47% wider mean intervals**), worse lower- and upper-tail Pinball Loss, and higher RMSLE. Flat second-order Hessians in quantile regression make deep depth-wise trees (`max_depth=6`) slower to tighten tail bounds than LightGBM's leaf-wise quantile optimization.
* **`lgbm_mondrian_cqr_v2` vs. `lgbm_quantile_v1`:** Adding per-regime Mondrian CQR brought overall coverage right onto target (**`80.48%`**) and corrected high-volume under-coverage for just **`+5.37` units** of extra mean width (`+2.7%`) and **`+0.87` units** of median width. `RMSLE` moved negligibly (`+0.00077`) because `v2` reserved `27,664` recent rows for the calibration split.

---

## Demand Regime Diagnostics (`lgbm_quantile_v1`)

To check whether the global `79.2%` coverage masked slice-level imbalances, each `(store_nbr, family)` series was assigned a **leak-free demand regime** strictly from its training-window zero-sales rate:

| Demand Regime | Rows | RMSLE | Pinball ($q_{0.10}$) | Pinball ($q_{0.50}$) | Pinball ($q_{0.90}$) | 80% Coverage | Mean Width | Median Width |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `4_continuous (<10% zeros)` | 12,048 | 0.3129 | 26.28 | 64.18 | 33.74 | **76.4%** | 377.22 | 99.39 |
| `3_lumpy (10%-49% zeros)` | 9,264 | 0.5215 | 6.97 | 16.97 | 9.95 | **76.6%** | 84.00 | 18.35 |
| `2_intermittent (50%-99% zeros)` | 6,352 | 0.4348 | 5.57 | 12.22 | 6.20 | **85.6%** | 66.00 | 3.01 |
| `1_dead_series (100% zeros)` | 848 | 0.0000 | 0.00 | 0.00 | 0.00 | 100.0% | 0.00 | 0.00 |
| **OVERALL** | **28,512** | **0.4146** | **14.61** | **35.36** | **18.87** | **79.2%** | **201.40** | **29.19** |

**Key Finding:** The reassuring **`79.2%`** overall coverage masked a **~3.5 pp under-coverage** across `4_continuous` and `3_lumpy` items (**74.7% of all rows** and the bulk of revenue). Higher `P90` than `P10` in both regimes confirms misses skew toward upside demand spikes (stockout risk). Meanwhile, zero-heavy slow movers (`2_intermittent` at `85.6%`) and `1_dead_series` (`100.0%`) pulled the global average back up.

---

## Conformal Prediction (CQR) Calibration Findings

### 1. Global Split CQR (`log1p` Space)
Global Split CQR was evaluated on `2017-07-15` to `2017-07-30` (finite-sample level `0.80003`) and produced a near-zero adjustment margin (**$\hat{Q} = +0.00005$**), because over-coverage on slow movers canceled out under-coverage on high-volume staples.

| Metric | Before CQR | After CQR | Change |
|---|---:|---:|---:|
| **80% Interval Coverage** | 79.25% | 79.37% | +0.12% |
| **Mean Interval Width (units)** | 196.61 | 196.66 | +0.05 |
| **Median Interval Width (units)** | 29.43 | 29.43 | +0.00 |
| **Pinball Loss ($q_{0.10}$)** | 14.7764 | 14.7756 | -0.0008 |
| **Pinball Loss ($q_{0.90}$)** | 19.3638 | 19.3641 | +0.0003 |

### 2. Mondrian (Per-Regime) Split CQR (`log1p` Space)
Computing a separate conformity margin $\hat{Q}_g$ per leak-free demand regime (strictly assigned on `date < '2017-07-15'`) corrected the high-volume under-coverage without over-widening intermittent series:

| Demand Regime | $\hat{Q}_g$ | Cov (Raw) | Cov (CQR) | $\Delta$ Cov | Width (Raw) | Width (CQR) | $\Delta$ Width | $P_{90}$ (Raw) | $P_{90}$ (CQR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4_continuous (<10% zeros)` | `+0.012843` | 76.8% | **79.0%** | `+2.2%` | 371.40 | 394.25 | `+22.85` | 33.86 | 34.21 |
| `3_lumpy (10%-49% zeros)` | `+0.004408` | 76.8% | **77.6%** | `+0.8%` | 81.56 | 83.14 | `+1.58` | 11.09 | 11.08 |
| `2_intermittent (50%-99% zeros)` | `+0.000000` | 84.7% | 84.7% | `+0.0%` | 60.00 | 60.00 | `+0.00` | 6.61 | 6.61 |
| `1_dead_series (100% zeros)` | `+0.000000` | 100.0% | 100.0% | `+0.0%` | 0.00 | 0.00 | `+0.00` | 0.00 | 0.00 |
| **OVERALL** | *(group)* | **79.3%** | **80.4%** | **`+1.2%`** | **196.61** | **206.76** | **`+10.15`** | **19.36** | **19.51** |

![Demand Regime Comparison — lgbm_mondrian_cqr_v2](docs/images/regime_comparison_mondrian_cqr_v2.png)

## Business Context & Headline Results

This system supports a **demand and supply planner at a grocery retailer** deciding how much stock to plan for each `(store, product family)` over the upcoming forecast horizon. Rather than a single point estimate, it delivers an **expected demand level ($q_{0.50}$)** and an **upper planning level ($q_{0.90}$)** alongside a lower bound ($q_{0.10}$), giving planners visibility into both average volume and upside stockout risk.

*Data scope: Corporación Favorita daily aggregates across 54 stores and 33 product families (1,782 series); store transaction counts are daily totals, not individual receipts.*

| Model | WAPE (%) | Signed Bias (%) | MASE | Pinball ($q_{0.50}$) | 80% Coverage | Mean Width |
|---|---:|---:|---:|---:|---:|---:|
| **`lgbm_mondrian_cqr_v2` (Champion)** | **14.87%** | **+1.30%** | **0.7441** | **34.7213** | **80.48%** | 206.76 |
| `lgbm_quantile_v1` (Raw) | 15.14% | +2.21% | 0.7577 | 35.3571 | 79.25% | **201.40** |
| `xgb_quantile_v1` (Challenger) | 15.11% | -0.94% | 0.7563 | 35.2936 | 88.80% | 295.78 |

> **Result at a glance:** **`lgbm_mondrian_cqr_v2`** achieves **`14.87%` WAPE** (**`25.6%` lower MAE** than the weekly seasonal-naive benchmark, `MASE = 0.7441`), **`+1.30%` signed bias**, and **`80.48%` coverage** on nominal 80% intervals (mean width `206.76` units).

---

## Repository Structure

```text
retail-probabilistic-forecasting/
├── docs/
│   └── images/
│       ├── forecast_comparison_store1_grocery.png
│       └── regime_comparison_mondrian_cqr_v2.png
├── src/
│   ├── config.py                      # Database connection settings
│   ├── metrics.py                     # RMSLE, Pinball Loss, Interval Coverage
│   ├── train_baseline.py              # Baseline benchmarks
│   ├── train_quantile_lgbm.py         # COPY-streamed LightGBM quantile training & eval
│   ├── cqr_calibration.py             # Global log1p-space split conformal check
│   ├── diagnose_regimes.py            # Slice diagnostics by leak-free demand regime
│   ├── mondrian_cqr.py                # Per-regime (Mondrian) log1p-space CQR calibration
│   ├── train_and_persist.py           # Save lgbm_quantile_v1 & load to PostgreSQL
│   ├── train_xgb_and_compare.py       # Train xgb_quantile_v1 & compare vs LightGBM
│   ├── train_and_persist_mondrian.py  # Save lgbm_mondrian_cqr_v2 & load to PostgreSQL
│   └── plot_forecasts.py              # Generate model & regime comparison charts
├── tests/
│   └── test_predictions_warehouse.py  # Parametrized pytest suite (27 checks)
├── artifacts/                         # Saved .joblib models & metadata.json (gitignored)
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## How to Reproduce

### Prerequisites
* Python `3.12+` and [`uv`](https://docs.astral.sh/uv/)
* Docker running PostgreSQL (`retail_forecast_db` / database `retail_dw`) populated with `features.training_panel`

### 1. Install Dependencies
```bash
uv sync
```

### 2. Run Baselines, Diagnostics & Calibration Experiments
```bash
# Baseline benchmarks
uv run python -m src.train_baseline

# Train & evaluate raw LightGBM quantile models (q10, q50, q90)
uv run python -m src.train_quantile_lgbm

# Global log1p-space split conformal calibration (CQR)
uv run python -m src.cqr_calibration

# Leak-free demand regime diagnostics
uv run python -m src.diagnose_regimes

# Per-regime (Mondrian) log1p-space CQR calibration
uv run python -m src.mondrian_cqr
```

### 3. Persist All Three Model Versions to PostgreSQL
```bash
# Raw LightGBM (lgbm_quantile_v1)
uv run python -m src.train_and_persist

# XGBoost challenger (xgb_quantile_v1) + head-to-head comparison
uv run python -m src.train_xgb_and_compare

# Mondrian CQR-calibrated LightGBM (lgbm_mondrian_cqr_v2) + comparison vs v1
uv run python -m src.train_and_persist_mondrian
```

### 4. Generate Portfolio Charts
```bash
uv run python -m src.plot_forecasts
```

### 5. Verify Warehouse Integrity & Model Artifacts
```bash
uv run pytest tests/test_predictions_warehouse.py -v
```

*(Expected: **27 passed** verifying row count, date window, zero NULLs, zero quantile crossing, non-negative/dead-series rules, rounded interval consistency, metadata manifests, and `.joblib` loading across `lgbm_quantile_v1`, `xgb_quantile_v1`, and `lgbm_mondrian_cqr_v2`.)*

## Limitations, Error Analysis & Next Iterations

### Post-Holiday Weekend Dip (Holdout Diagnostic)
Across the 16-day holdout (`2017-07-31` to `2017-08-15`), `lgbm_mondrian_cqr_v2` achieved **`80.48%` marginal coverage** and held between **`78.1%` and `84.2%`** daily coverage on 14 of 16 days. The main breakdown occurred on the weekend immediately following Ecuador's *Primer Grito de Independencia* holiday (Aug 10):
- **2017-08-12 (Sat):** actual avg `444.8` vs. `q50` avg `516.9` (`72.3%` coverage; `391` below `q10`, `102` above `q90`)
- **2017-08-13 (Sun):** actual avg `485.8` vs. `q50` avg `580.5` (`76.8%` coverage; `327` below `q10`, `86` above `q90`)

These two days alone drove **718 `<q10` misses** system-wide, pointing to a long-weekend traffic shift not captured by standard weekly lags or day-of-holiday indicators.

### Marginal vs. Series-Level Coverage
Mondrian Split CQR calibrates coverage *marginally* across each demand regime, not individually per `(store, family)` series. On the 16-day holdout across all **1,782 series**:
- **`> 85%` coverage:** 822 series (`46.1%`)
- **`75% – 85%` coverage:** 531 series (`29.8%`)
- **`60% – 75%` coverage:** 278 series (`15.6%`)
- **`< 60%` coverage:** 151 series (`8.5%`)

Overall, **1,353 / 1,782 series (`75.9%`)** achieved at least `75%` coverage.

### Cost Simulation Caveat
The `q50` vs. `q90` decision layer uses **assumed illustrative unit costs** (`holding = 1.0`, `stockout = 4.0`) because Corporación Favorita does not include price, margin, spoilage, or inventory ground truth.

### Next Iterations
1. **Holiday-window calendar features:** Add `days_to_holiday`, `days_since_holiday`, and post-holiday weekend indicators to better capture long-weekend shifts like Aug 12–13.
2. **Normalized (volatility-scaled) & asymmetric CQR:** Scale calibration residuals by recent series volatility and calibrate lower/upper tails separately to tighten the 151 under-covered series without inflating the 822 over-covered series.