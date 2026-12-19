import io
import math

import lightgbm as lgb
import numpy as np
import pandas as pd
import psycopg

from src.config import get_psycopg_conninfo
from src.metrics import interval_coverage, pinball_loss
from src.train_quantile_lgbm import CAT_COLS, FEATURE_COLS, NUM_COLS

TRAIN_START_DATE = "2016-01-01"
CAL_START_DATE = "2017-07-15"
TEST_START_DATE = "2017-07-31"
TEST_END_DATE = "2017-08-15"

TARGET_ALPHA = 0.20  # 1 - 0.20 = 80% target coverage
QUANTILES = [0.10, 0.50, 0.90]

REGIME_ORDER = [
    "4_continuous (<10% zeros)",
    "3_lumpy (10%-49% zeros)",
    "2_intermittent (50%-99% zeros)",
    "1_dead_series (100% zeros)",
]


def load_splits_with_regimes() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cols_sql = ", ".join(
        [f"t.{col}" for col in ["date", "sales", "log1p_sales", "is_dead_series"] + FEATURE_COLS]
    )
    copy_sql = f"""
    COPY (
        WITH train_regimes AS (
            SELECT
                store_nbr,
                family,
                CASE
                    WHEN MAX(sales) = 0 THEN '1_dead_series (100% zeros)'
                    WHEN AVG(CASE WHEN sales = 0 THEN 1.0 ELSE 0.0 END) >= 0.50 THEN '2_intermittent (50%-99% zeros)'
                    WHEN AVG(CASE WHEN sales = 0 THEN 1.0 ELSE 0.0 END) >= 0.10 THEN '3_lumpy (10%-49% zeros)'
                    ELSE '4_continuous (<10% zeros)'
                END AS demand_regime
            FROM features.training_panel
            WHERE date < DATE '{CAL_START_DATE}'
            GROUP BY store_nbr, family
        )
        SELECT {cols_sql}, r.demand_regime
        FROM features.training_panel t
        JOIN train_regimes r
          ON t.store_nbr = r.store_nbr AND t.family = r.family
        WHERE t.date BETWEEN DATE '{TRAIN_START_DATE}' AND DATE '{TEST_END_DATE}'
        ORDER BY t.date, t.store_nbr, t.family
    ) TO STDOUT WITH (FORMAT CSV, HEADER);
    """
    buffer = io.BytesIO()
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            with cur.copy(copy_sql) as copy:
                for chunk in copy:
                    buffer.write(chunk)
    buffer.seek(0)

    dtypes = {col: "float32" for col in NUM_COLS + ["sales", "log1p_sales"]}
    dtypes["is_dead_series"] = "int8"
    dtypes["demand_regime"] = "category"
    for col in CAT_COLS:
        dtypes[col] = "category"

    df = pd.read_csv(buffer, dtype=dtypes, parse_dates=["date"])
    buffer.close()

    cal_start_ts = pd.Timestamp(CAL_START_DATE)
    test_start_ts = pd.Timestamp(TEST_START_DATE)

    df_train = df[(df["date"] < cal_start_ts) & (df["is_dead_series"] == 0)].copy()
    df_cal = df[
        (df["date"] >= cal_start_ts)
        & (df["date"] < test_start_ts)
        & (df["is_dead_series"] == 0)
    ].copy()
    df_test = df[df["date"] >= test_start_ts].copy()
    del df
    return df_train, df_cal, df_test


def compute_conformal_margin(scores: np.ndarray, alpha: float = TARGET_ALPHA) -> float:
    n = len(scores)
    if n == 0:
        return 0.0
    q_level = min(math.ceil((1.0 - alpha) * (n + 1)) / n, 1.0)
    return float(np.quantile(scores, q_level, method="higher"))


def run_mondrian_cqr() -> None:
    print("1. Streaming train, calibration, and test splits with leak-free regimes via COPY...")
    df_train, df_cal, df_test = load_splits_with_regimes()
    print(f"   Train rows (active): {len(df_train):,}")
    print(f"   Cal rows   (active): {len(df_cal):,}")
    print(f"   Test rows  (all):    {len(df_test):,}")

    X_train = df_train[FEATURE_COLS]
    y_train_log = df_train["log1p_sales"].to_numpy(dtype=np.float32)

    X_cal = df_cal[FEATURE_COLS]
    y_cal_log = df_cal["log1p_sales"].to_numpy(dtype=np.float64)
    regimes_cal = df_cal["demand_regime"].to_numpy()

    X_test = df_test[FEATURE_COLS]
    y_test_raw = df_test["sales"].to_numpy(dtype=np.float64)
    is_dead_test = df_test["is_dead_series"].to_numpy(dtype=bool)
    regimes_test = df_test["demand_regime"].to_numpy()

    del df_train, df_cal, df_test

    cal_preds_log: dict[float, np.ndarray] = {}
    test_preds_log: dict[float, np.ndarray] = {}

    for q in QUANTILES:
        print(f"2. Training LightGBM quantile model (alpha={q:.2f})...")
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_train, y_train_log, categorical_feature=CAT_COLS)
        cal_preds_log[q] = np.clip(model.predict(X_cal), a_min=0.0, a_max=None)
        test_preds_log[q] = np.clip(model.predict(X_test), a_min=0.0, a_max=None)

    # 3. Compute per-regime conformity scores & Q_hat in log1p space
    cal_scores = np.maximum(
        cal_preds_log[0.10] - y_cal_log,
        y_cal_log - cal_preds_log[0.90],
    )
    q_hats: dict[str, float] = {}
    for regime in REGIME_ORDER:
        if regime == "1_dead_series (100% zeros)":
            q_hats[regime] = 0.0
            continue
        mask_cal = regimes_cal == regime
        q_hats[regime] = compute_conformal_margin(cal_scores[mask_cal], TARGET_ALPHA)

    # 4. Raw (uncalibrated) test intervals
    q10_raw = np.where(is_dead_test, 0.0, np.expm1(np.minimum(test_preds_log[0.10], test_preds_log[0.50])))
    q90_raw = np.where(is_dead_test, 0.0, np.expm1(np.maximum(test_preds_log[0.90], test_preds_log[0.50])))

    # 5. Mondrian CQR-calibrated test intervals (per-regime Q_hat in log1p space)
    q_hat_vec = np.array([q_hats[r] for r in regimes_test], dtype=np.float64)
    q10_cal_log = np.clip(test_preds_log[0.10] - q_hat_vec, a_min=0.0, a_max=None)
    q90_cal_log = np.clip(test_preds_log[0.90] + q_hat_vec, a_min=0.0, a_max=None)

    q10_cal = np.where(is_dead_test, 0.0, np.expm1(np.minimum(q10_cal_log, test_preds_log[0.50])))
    q90_cal = np.where(is_dead_test, 0.0, np.expm1(np.maximum(q90_cal_log, test_preds_log[0.50])))

    # 6. Print comparison table
    print("\n=== MONDRIAN (PER-REGIME) LOG1P-SPACE CQR CALIBRATION (2017-07-31 to 2017-08-15) ===")
    header = (
        f"{'Demand Regime':<31} {'Q_hat':>9} "
        f"{'Cov_Raw':>8} {'Cov_CQR':>8} {'dCov':>7} "
        f"{'W_Raw':>8} {'W_CQR':>8} {'dW':>7} "
        f"{'P90_Raw':>8} {'P90_CQR':>8}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    for regime in REGIME_ORDER:
        mask = regimes_test == regime
        if not mask.any():
            continue
        y = y_test_raw[mask]
        cov_r = interval_coverage(y, q10_raw[mask], q90_raw[mask])
        cov_c = interval_coverage(y, q10_cal[mask], q90_cal[mask])
        w_r = float(np.mean(q90_raw[mask] - q10_raw[mask]))
        w_c = float(np.mean(q90_cal[mask] - q10_cal[mask]))
        p90_r = pinball_loss(y, q90_raw[mask], quantile=0.90)
        p90_c = pinball_loss(y, q90_cal[mask], quantile=0.90)

        print(
            f"{regime:<31} {q_hats[regime]:>+9.5f} "
            f"{cov_r:>7.1%} {cov_c:>7.1%} {(cov_c - cov_r):>+6.1%} "
            f"{w_r:>8.2f} {w_c:>8.2f} {(w_c - w_r):>+7.2f} "
            f"{p90_r:>8.2f} {p90_c:>8.2f}"
        )

    print("-" * len(header))
    cov_r = interval_coverage(y_test_raw, q10_raw, q90_raw)
    cov_c = interval_coverage(y_test_raw, q10_cal, q90_cal)
    w_r = float(np.mean(q90_raw - q10_raw))
    w_c = float(np.mean(q90_cal - q10_cal))
    p90_r = pinball_loss(y_test_raw, q90_raw, quantile=0.90)
    p90_c = pinball_loss(y_test_raw, q90_cal, quantile=0.90)
    print(
        f"{'OVERALL':<31} {'(group)':>9} "
        f"{cov_r:>7.1%} {cov_c:>7.1%} {(cov_c - cov_r):>+6.1%} "
        f"{w_r:>8.2f} {w_c:>8.2f} {(w_c - w_r):>+7.2f} "
        f"{p90_r:>8.2f} {p90_c:>8.2f}"
    )
    print("-" * len(header))


if __name__ == "__main__":
    run_mondrian_cqr()