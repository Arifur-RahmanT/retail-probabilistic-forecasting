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


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cols_sql = ", ".join(["date", "sales", "log1p_sales", "is_dead_series"] + FEATURE_COLS)
    copy_sql = f"""
    COPY (
        SELECT {cols_sql}
        FROM features.training_panel
        WHERE date BETWEEN DATE '{TRAIN_START_DATE}' AND DATE '{TEST_END_DATE}'
        ORDER BY date, store_nbr, family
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


def run_cqr() -> None:
    print("1. Streaming train, calibration, and test splits via COPY...")
    df_train, df_cal, df_test = load_splits()
    print(f"   Train rows (active): {len(df_train):,}")
    print(f"   Cal rows   (active): {len(df_cal):,}")
    print(f"   Test rows  (all):    {len(df_test):,}")

    X_train = df_train[FEATURE_COLS]
    y_train_log = df_train["log1p_sales"].to_numpy(dtype=np.float32)

    X_cal = df_cal[FEATURE_COLS]
    y_cal_log = df_cal["log1p_sales"].to_numpy(dtype=np.float64)

    X_test = df_test[FEATURE_COLS]
    y_test_raw = df_test["sales"].to_numpy(dtype=np.float64)
    is_dead_test = df_test["is_dead_series"].to_numpy(dtype=bool)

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

    # 3. Compute CQR conformity scores in log1p space on the calibration window
    scores = np.maximum(
        cal_preds_log[0.10] - y_cal_log,
        y_cal_log - cal_preds_log[0.90],
    )
    n_cal = len(scores)
    q_level = min(math.ceil((1.0 - TARGET_ALPHA) * (n_cal + 1)) / n_cal, 1.0)
    q_hat = float(np.quantile(scores, q_level, method="higher"))

    # 4. Raw (uncalibrated) test intervals in raw sales units
    q10_raw = np.where(is_dead_test, 0.0, np.expm1(np.minimum(test_preds_log[0.10], test_preds_log[0.50])))
    q90_raw = np.where(is_dead_test, 0.0, np.expm1(np.maximum(test_preds_log[0.90], test_preds_log[0.50])))

    # 5. CQR-calibrated test intervals (adjusted in log1p space, then inverted)
    q10_cal_log = np.clip(test_preds_log[0.10] - q_hat, a_min=0.0, a_max=None)
    q90_cal_log = np.clip(test_preds_log[0.90] + q_hat, a_min=0.0, a_max=None)
    q10_cal = np.where(is_dead_test, 0.0, np.expm1(np.minimum(q10_cal_log, test_preds_log[0.50])))
    q90_cal = np.where(is_dead_test, 0.0, np.expm1(np.maximum(q90_cal_log, test_preds_log[0.50])))

    # 6. Compare before vs. after
    width_raw = q90_raw - q10_raw
    width_cal = q90_cal - q10_cal

    cov_raw = interval_coverage(y_test_raw, q10_raw, q90_raw)
    cov_cal = interval_coverage(y_test_raw, q10_cal, q90_cal)

    p10_raw = pinball_loss(y_test_raw, q10_raw, quantile=0.10)
    p90_raw = pinball_loss(y_test_raw, q90_raw, quantile=0.90)
    p10_cal = pinball_loss(y_test_raw, q10_cal, quantile=0.10)
    p90_cal = pinball_loss(y_test_raw, q90_cal, quantile=0.90)

    print(f"\n=== LOG1P-SPACE CQR CALIBRATION (Q_hat = {q_hat:+.5f}, level = {q_level:.5f}) ===")
    print("-" * 74)
    print(f"{'Metric':<30} {'Before CQR':>14} {'After CQR':>14} {'Change':>12}")
    print("-" * 74)
    print(f"{'80% Interval Coverage':<30} {cov_raw:>13.2%} {cov_cal:>13.2%} {(cov_cal - cov_raw):>+11.2%}")
    print(f"{'Mean Interval Width (units)':<30} {width_raw.mean():>14.2f} {width_cal.mean():>14.2f} {(width_cal.mean() - width_raw.mean()):>+12.2f}")
    print(f"{'Median Interval Width (units)':<30} {np.median(width_raw):>14.2f} {np.median(width_cal):>14.2f} {(np.median(width_cal) - np.median(width_raw)):>+12.2f}")
    print(f"{'Pinball Loss (q10)':<30} {p10_raw:>14.4f} {p10_cal:>14.4f} {(p10_cal - p10_raw):>+12.4f}")
    print(f"{'Pinball Loss (q90)':<30} {p90_raw:>14.4f} {p90_cal:>14.4f} {(p90_cal - p90_raw):>+12.4f}")
    print("-" * 74)


if __name__ == "__main__":
    run_cqr()