import io
import lightgbm as lgb
import numpy as np
import pandas as pd
import psycopg

from src.config import get_psycopg_conninfo
from src.metrics import interval_coverage, pinball_loss, rmsle

TRAIN_START_DATE = "2016-01-01"
VAL_START_DATE = "2017-07-31"
VAL_END_DATE = "2017-08-15"

CAT_COLS = ["store_nbr", "family", "city", "state", "store_type", "store_cluster"]
NUM_COLS = [
    "day_of_week",
    "day_of_month",
    "month",
    "year",
    "is_weekend",
    "is_payday",
    "is_national_holiday",
    "is_makeup_workday",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "onpromotion",
    "onpromotion_lag_1",
    "onpromotion_lag_7",
    "onpromotion_roll7_mean",
    "oil_lag_16",
    "oil_diff_16_30",
    "sales_lag_16",
    "sales_lag_17",
    "sales_lag_21",
    "sales_lag_28",
    "sales_lag_35",
    "sales_roll7_mean_lag16",
    "sales_roll7_std_lag16",
    "sales_roll28_mean_lag16",
    "sales_roll28_std_lag16",
    "zero_rate_roll28_lag16",
    "tx_lag_16",
    "tx_roll7_mean_lag16",
]
FEATURE_COLS = CAT_COLS + NUM_COLS
QUANTILES = [0.10, 0.50, 0.90]


def load_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    cols_sql = ", ".join(["date", "sales", "log1p_sales", "is_dead_series"] + FEATURE_COLS)
    copy_sql = f"""
    COPY (
        SELECT {cols_sql}
        FROM features.training_panel
        WHERE date BETWEEN DATE '{TRAIN_START_DATE}' AND DATE '{VAL_END_DATE}'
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

    val_start_ts = pd.Timestamp(VAL_START_DATE)
    df_train = df[(df["date"] < val_start_ts) & (df["is_dead_series"] == 0)].copy()
    df_val = df[df["date"] >= val_start_ts].copy()
    del df
    return df_train, df_val


def train_and_evaluate() -> None:
    print("1. Streaming training and validation panels from PostgreSQL via COPY...")
    df_train, df_val = load_dataset()
    print(f"   Train rows (active series): {len(df_train):,}")
    print(f"   Val rows (all series):      {len(df_val):,}")

    X_train = df_train[FEATURE_COLS]
    y_train_log = df_train["log1p_sales"].to_numpy(dtype=np.float32)

    X_val = df_val[FEATURE_COLS]
    y_val_raw = df_val["sales"].to_numpy(dtype=np.float64)
    is_dead_val = df_val["is_dead_series"].to_numpy(dtype=bool)

    del df_train, df_val

    preds_raw: dict[float, np.ndarray] = {}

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

        pred_log = np.clip(model.predict(X_val), a_min=0.0, a_max=None)
        pred_raw = np.expm1(pred_log)
        preds_raw[q] = np.where(is_dead_val, 0.0, pred_raw)

    # Prevent quantile crossing (enforce q10 <= q50 <= q90)
    q10 = np.minimum(preds_raw[0.10], preds_raw[0.50])
    q50 = preds_raw[0.50]
    q90 = np.maximum(preds_raw[0.90], preds_raw[0.50])

    score_rmsle = rmsle(y_val_raw, q50)
    p10 = pinball_loss(y_val_raw, q10, quantile=0.10)
    p50 = pinball_loss(y_val_raw, q50, quantile=0.50)
    p90 = pinball_loss(y_val_raw, q90, quantile=0.90)
    cov80 = interval_coverage(y_val_raw, q10, q90)

    print("\n=== LIGHTGBM QUANTILE VALIDATION RESULTS (2017-07-31 to 2017-08-15) ===")
    print(f"RMSLE (q50):              {score_rmsle:.5f}   (best baseline: 0.55023)")
    print(f"Pinball Loss (q10):       {p10:.4f}")
    print(f"Pinball Loss (q50):       {p50:.4f}   (best baseline: 46.3582)")
    print(f"Pinball Loss (q90):       {p90:.4f}")
    print(f"80% Interval Coverage:    {cov80:.1%}   (target: 80.0%)")


if __name__ == "__main__":
    train_and_evaluate()