import io

import lightgbm as lgb
import numpy as np
import pandas as pd
import psycopg

from src.config import get_psycopg_conninfo
from src.metrics import interval_coverage, pinball_loss, rmsle
from src.train_quantile_lgbm import CAT_COLS, FEATURE_COLS, NUM_COLS

TRAIN_START_DATE = "2016-01-01"
VAL_START_DATE = "2017-07-31"
VAL_END_DATE = "2017-08-15"
QUANTILES = [0.10, 0.50, 0.90]

REGIME_ORDER = [
    "4_continuous (<10% zeros)",
    "3_lumpy (10%-49% zeros)",
    "2_intermittent (50%-99% zeros)",
    "1_dead_series (100% zeros)",
]


def load_dataset_with_regimes() -> tuple[pd.DataFrame, pd.DataFrame]:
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
            WHERE date < DATE '{VAL_START_DATE}'
            GROUP BY store_nbr, family
        )
        SELECT {cols_sql}, r.demand_regime
        FROM features.training_panel t
        JOIN train_regimes r
          ON t.store_nbr = r.store_nbr AND t.family = r.family
        WHERE t.date BETWEEN DATE '{TRAIN_START_DATE}' AND DATE '{VAL_END_DATE}'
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

    val_start_ts = pd.Timestamp(VAL_START_DATE)
    df_train = df[(df["date"] < val_start_ts) & (df["is_dead_series"] == 0)].copy()
    df_val = df[df["date"] >= val_start_ts].copy()
    del df
    return df_train, df_val


def summarize_slice(label: str, y: np.ndarray, q10: np.ndarray, q50: np.ndarray, q90: np.ndarray) -> dict:
    widths = q90 - q10
    return {
        "regime": label,
        "rows": len(y),
        "rmsle": rmsle(y, q50),
        "p10": pinball_loss(y, q10, quantile=0.10),
        "p50": pinball_loss(y, q50, quantile=0.50),
        "p90": pinball_loss(y, q90, quantile=0.90),
        "cov80": interval_coverage(y, q10, q90),
        "w_mean": float(np.mean(widths)),
        "w_med": float(np.median(widths)),
    }


def run_diagnostics() -> None:
    print("1. Streaming dataset with leak-free demand regimes via COPY...")
    df_train, df_val = load_dataset_with_regimes()

    X_train = df_train[FEATURE_COLS]
    y_train_log = df_train["log1p_sales"].to_numpy(dtype=np.float32)

    X_val = df_val[FEATURE_COLS]
    y_val_raw = df_val["sales"].to_numpy(dtype=np.float64)
    is_dead_val = df_val["is_dead_series"].to_numpy(dtype=bool)
    regimes_val = df_val["demand_regime"].to_numpy()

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
        preds_raw[q] = np.where(is_dead_val, 0.0, np.expm1(pred_log))

    q10 = np.minimum(preds_raw[0.10], preds_raw[0.50])
    q50 = preds_raw[0.50]
    q90 = np.maximum(preds_raw[0.90], preds_raw[0.50])

    results = []
    for regime in REGIME_ORDER:
        mask = regimes_val == regime
        if mask.any():
            results.append(summarize_slice(regime, y_val_raw[mask], q10[mask], q50[mask], q90[mask]))
    results.append(summarize_slice("OVERALL", y_val_raw, q10, q50, q90))

    print("\n=== LIGHTGBM QUANTILE DIAGNOSTICS BY DEMAND REGIME (2017-07-31 to 2017-08-15) ===")
    header = (
        f"{'Demand Regime':<31} {'Rows':>7} {'RMSLE':>8} "
        f"{'P10':>7} {'P50':>7} {'P90':>7} {'Cov80':>8} {'W_mean':>8} {'W_med':>7}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        if r["regime"] == "OVERALL":
            print("-" * len(header))
        print(
            f"{r['regime']:<31} {r['rows']:>7,} {r['rmsle']:>8.4f} "
            f"{r['p10']:>7.2f} {r['p50']:>7.2f} {r['p90']:>7.2f} "
            f"{r['cov80']:>7.1%} {r['w_mean']:>8.2f} {r['w_med']:>7.2f}"
        )
    print("-" * len(header))


if __name__ == "__main__":
    run_diagnostics()