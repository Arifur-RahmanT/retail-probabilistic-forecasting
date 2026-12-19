import io
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import psycopg

from src.config import get_psycopg_conninfo
from src.metrics import interval_coverage, pinball_loss, rmsle
from src.mondrian_cqr import (
    CAL_START_DATE,
    QUANTILES,
    REGIME_ORDER,
    TARGET_ALPHA,
    TEST_END_DATE,
    TEST_START_DATE,
    TRAIN_START_DATE,
    compute_conformal_margin,
    load_splits_with_regimes,
)
from src.train_and_persist import SCHEMA_SQL
from src.train_quantile_lgbm import CAT_COLS, FEATURE_COLS

MODEL_VERSION = "lgbm_mondrian_cqr_v2"
BASELINE_VERSION = "lgbm_quantile_v1"
MODELS_DIR = Path("artifacts/models") / MODEL_VERSION


def write_predictions(pred_df: pd.DataFrame, model_version: str) -> None:
    csv_buffer = io.StringIO()
    pred_df.to_csv(csv_buffer, index=False, header=False)
    csv_buffer.seek(0)

    cols = ", ".join(pred_df.columns)
    copy_in_sql = f"COPY predictions.val_quantile_forecasts ({cols}) FROM STDIN WITH (FORMAT CSV);"

    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)
            cur.execute(
                "DELETE FROM predictions.val_quantile_forecasts WHERE model_version = %s;",
                (model_version,),
            )
            with cur.copy(copy_in_sql) as copy:
                copy.write(csv_buffer.getvalue())
        conn.commit()


def fetch_model_predictions(model_version: str) -> pd.DataFrame:
    query = """
    SELECT date, store_nbr, family, actual_sales, q10, q50, q90, interval_width, in_interval
    FROM predictions.val_quantile_forecasts
    WHERE model_version = %s
    ORDER BY date, store_nbr, family;
    """
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(query, (model_version,))
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]
    return pd.DataFrame(rows, columns=cols)


def summarize(df: pd.DataFrame) -> dict[str, float]:
    y = df["actual_sales"].to_numpy(dtype=np.float64)
    q10 = df["q10"].to_numpy(dtype=np.float64)
    q50 = df["q50"].to_numpy(dtype=np.float64)
    q90 = df["q90"].to_numpy(dtype=np.float64)
    w = df["interval_width"].to_numpy(dtype=np.float64)
    return {
        "rmsle_q50": rmsle(y, q50),
        "pinball_q10": pinball_loss(y, q10, quantile=0.10),
        "pinball_q50": pinball_loss(y, q50, quantile=0.50),
        "pinball_q90": pinball_loss(y, q90, quantile=0.90),
        "coverage_80": interval_coverage(y, q10, q90),
        "mean_width": float(np.mean(w)),
        "median_width": float(np.median(w)),
    }


def print_comparison() -> None:
    df_base = fetch_model_predictions(BASELINE_VERSION)
    df_v2 = fetch_model_predictions(MODEL_VERSION)

    if df_base.empty:
        print(f"\n[Warning] No rows found for '{BASELINE_VERSION}' in PostgreSQL.")
        return

    s_base = summarize(df_base)
    s_v2 = summarize(df_v2)

    print(f"\n=== HEAD-TO-HEAD COMPARISON ({TEST_START_DATE} to {TEST_END_DATE}, {len(df_v2):,} rows) ===")
    print("-" * 82)
    print(f"{'Metric':<28} {BASELINE_VERSION:>18} {MODEL_VERSION:>22} {'Delta':>10}")
    print("-" * 82)
    for key, label, fmt in [
        ("rmsle_q50", "RMSLE (q50)", ".5f"),
        ("pinball_q10", "Pinball Loss (q10)", ".4f"),
        ("pinball_q50", "Pinball Loss (q50)", ".4f"),
        ("pinball_q90", "Pinball Loss (q90)", ".4f"),
        ("coverage_80", "80% Interval Coverage", ".2%"),
        ("mean_width", "Mean Interval Width (units)", ".2f"),
        ("median_width", "Median Interval Width (units)", ".2f"),
    ]:
        v_base = s_base[key]
        v_new = s_v2[key]
        diff = v_new - v_base
        print(f"{label:<28} {format(v_base, fmt):>18} {format(v_new, fmt):>22} {format(diff, '+' + fmt):>10}")
    print("-" * 82)


def run() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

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

    val_keys = df_test[["date", "store_nbr", "family", "is_dead_series"]].copy()
    del df_train, df_cal, df_test

    cal_preds_log: dict[float, np.ndarray] = {}
    test_preds_log: dict[float, np.ndarray] = {}

    for q in QUANTILES:
        print(f"2. Training and saving LightGBM model (alpha={q:.2f})...")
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

        model_path = MODELS_DIR / f"lgbm_q{int(q * 100):02d}.joblib"
        joblib.dump(model, model_path)
        print(f"   Saved -> {model_path}")

        cal_preds_log[q] = np.clip(model.predict(X_cal), a_min=0.0, a_max=None)
        test_preds_log[q] = np.clip(model.predict(X_test), a_min=0.0, a_max=None)

    # 3. Compute per-regime conformity margins (Q_hat) strictly on calibration window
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
        q_hats[regime] = round(compute_conformal_margin(cal_scores[mask_cal], TARGET_ALPHA), 6)

    print("3. Calibrated per-regime Q_hat values (log1p space):")
    for regime, val in q_hats.items():
        print(f"   {regime:<31}: {val:+.6f}")

    # 4. Apply Mondrian CQR adjustment in log1p space, invert, and enforce monotonicity
    q_hat_vec = np.array([q_hats[r] for r in regimes_test], dtype=np.float64)
    q10_cal_log = np.clip(test_preds_log[0.10] - q_hat_vec, a_min=0.0, a_max=None)
    q90_cal_log = np.clip(test_preds_log[0.90] + q_hat_vec, a_min=0.0, a_max=None)

    q50 = np.where(is_dead_test, 0.0, np.expm1(test_preds_log[0.50]))
    q10 = np.where(is_dead_test, 0.0, np.expm1(np.minimum(q10_cal_log, test_preds_log[0.50])))
    q90 = np.where(is_dead_test, 0.0, np.expm1(np.maximum(q90_cal_log, test_preds_log[0.50])))

    # Round first so stored interval_width and in_interval match PostgreSQL values exactly
    actual_r = np.round(y_test_raw, 4)
    q10_r = np.round(q10, 4)
    q50_r = np.round(q50, 4)
    q90_r = np.round(q90, 4)

    metrics = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_start_date": TRAIN_START_DATE,
        "cal_start_date": CAL_START_DATE,
        "val_start_date": TEST_START_DATE,
        "val_end_date": TEST_END_DATE,
        "target_alpha": TARGET_ALPHA,
        "q_hats_log1p": q_hats,
        "feature_cols": FEATURE_COLS,
        "cat_cols": CAT_COLS,
        "rmsle_q50": round(rmsle(actual_r, q50_r), 5),
        "pinball_q10": round(pinball_loss(actual_r, q10_r, quantile=0.10), 4),
        "pinball_q50": round(pinball_loss(actual_r, q50_r, quantile=0.50), 4),
        "pinball_q90": round(pinball_loss(actual_r, q90_r, quantile=0.90), 4),
        "coverage_80": round(interval_coverage(actual_r, q10_r, q90_r), 4),
    }

    metadata_path = MODELS_DIR / "metadata.json"
    metadata_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"4. Saved run metadata -> {metadata_path}")

    pred_df = pd.DataFrame(
        {
            "date": val_keys["date"].dt.strftime("%Y-%m-%d"),
            "store_nbr": val_keys["store_nbr"].astype(int),
            "family": val_keys["family"].astype(str),
            "model_version": MODEL_VERSION,
            "actual_sales": actual_r,
            "is_dead_series": val_keys["is_dead_series"].astype(int),
            "q10": q10_r,
            "q50": q50_r,
            "q90": q90_r,
            "interval_width": np.round(q90_r - q10_r, 4),
            "in_interval": ((actual_r >= q10_r) & (actual_r <= q90_r)).astype(int),
        }
    )

    print(f"5. Writing calibrated forecasts to predictions.val_quantile_forecasts (version={MODEL_VERSION})...")
    write_predictions(pred_df, MODEL_VERSION)
    print(f"   Inserted {len(pred_df):,} rows.")

    print_comparison()


if __name__ == "__main__":
    run()