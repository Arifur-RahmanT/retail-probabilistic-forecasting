import io
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psycopg
import xgboost as xgb

from src.config import get_psycopg_conninfo
from src.metrics import interval_coverage, pinball_loss, rmsle
from src.train_and_persist import (
    QUANTILES,
    SCHEMA_SQL,
    TRAIN_START_DATE,
    VAL_END_DATE,
    VAL_START_DATE,
    load_dataset,
)
from src.train_quantile_lgbm import CAT_COLS, FEATURE_COLS

MODEL_VERSION = "xgb_quantile_v1"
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
    SELECT actual_sales, q10, q50, q90, interval_width, in_interval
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
    df_lgbm = fetch_model_predictions(BASELINE_VERSION)
    df_xgb = fetch_model_predictions(MODEL_VERSION)

    if df_lgbm.empty:
        print(f"\n[Warning] No rows found for '{BASELINE_VERSION}' in PostgreSQL.")
        return

    s_lgbm = summarize(df_lgbm)
    s_xgb = summarize(df_xgb)

    print(f"\n=== HEAD-TO-HEAD COMPARISON ({VAL_START_DATE} to {VAL_END_DATE}, {len(df_xgb):,} rows) ===")
    print("-" * 78)
    print(f"{'Metric':<30} {BASELINE_VERSION:>16} {MODEL_VERSION:>16} {'Delta':>12}")
    print("-" * 78)
    for key, label, fmt in [
        ("rmsle_q50", "RMSLE (q50)", ".5f"),
        ("pinball_q10", "Pinball Loss (q10)", ".4f"),
        ("pinball_q50", "Pinball Loss (q50)", ".4f"),
        ("pinball_q90", "Pinball Loss (q90)", ".4f"),
        ("coverage_80", "80% Interval Coverage", ".2%"),
        ("mean_width", "Mean Interval Width (units)", ".2f"),
        ("median_width", "Median Interval Width (units)", ".2f"),
    ]:
        v_base = s_lgbm[key]
        v_new = s_xgb[key]
        diff = v_new - v_base
        print(f"{label:<30} {format(v_base, fmt):>16} {format(v_new, fmt):>16} {format(diff, '+' + fmt):>12}")
    print("-" * 78)


def run() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Streaming training and validation panels from PostgreSQL via COPY...")
    df_train, df_val = load_dataset()
    print(f"   Train rows (active): {len(df_train):,}")
    print(f"   Val rows   (all):    {len(df_val):,}")

    X_train = df_train[FEATURE_COLS]
    y_train_log = df_train["log1p_sales"].to_numpy(dtype=np.float32)

    X_val = df_val[FEATURE_COLS]
    y_val_raw = df_val["sales"].to_numpy(dtype=np.float64)
    is_dead_val = df_val["is_dead_series"].to_numpy(dtype=bool)

    val_keys = df_val[["date", "store_nbr", "family", "is_dead_series"]].copy()
    del df_train, df_val

    preds_raw: dict[float, np.ndarray] = {}

    for q in QUANTILES:
        print(f"2. Training and saving XGBoost model (quantile_alpha={q:.2f})...")
        model = xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=q,
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=4,
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train_log)

        model_path = MODELS_DIR / f"xgb_q{int(q * 100):02d}.joblib"
        joblib.dump(model, model_path)
        print(f"   Saved -> {model_path}")

        pred_log = np.clip(model.predict(X_val), a_min=0.0, a_max=None)
        preds_raw[q] = np.where(is_dead_val, 0.0, np.expm1(pred_log))

    # Enforce monotonic quantiles: q10 <= q50 <= q90
    q10 = np.minimum(preds_raw[0.10], preds_raw[0.50])
    q50 = preds_raw[0.50]
    q90 = np.maximum(preds_raw[0.90], preds_raw[0.50])

    # Round first so stored interval_width and in_interval match PostgreSQL values exactly
    actual_r = np.round(y_val_raw.astype(np.float64), 4)
    q10_r = np.round(q10.astype(np.float64), 4)
    q50_r = np.round(q50.astype(np.float64), 4)
    q90_r = np.round(q90.astype(np.float64), 4)

    metrics = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_start_date": TRAIN_START_DATE,
        "val_start_date": VAL_START_DATE,
        "val_end_date": VAL_END_DATE,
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
    print(f"3. Saved run metadata -> {metadata_path}")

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

    print(f"4. Writing validation predictions to predictions.val_quantile_forecasts (version={MODEL_VERSION})...")
    write_predictions(pred_df, MODEL_VERSION)
    print(f"   Inserted {len(pred_df):,} rows.")

    print_comparison()


if __name__ == "__main__":
    run()