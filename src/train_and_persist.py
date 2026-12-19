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
from src.train_quantile_lgbm import CAT_COLS, FEATURE_COLS, NUM_COLS

TRAIN_START_DATE = "2016-01-01"
VAL_START_DATE = "2017-07-31"
VAL_END_DATE = "2017-08-15"
QUANTILES = [0.10, 0.50, 0.90]
MODEL_VERSION = "lgbm_quantile_v1"
MODELS_DIR = Path("artifacts/models") / MODEL_VERSION

SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS predictions;

CREATE TABLE IF NOT EXISTS predictions.val_quantile_forecasts (
    date            DATE             NOT NULL,
    store_nbr       INTEGER          NOT NULL,
    family          TEXT             NOT NULL,
    model_version   TEXT             NOT NULL,
    actual_sales    DOUBLE PRECISION NOT NULL,
    is_dead_series  SMALLINT         NOT NULL,
    q10             DOUBLE PRECISION NOT NULL,
    q50             DOUBLE PRECISION NOT NULL,
    q90             DOUBLE PRECISION NOT NULL,
    interval_width  DOUBLE PRECISION NOT NULL,
    in_interval     SMALLINT         NOT NULL,
    created_at      TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
    PRIMARY KEY (date, store_nbr, family, model_version)
);
"""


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


def write_predictions_to_postgres(pred_df: pd.DataFrame) -> None:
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
                (MODEL_VERSION,),
            )
            with cur.copy(copy_in_sql) as copy:
                copy.write(csv_buffer.getvalue())
        conn.commit()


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

        pred_log = np.clip(model.predict(X_val), a_min=0.0, a_max=None)
        preds_raw[q] = np.where(is_dead_val, 0.0, np.expm1(pred_log))

    # Enforce monotonic quantiles: q10 <= q50 <= q90
    q10 = np.minimum(preds_raw[0.10], preds_raw[0.50])
    q50 = preds_raw[0.50]
    q90 = np.maximum(preds_raw[0.90], preds_raw[0.50])

    metrics = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_start_date": TRAIN_START_DATE,
        "val_start_date": VAL_START_DATE,
        "val_end_date": VAL_END_DATE,
        "feature_cols": FEATURE_COLS,
        "cat_cols": CAT_COLS,
        "rmsle_q50": round(rmsle(y_val_raw, q50), 5),
        "pinball_q10": round(pinball_loss(y_val_raw, q10, quantile=0.10), 4),
        "pinball_q50": round(pinball_loss(y_val_raw, q50, quantile=0.50), 4),
        "pinball_q90": round(pinball_loss(y_val_raw, q90, quantile=0.90), 4),
        "coverage_80": round(interval_coverage(y_val_raw, q10, q90), 4),
    }

    metadata_path = MODELS_DIR / "metadata.json"
    metadata_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"3. Saved run metadata -> {metadata_path}")

    actual_r = np.round(y_val_raw, 4)
    q10_r = np.round(q10, 4)
    q50_r = np.round(q50, 4)
    q90_r = np.round(q90, 4)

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

    print("4. Writing validation predictions to predictions.val_quantile_forecasts...")
    write_predictions_to_postgres(pred_df)
    print(f"   Inserted {len(pred_df):,} rows (version={MODEL_VERSION}).")
    print("\n=== SAVED METRICS ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    run()