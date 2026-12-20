from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from src.config import get_psycopg_conninfo
from src.metrics import interval_coverage, pinball_loss, rmsle, signed_bias, wape

TRAIN_START_DATE = "2016-01-01"
VAL_START_DATE = "2017-07-31"
MODEL_ORDER = ["lgbm_quantile_v1", "lgbm_mondrian_cqr_v2", "xgb_quantile_v1"]
OUTPUT_CSV = Path("reports/metrics_summary.csv")


def fetch_seasonal_naive_mae(
    train_start: str = TRAIN_START_DATE,
    val_start: str = VAL_START_DATE,
    seasonality: int = 7,
) -> float:
    """Compute global in-sample seasonal-naive MAE (m=7) strictly on the training window."""
    query = """
    WITH lagged AS (
        SELECT
            sales,
            LAG(sales, %s) OVER (PARTITION BY store_nbr, family ORDER BY date) AS sales_lag_m
        FROM features.training_panel
        WHERE date >= %s::date AND date < %s::date
    )
    SELECT AVG(ABS(sales - sales_lag_m))::double precision
    FROM lagged
    WHERE sales_lag_m IS NOT NULL;
    """
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(query, (seasonality, train_start, val_start))
            (naive_mae,) = cur.fetchone()
    if naive_mae is None or naive_mae == 0.0:
        raise ValueError("Invalid in-sample seasonal-naive MAE denominator.")
    return float(naive_mae)


def fetch_predictions(model_version: str) -> pd.DataFrame:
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


def run() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    naive_mae = fetch_seasonal_naive_mae()
    print(f"In-sample seasonal-naive MAE (m=7, {TRAIN_START_DATE} to < {VAL_START_DATE}): {naive_mae:.4f}\n")

    records: list[dict[str, object]] = []
    for version in MODEL_ORDER:
        df = fetch_predictions(version)
        if df.empty:
            continue

        y = df["actual_sales"].to_numpy(dtype=np.float64)
        q10 = df["q10"].to_numpy(dtype=np.float64)
        q50 = df["q50"].to_numpy(dtype=np.float64)
        q90 = df["q90"].to_numpy(dtype=np.float64)
        w = df["interval_width"].to_numpy(dtype=np.float64)

        forecast_mae = float(np.mean(np.abs(y - q50)))
        records.append(
            {
                "model_version": version,
                "wape_pct": round(wape(y, q50) * 100, 2),
                "bias_pct": round(signed_bias(y, q50) * 100, 2),
                "mase": round(forecast_mae / naive_mae, 4),
                "rmsle_q50": round(rmsle(y, q50), 5),
                "pinball_q10": round(pinball_loss(y, q10, quantile=0.10), 4),
                "pinball_q50": round(pinball_loss(y, q50, quantile=0.50), 4),
                "pinball_q90": round(pinball_loss(y, q90, quantile=0.90), 4),
                "coverage_80_pct": round(interval_coverage(y, q10, q90) * 100, 2),
                "mean_width": round(float(np.mean(w)), 2),
            }
        )

    summary_df = pd.DataFrame(records)
    summary_df.to_csv(OUTPUT_CSV, index=False)

    print("=== HEADLINE METRICS SUMMARY ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved -> {OUTPUT_CSV}")


if __name__ == "__main__":
    run()