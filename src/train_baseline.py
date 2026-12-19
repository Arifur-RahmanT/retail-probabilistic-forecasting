import numpy as np
import pandas as pd
import psycopg

from src.config import get_psycopg_conninfo
from src.metrics import pinball_loss, rmsle

VAL_START_DATE = "2017-07-31"
VAL_END_DATE = "2017-08-15"


def load_validation_panel() -> pd.DataFrame:
    query = f"""
    SELECT
        date,
        store_nbr,
        family,
        sales,
        is_dead_series,
        sales_lag_16,
        sales_lag_21,
        sales_roll28_mean_lag16
    FROM features.training_panel
    WHERE date BETWEEN DATE '{VAL_START_DATE}' AND DATE '{VAL_END_DATE}'
    ORDER BY date, store_nbr, family;
    """
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]
    return pd.DataFrame(rows, columns=cols)


def evaluate_baselines() -> None:
    df_val = load_validation_panel()
    y_true = df_val["sales"].to_numpy(dtype=np.float64)
    is_dead = df_val["is_dead_series"].to_numpy(dtype=bool)

    print(
        f"Validation window: {VAL_START_DATE} to {VAL_END_DATE} "
        f"({len(df_val):,} rows, {df_val['date'].nunique()} days)"
    )
    print("-" * 68)
    print(f"{'Baseline Model':<28} {'RMSLE':>12} {'Pinball (q50)':>16}")
    print("-" * 68)

    candidates = {
        "naive_lag_16": "sales_lag_16",
        "seasonal_lag_21 (same DOW)": "sales_lag_21",
        "roll28_mean_lag16": "sales_roll28_mean_lag16",
    }

    for label, col in candidates.items():
        y_pred = df_val[col].to_numpy(dtype=np.float64)
        y_pred = np.where(is_dead, 0.0, y_pred)
        score_rmsle = rmsle(y_true, y_pred)
        score_p50 = pinball_loss(y_true, y_pred, quantile=0.50)
        print(f"{label:<28} {score_rmsle:>12.5f} {score_p50:>16.4f}")

    print("-" * 68)


if __name__ == "__main__":
    evaluate_baselines()