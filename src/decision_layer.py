from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from src.config import get_psycopg_conninfo

MODEL_VERSION = "lgbm_mondrian_cqr_v2"
OUTPUT_CSV = Path("reports/decision_layer_summary.csv")

# Clearly labeled ASSUMED cost parameters (illustrative simulation only —
# Corporación Favorita does not provide unit price, cost, or stock data).
ASSUMED_HOLDING_COST_PER_UNIT = 1.0
ASSUMED_STOCKOUT_COST_PER_UNIT = 4.0  # 4:1 shortage-to-holding ratio


def fetch_forecasts(model_version: str = MODEL_VERSION) -> pd.DataFrame:
    query = """
    SELECT date, store_nbr, family, actual_sales, q10, q50, q90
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


def evaluate_policy(
    df: pd.DataFrame,
    plan_col: str,
    policy_label: str,
    holding_cost: float = ASSUMED_HOLDING_COST_PER_UNIT,
    stockout_cost: float = ASSUMED_STOCKOUT_COST_PER_UNIT,
) -> dict[str, object]:
    actual = df["actual_sales"].to_numpy(dtype=np.float64)
    planned = df[plan_col].to_numpy(dtype=np.float64)
    median = df["q50"].to_numpy(dtype=np.float64)

    shortfall = np.maximum(actual - planned, 0.0)
    overstock = np.maximum(planned - actual, 0.0)
    stockout_event = (actual > planned) & (actual > 0.0)

    total_actual = float(np.sum(actual))
    fill_rate = 1.0 - (float(np.sum(shortfall)) / total_actual) if total_actual > 0 else 1.0
    extra_vs_median = float(np.sum(planned - median))
    sim_cost = float(np.sum(overstock) * holding_cost + np.sum(shortfall) * stockout_cost)

    return {
        "policy": policy_label,
        "plan_quantile": plan_col,
        "stockout_days_pct": round(float(np.mean(stockout_event)) * 100, 2),
        "fill_rate_pct": round(fill_rate * 100, 2),
        "unmet_units": round(float(np.sum(shortfall)), 1),
        "overstock_units": round(float(np.sum(overstock)), 1),
        "extra_units_vs_q50": round(extra_vs_median, 1),
        "assumed_total_cost": round(sim_cost, 1),
    }


def run() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = fetch_forecasts(MODEL_VERSION)
    if df.empty:
        raise SystemExit(f"No forecasts found for model_version='{MODEL_VERSION}'.")

    policies = [
        evaluate_policy(df, "q50", "Median Planning (q50)"),
        evaluate_policy(df, "q90", "Upper-Quantile Planning (q90)"),
    ]
    summary_df = pd.DataFrame(policies)
    summary_df.to_csv(OUTPUT_CSV, index=False)

    print(f"=== DECISION LAYER SIMULATION ({MODEL_VERSION}, {len(df):,} store-family-days) ===")
    print(
        f"ASSUMED costs (no real cost data in dataset): "
        f"holding={ASSUMED_HOLDING_COST_PER_UNIT:.1f}/unit, "
        f"stockout={ASSUMED_STOCKOUT_COST_PER_UNIT:.1f}/unit\n"
    )
    print(summary_df.to_string(index=False))
    print(f"\nSaved -> {OUTPUT_CSV}")


if __name__ == "__main__":
    run()