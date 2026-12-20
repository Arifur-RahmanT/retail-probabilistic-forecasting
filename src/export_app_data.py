from pathlib import Path

import pandas as pd
import psycopg

from src.config import get_psycopg_conninfo

APP_DATA_DIR = Path("app/data")
REPORTS_DIR = Path("reports")


def export_val_forecasts() -> None:
    """Export holdout quantile forecasts from PostgreSQL to a compact Parquet file."""
    query = """
    SELECT
        date,
        store_nbr,
        family,
        model_version,
        actual_sales,
        is_dead_series,
        q10,
        q50,
        q90,
        interval_width,
        in_interval
    FROM predictions.val_quantile_forecasts
    ORDER BY model_version, store_nbr, family, date;
    """
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]

    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    for col in ("store_nbr", "is_dead_series", "in_interval"):
        df[col] = df[col].astype("int16")
    for col in ("actual_sales", "q10", "q50", "q90", "interval_width"):
        df[col] = df[col].astype("float32")

    out_path = APP_DATA_DIR / "val_forecasts.parquet"
    df.to_parquet(out_path, index=False, compression="snappy")
    print(f"Exported {len(df):,} rows -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def export_report_csv_to_parquet(csv_name: str, parquet_name: str) -> None:
    src_path = REPORTS_DIR / csv_name
    if not src_path.exists():
        print(f"[Skip] {src_path} not found.")
        return
    df = pd.read_csv(src_path)
    out_path = APP_DATA_DIR / parquet_name
    df.to_parquet(out_path, index=False, compression="snappy")
    print(f"Exported {len(df):,} rows -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def run() -> None:
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    export_val_forecasts()
    export_report_csv_to_parquet("metrics_summary.csv", "metrics_summary.parquet")
    export_report_csv_to_parquet("rolling_backtest_8origins.csv", "rolling_backtest.parquet")
    export_report_csv_to_parquet("decision_layer_summary.csv", "decision_layer.parquet")


if __name__ == "__main__":
    run()