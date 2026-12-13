from io import StringIO
import pandas as pd
import psycopg

from src.config import RAW_DATA_DIR, get_psycopg_conninfo
from src.validate_raw import validate_all

TABLE_FILES = {
    "stores": "stores.csv",
    "oil": "oil.csv",
    "holidays_events": "holidays_events.csv",
    "transactions": "transactions.csv",
    "sales_train": "train.csv",
}


def load_csvs() -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for table_name, filename in TABLE_FILES.items():
        path = RAW_DATA_DIR / filename
        parse_dates = ["date"] if table_name != "stores" else None
        df = pd.read_csv(path, parse_dates=parse_dates)
        frames[table_name] = df
    return frames


def copy_dataframe(cur: psycopg.Cursor, table_name: str, df: pd.DataFrame) -> None:
    cols = ", ".join(df.columns)
    cur.execute(f"TRUNCATE TABLE raw.{table_name};")

    buffer = StringIO()
    df.to_csv(buffer, index=False, header=False, date_format="%Y-%m-%d")
    buffer.seek(0)

    copy_sql = f"COPY raw.{table_name} ({cols}) FROM STDIN WITH (FORMAT CSV, NULL '')"
    with cur.copy(copy_sql) as copy:
        while chunk := buffer.read(65536):
            copy.write(chunk)


def run_ingestion() -> None:
    print("1. Reading raw CSV files...")
    frames = load_csvs()

    print("2. Validating data contracts with Pandera...")
    validate_all(frames)

    print("3. Bulk loading into PostgreSQL raw schema via COPY...")
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            for table_name, df in frames.items():
                copy_dataframe(cur, table_name, df)
                cur.execute(f"SELECT COUNT(*) FROM raw.{table_name};")
                count = cur.fetchone()[0]
                print(f"[DB] raw.{table_name}: {count:,} rows loaded")
        conn.commit()
    print("Ingestion complete!")


if __name__ == "__main__":
    run_ingestion()