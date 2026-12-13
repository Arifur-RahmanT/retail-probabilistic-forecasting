from datetime import date
import psycopg
from src.config import get_psycopg_conninfo


def test_raw_table_row_counts() -> None:
    expected_counts = {
        "stores": 54,
        "oil": 1218,
        "holidays_events": 350,
        "transactions": 83488,
        "sales_train": 3000888,
    }
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            for table, expected in expected_counts.items():
                cur.execute(f"SELECT COUNT(*) FROM raw.{table};")
                actual = cur.fetchone()[0]
                assert actual == expected, f"raw.{table}: expected {expected}, got {actual}"


def test_sales_train_date_range_and_non_negative() -> None:
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT MIN(date), MAX(date), MIN(sales), COUNT(DISTINCT store_nbr), COUNT(DISTINCT family)
                FROM raw.sales_train;
                """
            )
            min_date, max_date, min_sales, n_stores, n_families = cur.fetchone()
            assert min_date == date(2013, 1, 1)
            assert max_date == date(2017, 8, 15)
            assert min_sales >= 0.0
            assert n_stores == 54
            assert n_families == 33