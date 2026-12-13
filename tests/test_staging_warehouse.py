from datetime import date
import psycopg
from src.config import get_psycopg_conninfo


def test_staging_calendar_complete_and_no_null_oil() -> None:
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*),
                    MIN(date),
                    MAX(date),
                    SUM(CASE WHEN oil_price_ffill IS NULL THEN 1 ELSE 0 END)
                FROM staging.calendar;
                """
            )
            n_days, min_date, max_date, null_oil_count = cur.fetchone()
            assert n_days == 1688
            assert min_date == date(2013, 1, 1)
            assert max_date == date(2017, 8, 15)
            assert null_oil_count == 0


def test_staging_sales_panel_dense_grid_and_christmas_zeros() -> None:
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*),
                    SUM(CASE WHEN sales IS NULL OR onpromotion IS NULL OR store_transactions IS NULL THEN 1 ELSE 0 END)
                FROM staging.sales_panel;
                """
            )
            total_rows, null_metric_rows = cur.fetchone()
            assert total_rows == 3008016
            assert null_metric_rows == 0

            cur.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(sales), 0.0)
                FROM staging.sales_panel
                WHERE date = DATE '2016-12-25';
                """
            )
            xmas_rows, xmas_sales = cur.fetchone()
            assert xmas_rows == 1782  # 54 stores x 33 families
            assert xmas_sales == 0.0