import psycopg
from src.config import get_psycopg_conninfo


def test_lag16_and_roll7_exact_alignment() -> None:
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT sales_lag_16, sales_roll7_mean_lag16
                FROM features.training_panel
                WHERE store_nbr = 1 AND family = 'GROCERY I' AND date = DATE '2017-08-01';
                """
            )
            lag16, roll7 = cur.fetchone()

            cur.execute(
                """
                SELECT sales
                FROM staging.sales_panel
                WHERE store_nbr = 1 AND family = 'GROCERY I' AND date = DATE '2017-07-16';
                """
            )
            actual_t_minus_16 = cur.fetchone()[0]

            cur.execute(
                """
                SELECT AVG(sales)
                FROM staging.sales_panel
                WHERE store_nbr = 1
                  AND family = 'GROCERY I'
                  AND date BETWEEN DATE '2017-07-10' AND DATE '2017-07-16';
                """
            )
            actual_roll7 = cur.fetchone()[0]

            assert lag16 == actual_t_minus_16
            assert abs(roll7 - actual_roll7) < 1e-6


def test_no_nulls_after_warmup_and_dead_series_count() -> None:
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*)
                FROM features.training_panel
                WHERE date >= DATE '2013-02-13'
                  AND (
                      sales_lag_16 IS NULL
                      OR sales_roll7_mean_lag16 IS NULL
                      OR sales_roll28_mean_lag16 IS NULL
                      OR oil_lag_16 IS NULL
                  );
                """
            )
            null_rows = cur.fetchone()[0]
            assert null_rows == 0

            cur.execute(
                """
                SELECT COUNT(DISTINCT (store_nbr, family))
                FROM features.training_panel
                WHERE is_dead_series = 1;
                """
            )
            n_dead = cur.fetchone()[0]
            assert n_dead == 53