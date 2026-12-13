import pandas as pd
import psycopg
from src.config import get_psycopg_conninfo


def fetch_df(conn: psycopg.Connection, query: str) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(query)
        rows = cur.fetchall()
        cols = [desc[0] for desc in cur.description]
    return pd.DataFrame(rows, columns=cols)


def run_eda() -> None:
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        # 1. Zero-inflation and tail behavior across top & intermittent families
        family_stats_sql = """
        SELECT
            family,
            ROUND(AVG(sales)::numeric, 2) AS mean_sales,
            ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY sales)::numeric, 2) AS p50_sales,
            ROUND(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY sales)::numeric, 2) AS p95_sales,
            ROUND((100.0 * AVG(CASE WHEN sales = 0 THEN 1.0 ELSE 0.0 END))::numeric, 1) AS zero_pct
        FROM staging.sales_panel
        GROUP BY family
        ORDER BY mean_sales DESC;
        """
        df_family = fetch_df(conn, family_stats_sql)

        # 2. Series-level intermittency classification across all 1,782 store-family pairs
        series_regime_sql = """
        WITH series_zeros AS (
            SELECT
                store_nbr,
                family,
                AVG(CASE WHEN sales = 0 THEN 1.0 ELSE 0.0 END) AS zero_rate
            FROM staging.sales_panel
            GROUP BY store_nbr, family
        )
        SELECT
            CASE
                WHEN zero_rate = 1.0 THEN '1_dead_series (100% zeros)'
                WHEN zero_rate >= 0.50 THEN '2_intermittent (50%-99% zeros)'
                WHEN zero_rate >= 0.10 THEN '3_lumpy (10%-49% zeros)'
                ELSE '4_continuous (<10% zeros)'
            END AS demand_regime,
            COUNT(*) AS n_series,
            ROUND((100.0 * COUNT(*) / SUM(COUNT(*)) OVER ())::numeric, 1) AS pct_of_series
        FROM series_zeros
        GROUP BY 1
        ORDER BY 1;
        """
        df_regimes = fetch_df(conn, series_regime_sql)

        # 3. Calendar lift: Weekend, Payday, and National Holiday effects
        calendar_lift_sql = """
        SELECT
            c.is_weekend,
            c.is_payday,
            c.is_national_holiday,
            COUNT(DISTINCT c.date) AS n_days,
            ROUND(AVG(p.sales)::numeric, 2) AS avg_sales_per_cell
        FROM staging.sales_panel p
        JOIN staging.calendar c ON p.date = c.date
        GROUP BY c.is_weekend, c.is_payday, c.is_national_holiday
        ORDER BY avg_sales_per_cell DESC;
        """
        df_lift = fetch_df(conn, calendar_lift_sql)

    print("\n=== 1. TOP 10 & BOTTOM 5 PRODUCT FAMILIES (MEAN, MEDIAN, P95, ZERO %) ===")
    print(df_family.head(10).to_string(index=False))
    print("...")
    print(df_family.tail(5).to_string(index=False))

    print("\n=== 2. DEMAND REGIME DISTRIBUTION ACROSS ALL 1,782 STORE-FAMILY SERIES ===")
    print(df_regimes.to_string(index=False))

    print("\n=== 3. CALENDAR LIFT (WEEKEND vs PAYDAY vs NATIONAL HOLIDAY) ===")
    print(df_lift.to_string(index=False))


if __name__ == "__main__":
    run_eda()