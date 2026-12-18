-- ============================================================================
-- FEATURE STORE: Leak-Free 16-Day Horizon Feature Matrix (features.training_panel)
-- ============================================================================
DROP TABLE IF EXISTS features.training_panel CASCADE;

CREATE TABLE features.training_panel AS
WITH base AS (
    SELECT
        p.date,
        p.store_nbr,
        p.family,
        p.city,
        p.state,
        p.store_type,
        p.store_cluster,
        p.sales,
        LN(1.0 + p.sales) AS log1p_sales,
        p.onpromotion,
        p.store_transactions,
        c.day_of_week,
        c.day_of_month,
        c.month,
        c.year,
        c.is_weekend::int AS is_weekend,
        c.is_payday::int AS is_payday,
        c.is_national_holiday::int AS is_national_holiday,
        c.is_makeup_workday::int AS is_makeup_workday,
        c.oil_price_ffill,
        -- Cyclical encodings for day-of-week (period=7) and day-of-year (period=365.25)
        SIN(2.0 * PI() * c.day_of_week / 7.0) AS dow_sin,
        COS(2.0 * PI() * c.day_of_week / 7.0) AS dow_cos,
        SIN(2.0 * PI() * EXTRACT(DOY FROM p.date) / 365.25) AS doy_sin,
        COS(2.0 * PI() * EXTRACT(DOY FROM p.date) / 365.25) AS doy_cos,
        -- Identify permanently inactive (100% zero) store-family pairs
        (MAX(p.sales) OVER (PARTITION BY p.store_nbr, p.family) = 0.0)::int AS is_dead_series
    FROM staging.sales_panel p
    JOIN staging.calendar c ON p.date = c.date
)
SELECT
    date,
    store_nbr,
    family,
    city,
    state,
    store_type,
    store_cluster,
    sales,
    log1p_sales,
    is_dead_series,

    -- Known-in-advance Calendar & Promotion Features
    day_of_week,
    day_of_month,
    month,
    year,
    is_weekend,
    is_payday,
    is_national_holiday,
    is_makeup_workday,
    dow_sin,
    dow_cos,
    doy_sin,
    doy_cos,
    onpromotion,
    LAG(onpromotion, 1) OVER w AS onpromotion_lag_1,
    LAG(onpromotion, 7) OVER w AS onpromotion_lag_7,
    AVG(onpromotion) OVER (
        PARTITION BY store_nbr, family ORDER BY date
        ROWS BETWEEN 7 PRECEDING AND CURRENT ROW
    ) AS onpromotion_roll7_mean,

    -- Leak-Free Oil Momentum (shifted by 16 days so only pre-forecast oil is used)
    LAG(oil_price_ffill, 16) OVER w AS oil_lag_16,
    (LAG(oil_price_ffill, 16) OVER w - LAG(oil_price_ffill, 30) OVER w) AS oil_diff_16_30,

    -- Leak-Free Autoregressive Sales Lags (minimum lag = 16 days)
    LAG(sales, 16) OVER w AS sales_lag_16,
    LAG(sales, 17) OVER w AS sales_lag_17,
    LAG(sales, 21) OVER w AS sales_lag_21,
    LAG(sales, 28) OVER w AS sales_lag_28,
    LAG(sales, 35) OVER w AS sales_lag_35,

    -- Leak-Free Rolling Volatility & Trend Windows (ending at t-16)
    AVG(sales) OVER (
        PARTITION BY store_nbr, family ORDER BY date
        ROWS BETWEEN 22 PRECEDING AND 16 PRECEDING
    ) AS sales_roll7_mean_lag16,
    STDDEV_SAMP(sales) OVER (
        PARTITION BY store_nbr, family ORDER BY date
        ROWS BETWEEN 22 PRECEDING AND 16 PRECEDING
    ) AS sales_roll7_std_lag16,
    AVG(sales) OVER (
        PARTITION BY store_nbr, family ORDER BY date
        ROWS BETWEEN 43 PRECEDING AND 16 PRECEDING
    ) AS sales_roll28_mean_lag16,
    STDDEV_SAMP(sales) OVER (
        PARTITION BY store_nbr, family ORDER BY date
        ROWS BETWEEN 43 PRECEDING AND 16 PRECEDING
    ) AS sales_roll28_std_lag16,
    AVG(CASE WHEN sales = 0 THEN 1.0 ELSE 0.0 END) OVER (
        PARTITION BY store_nbr, family ORDER BY date
        ROWS BETWEEN 43 PRECEDING AND 16 PRECEDING
    ) AS zero_rate_roll28_lag16,

    -- Leak-Free Store Foot-Traffic Lags (ending at t-16)
    LAG(store_transactions, 16) OVER w AS tx_lag_16,
    AVG(store_transactions) OVER (
        PARTITION BY store_nbr, family ORDER BY date
        ROWS BETWEEN 22 PRECEDING AND 16 PRECEDING
    ) AS tx_roll7_mean_lag16
FROM base
WINDOW w AS (PARTITION BY store_nbr, family ORDER BY date);

ALTER TABLE features.training_panel ADD PRIMARY KEY (date, store_nbr, family);
CREATE INDEX idx_features_date ON features.training_panel (date);