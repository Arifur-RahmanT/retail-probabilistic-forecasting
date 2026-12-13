-- ============================================================================
-- 1. DENSE CALENDAR SPINE (Every calendar day from 2013-01-01 to 2017-08-15)
-- ============================================================================
DROP TABLE IF EXISTS staging.calendar CASCADE;

CREATE TABLE staging.calendar AS
WITH date_series AS (
    SELECT generate_series('2013-01-01'::date, '2017-08-15'::date, '1 day'::interval)::date AS date
),
raw_oil_joined AS (
    SELECT
        d.date,
        o.dcoilwtico AS oil_raw,
        COUNT(o.dcoilwtico) OVER (ORDER BY d.date) AS oil_grp
    FROM date_series d
    LEFT JOIN raw.oil o ON d.date = o.date
),
national_holidays AS (
    SELECT
        date,
        BOOL_OR(type IN ('Holiday', 'Transfer', 'Additional', 'Bridge') AND NOT transferred) AS is_national_holiday,
        BOOL_OR(type = 'Work Day') AS is_makeup_workday,
        STRING_AGG(DISTINCT description, ' | ') FILTER (WHERE NOT transferred) AS holiday_names
    FROM raw.holidays_events
    WHERE locale = 'National'
    GROUP BY date
)
SELECT
    r.date,
    EXTRACT(ISODOW FROM r.date)::int AS day_of_week,
    EXTRACT(DAY FROM r.date)::int AS day_of_month,
    EXTRACT(MONTH FROM r.date)::int AS month,
    EXTRACT(YEAR FROM r.date)::int AS year,
    (EXTRACT(ISODOW FROM r.date) IN (6, 7)) AS is_weekend,
    (EXTRACT(DAY FROM r.date) = 15 OR r.date = (DATE_TRUNC('month', r.date) + INTERVAL '1 month - 1 day')::date) AS is_payday,
    COALESCE(
        FIRST_VALUE(r.oil_raw) OVER (PARTITION BY r.oil_grp ORDER BY r.date),
        (SELECT dcoilwtico FROM raw.oil WHERE dcoilwtico IS NOT NULL ORDER BY date ASC LIMIT 1)
    ) AS oil_price_ffill,
    COALESCE(nh.is_national_holiday, FALSE) AS is_national_holiday,
    COALESCE(nh.is_makeup_workday, FALSE) AS is_makeup_workday,
    nh.holiday_names
FROM raw_oil_joined r
LEFT JOIN national_holidays nh ON r.date = nh.date;

ALTER TABLE staging.calendar ADD PRIMARY KEY (date);