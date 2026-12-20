import numpy as np
import pandas as pd
import psycopg
import pytest

from src.config import get_psycopg_conninfo
from src.metrics import mase, signed_bias, wape

HORIZON_DAYS = 16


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


def _build_leak_free_features(df: pd.DataFrame, horizon: int = HORIZON_DAYS) -> pd.DataFrame:
    """Reference implementation mirroring features.training_panel lag & shift-before-rolling contract."""
    out = df.sort_values(["store_nbr", "family", "date"]).copy()
    grp = out.groupby(["store_nbr", "family"], sort=False)

    shifted_sales = grp["sales"].shift(horizon)
    out["sales_lag_16"] = shifted_sales
    out["sales_lag_21"] = grp["sales"].shift(21)
    out["sales_roll7_mean_lag16"] = (
        shifted_sales.groupby([out["store_nbr"], out["family"]], sort=False)
        .rolling(window=7, min_periods=1)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )
    out["tx_lag_16"] = grp["transactions"].shift(horizon)
    out["oil_lag_16"] = grp["oil_price"].shift(horizon)
    return out


def _make_synthetic_panel() -> pd.DataFrame:
    dates = pd.date_range("2017-01-01", periods=60, freq="D")
    rng = np.random.default_rng(42)
    rows = []
    for store_nbr in (1, 2):
        for family in ("GROCERY I", "BEVERAGES"):
            for d in dates:
                rows.append(
                    {
                        "date": d,
                        "store_nbr": store_nbr,
                        "family": family,
                        "sales": float(rng.integers(5, 100)),
                        "transactions": float(rng.integers(50, 500)),
                        "oil_price": float(rng.uniform(45.0, 55.0)),
                    }
                )
    return pd.DataFrame(rows)


def test_changing_future_values_does_not_change_past_features() -> None:
    """Mutating target/exogenous values on or after cutoff must not alter features <= cutoff."""
    df_orig = _make_synthetic_panel()
    cutoff = pd.Timestamp("2017-02-10")

    df_mutated = df_orig.copy()
    future_mask = df_mutated["date"] >= cutoff
    df_mutated.loc[future_mask, "sales"] = 999_999.0
    df_mutated.loc[future_mask, "transactions"] = 999_999.0
    df_mutated.loc[future_mask, "oil_price"] = 999_999.0

    feat_orig = _build_leak_free_features(df_orig)
    feat_mutated = _build_leak_free_features(df_mutated)

    past_orig = feat_orig[feat_orig["date"] <= cutoff].reset_index(drop=True)
    past_mutated = feat_mutated[feat_mutated["date"] <= cutoff].reset_index(drop=True)

    feature_cols = [
        "sales_lag_16",
        "sales_lag_21",
        "sales_roll7_mean_lag16",
        "tx_lag_16",
        "oil_lag_16",
    ]
    pd.testing.assert_frame_equal(
        past_orig[feature_cols],
        past_mutated[feature_cols],
        check_exact=True,
    )


def test_headline_metrics_correctness() -> None:
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 36.0])

    assert wape(y_true, y_pred) == pytest.approx(10.0 / 60.0)
    assert signed_bias(y_true, y_pred) == pytest.approx(6.0 / 60.0)

    y_train = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 12.0, 12.0, 12.0])
    assert mase(y_true, y_pred, y_train, seasonality=7) == pytest.approx((10.0 / 3.0) / 2.0)


def test_metrics_handle_zero_denominators() -> None:
    zeros = np.zeros(5)
    preds = np.ones(5)
    assert np.isnan(wape(zeros, preds))
    assert np.isnan(signed_bias(zeros, preds))
    assert np.isnan(mase(zeros, preds, np.zeros(14), seasonality=7))