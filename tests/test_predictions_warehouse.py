import json
from pathlib import Path

import joblib
import psycopg
import pytest

from src.config import get_psycopg_conninfo

MODEL_VERSION = "lgbm_quantile_v1"
MODELS_DIR = Path("artifacts/models") / MODEL_VERSION
EXPECTED_ROW_COUNT = 28_512
EXPECTED_DATES = 16
EXPECTED_MODELS = ["lgbm_q10.joblib", "lgbm_q50.joblib", "lgbm_q90.joblib"]


@pytest.fixture(scope="module")
def db_conn():
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        yield conn


def test_predictions_row_count_and_date_window(db_conn):
    with db_conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                COUNT(*),
                COUNT(DISTINCT date),
                MIN(date)::text,
                MAX(date)::text
            FROM predictions.val_quantile_forecasts
            WHERE model_version = %s;
            """,
            (MODEL_VERSION,),
        )
        row_count, distinct_dates, min_date, max_date = cur.fetchone()

    assert row_count == EXPECTED_ROW_COUNT, f"Expected {EXPECTED_ROW_COUNT}, got {row_count}"
    assert distinct_dates == EXPECTED_DATES, f"Expected {EXPECTED_DATES} dates, got {distinct_dates}"
    assert min_date == "2017-07-31"
    assert max_date == "2017-08-15"


def test_no_null_forecasts(db_conn):
    with db_conn.cursor() as cur:
        cur.execute(
            """
            SELECT COUNT(*)
            FROM predictions.val_quantile_forecasts
            WHERE model_version = %s
              AND (
                  actual_sales IS NULL
                  OR q10 IS NULL
                  OR q50 IS NULL
                  OR q90 IS NULL
                  OR interval_width IS NULL
                  OR in_interval IS NULL
              );
            """,
            (MODEL_VERSION,),
        )
        (null_count,) = cur.fetchone()

    assert null_count == 0, f"Found {null_count} rows with NULL values"


def test_no_quantile_crossing(db_conn):
    with db_conn.cursor() as cur:
        cur.execute(
            """
            SELECT COUNT(*)
            FROM predictions.val_quantile_forecasts
            WHERE model_version = %s
              AND (q10 > q50 OR q50 > q90);
            """,
            (MODEL_VERSION,),
        )
        (crossing_count,) = cur.fetchone()

    assert crossing_count == 0, f"Found {crossing_count} quantile crossing rows"


def test_non_negative_forecasts_and_dead_series_zero(db_conn):
    with db_conn.cursor() as cur:
        cur.execute(
            """
            SELECT COUNT(*)
            FROM predictions.val_quantile_forecasts
            WHERE model_version = %s
              AND (q10 < 0 OR q50 < 0 OR q90 < 0 OR interval_width < 0);
            """,
            (MODEL_VERSION,),
        )
        (negative_count,) = cur.fetchone()

        cur.execute(
            """
            SELECT COUNT(*)
            FROM predictions.val_quantile_forecasts
            WHERE model_version = %s
              AND is_dead_series = 1
              AND (q10 <> 0 OR q50 <> 0 OR q90 <> 0);
            """,
            (MODEL_VERSION,),
        )
        (nonzero_dead_count,) = cur.fetchone()

    assert negative_count == 0, f"Found {negative_count} negative forecast rows"
    assert nonzero_dead_count == 0, f"Found {nonzero_dead_count} non-zero dead series forecasts"


def test_interval_width_and_flag_consistency(db_conn):
    with db_conn.cursor() as cur:
        cur.execute(
            """
            SELECT COUNT(*)
            FROM predictions.val_quantile_forecasts
            WHERE model_version = %s
              AND (
                  ABS(interval_width - (q90 - q10)) > 1e-3
                  OR in_interval <> CASE WHEN actual_sales BETWEEN q10 AND q90 THEN 1 ELSE 0 END
              );
            """,
            (MODEL_VERSION,),
        )
        (mismatch_count,) = cur.fetchone()

    assert mismatch_count == 0, f"Found {mismatch_count} inconsistent interval_width/in_interval rows"


@pytest.mark.parametrize("filename", EXPECTED_MODELS)
def test_saved_joblib_models_load_cleanly(filename):
    model_path = MODELS_DIR / filename
    assert model_path.is_file(), f"Missing model artifact: {model_path}"

    model = joblib.load(model_path)
    assert hasattr(model, "predict"), f"Loaded object {filename} has no predict method"


def test_metadata_manifest_is_valid():
    metadata_path = MODELS_DIR / "metadata.json"
    assert metadata_path.is_file(), f"Missing metadata manifest: {metadata_path}"

    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert meta["model_version"] == MODEL_VERSION
    assert "rmsle_q50" in meta and "coverage_80" in meta
    assert len(meta["feature_cols"]) > 0