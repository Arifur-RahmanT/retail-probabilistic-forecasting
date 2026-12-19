import json
from pathlib import Path

import joblib
import psycopg
import pytest

from src.config import get_psycopg_conninfo

EXPECTED_ROW_COUNT = 28_512
EXPECTED_DATES = 16
EXPECTED_MIN_DATE = "2017-07-31"
EXPECTED_MAX_DATE = "2017-08-15"

MODEL_SPECS: dict[str, list[str]] = {
    "lgbm_quantile_v1": ["lgbm_q10.joblib", "lgbm_q50.joblib", "lgbm_q90.joblib"],
    "xgb_quantile_v1": ["xgb_q10.joblib", "xgb_q50.joblib", "xgb_q90.joblib"],
    "lgbm_mondrian_cqr_v2": ["lgbm_q10.joblib", "lgbm_q50.joblib", "lgbm_q90.joblib"],
}
MODEL_VERSIONS = list(MODEL_SPECS.keys())
MODEL_ARTIFACTS = [
    (version, filename)
    for version, files in MODEL_SPECS.items()
    for filename in files
]


@pytest.fixture(scope="module")
def db_conn():
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        yield conn


@pytest.mark.parametrize("model_version", MODEL_VERSIONS)
def test_predictions_row_count_and_date_window(db_conn, model_version):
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
            (model_version,),
        )
        row_count, distinct_dates, min_date, max_date = cur.fetchone()

    assert row_count == EXPECTED_ROW_COUNT, f"[{model_version}] Expected {EXPECTED_ROW_COUNT}, got {row_count}"
    assert distinct_dates == EXPECTED_DATES, f"[{model_version}] Expected {EXPECTED_DATES} dates, got {distinct_dates}"
    assert min_date == EXPECTED_MIN_DATE
    assert max_date == EXPECTED_MAX_DATE


@pytest.mark.parametrize("model_version", MODEL_VERSIONS)
def test_no_null_forecasts(db_conn, model_version):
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
            (model_version,),
        )
        (null_count,) = cur.fetchone()

    assert null_count == 0, f"[{model_version}] Found {null_count} rows with NULL values"


@pytest.mark.parametrize("model_version", MODEL_VERSIONS)
def test_no_quantile_crossing(db_conn, model_version):
    with db_conn.cursor() as cur:
        cur.execute(
            """
            SELECT COUNT(*)
            FROM predictions.val_quantile_forecasts
            WHERE model_version = %s
              AND (q10 > q50 OR q50 > q90);
            """,
            (model_version,),
        )
        (crossing_count,) = cur.fetchone()

    assert crossing_count == 0, f"[{model_version}] Found {crossing_count} quantile crossing rows"


@pytest.mark.parametrize("model_version", MODEL_VERSIONS)
def test_non_negative_forecasts_and_dead_series_zero(db_conn, model_version):
    with db_conn.cursor() as cur:
        cur.execute(
            """
            SELECT COUNT(*)
            FROM predictions.val_quantile_forecasts
            WHERE model_version = %s
              AND (q10 < 0 OR q50 < 0 OR q90 < 0 OR interval_width < 0);
            """,
            (model_version,),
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
            (model_version,),
        )
        (nonzero_dead_count,) = cur.fetchone()

    assert negative_count == 0, f"[{model_version}] Found {negative_count} negative forecast rows"
    assert nonzero_dead_count == 0, f"[{model_version}] Found {nonzero_dead_count} non-zero dead series forecasts"


@pytest.mark.parametrize("model_version", MODEL_VERSIONS)
def test_interval_width_and_flag_consistency(db_conn, model_version):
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
            (model_version,),
        )
        (mismatch_count,) = cur.fetchone()

    assert mismatch_count == 0, f"[{model_version}] Found {mismatch_count} inconsistent interval_width/in_interval rows"


@pytest.mark.parametrize("model_version,filename", MODEL_ARTIFACTS)
def test_saved_joblib_models_load_cleanly(model_version, filename):
    model_path = Path("artifacts/models") / model_version / filename
    assert model_path.is_file(), f"Missing model artifact: {model_path}"

    model = joblib.load(model_path)
    assert hasattr(model, "predict"), f"Loaded object {model_path} has no predict method"


@pytest.mark.parametrize("model_version", MODEL_VERSIONS)
def test_metadata_manifest_is_valid(model_version):
    metadata_path = Path("artifacts/models") / model_version / "metadata.json"
    assert metadata_path.is_file(), f"Missing metadata manifest: {metadata_path}"

    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert meta["model_version"] == model_version
    assert "rmsle_q50" in meta and "coverage_80" in meta
    assert len(meta["feature_cols"]) > 0

    if model_version == "lgbm_mondrian_cqr_v2":
        assert "q_hats_log1p" in meta and len(meta["q_hats_log1p"]) == 4