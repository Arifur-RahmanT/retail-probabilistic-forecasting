import io
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import psycopg

from src.config import get_psycopg_conninfo
from src.metrics import interval_coverage, pinball_loss, signed_bias, wape
from src.train_quantile_lgbm import CAT_COLS, FEATURE_COLS

TRAIN_START_DATE = "2016-01-01"
HOLDOUT_START_DATE = "2017-07-31"
HORIZON_DAYS = 16
N_ORIGINS = 8
QUANTILES = (0.10, 0.50, 0.90)
ALPHA = 0.20  # Nominal 80% interval [q10, q90]
OUTPUT_CSV = Path("reports/rolling_backtest_8origins.csv")


@dataclass(frozen=True)
class BacktestWindow:
    origin_idx: int
    cal_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def build_rolling_windows(
    holdout_start: str = HOLDOUT_START_DATE,
    n_origins: int = N_ORIGINS,
    horizon_days: int = HORIZON_DAYS,
) -> list[BacktestWindow]:
    """Generate n non-overlapping rolling windows strictly before holdout_start."""
    holdout_ts = pd.Timestamp(holdout_start)
    windows: list[BacktestWindow] = []
    for i in range(n_origins):
        test_end = holdout_ts - pd.Timedelta(days=1 + i * horizon_days)
        test_start = test_end - pd.Timedelta(days=horizon_days - 1)
        cal_start = test_start - pd.Timedelta(days=horizon_days)
        windows.append(
            BacktestWindow(
                origin_idx=n_origins - i,
                cal_start=cal_start,
                test_start=test_start,
                test_end=test_end,
            )
        )
    return sorted(windows, key=lambda w: w.origin_idx)


def load_pre_holdout_panel() -> pd.DataFrame:
    """Stream features.training_panel strictly before HOLDOUT_START_DATE via COPY."""
    select_cols = ["date", "store_nbr", "family", "sales", "log1p_sales", "is_dead_series"] + [
        c for c in FEATURE_COLS if c not in {"store_nbr", "family"}
    ]
    col_sql = ", ".join(select_cols)
    copy_sql = f"""
    COPY (
        SELECT {col_sql}
        FROM features.training_panel
        WHERE date >= DATE '{TRAIN_START_DATE}'
          AND date < DATE '{HOLDOUT_START_DATE}'
        ORDER BY date, store_nbr, family
    ) TO STDOUT WITH (FORMAT CSV, HEADER true);
    """
    buf = io.BytesIO()
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            with cur.copy(copy_sql) as copy:
                for chunk in copy:
                    buf.write(chunk)

    buf.seek(0)
    df = pd.read_csv(buf, parse_dates=["date"])
    for col in CAT_COLS:
        df[col] = df[col].astype("category")
    for col in FEATURE_COLS:
        if col not in CAT_COLS:
            df[col] = df[col].astype(np.float32)
    df["sales"] = df["sales"].astype(np.float64)
    df["log1p_sales"] = df["log1p_sales"].astype(np.float32)
    df["is_dead_series"] = df["is_dead_series"].astype(bool)
    return df


def assign_leak_free_regimes(train_df: pd.DataFrame) -> pd.DataFrame:
    """Classify each (store_nbr, family) strictly from training-window zero rate."""
    stats = (
        train_df.groupby(["store_nbr", "family"], observed=True)["sales"]
        .agg(max_sales="max", zero_rate=lambda s: float((s == 0).mean()))
        .reset_index()
    )
    conds = [
        stats["max_sales"] == 0,
        stats["zero_rate"] >= 0.50,
        stats["zero_rate"] >= 0.10,
    ]
    labels = [
        "1_dead_series",
        "2_intermittent",
        "3_lumpy",
    ]
    stats["demand_regime"] = np.select(conds, labels, default="4_continuous")
    return stats[["store_nbr", "family", "demand_regime"]]


def compute_mondrian_q_hats(
    y_cal_log: np.ndarray,
    q10_cal_log: np.ndarray,
    q90_cal_log: np.ndarray,
    regimes_cal: np.ndarray,
    alpha: float = ALPHA,
) -> dict[str, float]:
    """Compute per-regime split conformal margins in log1p space."""
    scores = np.maximum(q10_cal_log - y_cal_log, y_cal_log - q90_cal_log)
    q_hats: dict[str, float] = {}
    for regime in np.unique(regimes_cal):
        r_scores = scores[regimes_cal == regime]
        n = len(r_scores)
        if n == 0:
            q_hats[str(regime)] = 0.0
            continue
        level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
        q_hats[str(regime)] = max(0.0, float(np.quantile(r_scores, level, method="higher")))
    return q_hats


def train_quantile_models(X_train: pd.DataFrame, y_train_log: np.ndarray) -> dict[float, lgb.LGBMRegressor]:
    models: dict[float, lgb.LGBMRegressor] = {}
    for q in QUANTILES:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=63,
            subsample_for_bin=200_000,
            colsample_bytree=0.8,
            subsample=0.8,
            deterministic=True,
            force_row_wise=True,
            random_state=42,
            n_jobs=4,
            verbose=-1,
        )
        model.fit(X_train, y_train_log)
        models[q] = model
    return models


def run() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    windows = build_rolling_windows()

    print(f"1. Streaming pre-holdout panel ({TRAIN_START_DATE} to < {HOLDOUT_START_DATE}) via COPY...")
    df = load_pre_holdout_panel()
    print(f"   Loaded {len(df):,} rows across {df['date'].nunique()} days.")

    results: list[dict[str, object]] = []

    for w in windows:
        print(
            f"\n[Origin {w.origin_idx}/{len(windows)}] "
            f"cal: {w.cal_start:%Y-%m-%d}..{(w.test_start - pd.Timedelta(days=1)):%Y-%m-%d} | "
            f"test: {w.test_start:%Y-%m-%d}..{w.test_end:%Y-%m-%d}"
        )
        train_mask = (df["date"] < w.cal_start) & (~df["is_dead_series"])
        cal_mask = (df["date"] >= w.cal_start) & (df["date"] < w.test_start) & (~df["is_dead_series"])
        test_mask = (df["date"] >= w.test_start) & (df["date"] <= w.test_end)

        df_train_all = df[df["date"] < w.cal_start]
        regime_map = assign_leak_free_regimes(df_train_all)

        df_train = df[train_mask]
        df_cal = df[cal_mask].merge(regime_map, on=["store_nbr", "family"], how="left")
        df_test = df[test_mask].merge(regime_map, on=["store_nbr", "family"], how="left")
        df_cal["demand_regime"] = df_cal["demand_regime"].fillna("1_dead_series")
        df_test["demand_regime"] = df_test["demand_regime"].fillna("1_dead_series")

        models = train_quantile_models(df_train[FEATURE_COLS], df_train["log1p_sales"].to_numpy())

        # Calibration predictions (log1p space)
        q10_cal_log = np.clip(models[0.10].predict(df_cal[FEATURE_COLS]), 0.0, None)
        q90_cal_log = np.clip(models[0.90].predict(df_cal[FEATURE_COLS]), 0.0, None)
        q_hats = compute_mondrian_q_hats(
            df_cal["log1p_sales"].to_numpy(dtype=np.float64),
            q10_cal_log,
            q90_cal_log,
            df_cal["demand_regime"].to_numpy(),
        )

        # Test predictions
        is_dead_test = df_test["is_dead_series"].to_numpy()
        y_test = df_test["sales"].to_numpy(dtype=np.float64)
        regimes_test = df_test["demand_regime"].to_numpy()
        margins = np.array([q_hats.get(str(r), 0.0) for r in regimes_test], dtype=np.float64)

        q10_log = np.clip(models[0.10].predict(df_test[FEATURE_COLS]), 0.0, None)
        q50_log = np.clip(models[0.50].predict(df_test[FEATURE_COLS]), 0.0, None)
        q90_log = np.clip(models[0.90].predict(df_test[FEATURE_COLS]), 0.0, None)

        # Raw intervals
        q10_raw = np.where(is_dead_test, 0.0, np.expm1(np.minimum(q10_log, q50_log)))
        q50_raw = np.where(is_dead_test, 0.0, np.expm1(q50_log))
        q90_raw = np.where(is_dead_test, 0.0, np.expm1(np.maximum(q90_log, q50_log)))

        # Mondrian CQR intervals
        q10_cqr = np.where(is_dead_test, 0.0, np.expm1(np.clip(np.minimum(q10_log - margins, q50_log), 0.0, None)))
        q90_cqr = np.where(is_dead_test, 0.0, np.expm1(np.maximum(q90_log + margins, q50_log)))

        row = {
            "origin": w.origin_idx,
            "test_start": w.test_start.strftime("%Y-%m-%d"),
            "test_end": w.test_end.strftime("%Y-%m-%d"),
            "wape_pct": round(wape(y_test, q50_raw) * 100, 2),
            "bias_pct": round(signed_bias(y_test, q50_raw) * 100, 2),
            "pinball_q50": round(pinball_loss(y_test, q50_raw, quantile=0.50), 4),
            "cov80_raw_pct": round(interval_coverage(y_test, q10_raw, q90_raw) * 100, 2),
            "width_raw": round(float(np.mean(q90_raw - q10_raw)), 2),
            "cov80_cqr_pct": round(interval_coverage(y_test, q10_cqr, q90_cqr) * 100, 2),
            "width_cqr": round(float(np.mean(q90_cqr - q10_cqr)), 2),
        }
        results.append(row)
        print(
            f"   WAPE={row['wape_pct']:.2f}% | Bias={row['bias_pct']:+.2f}% | "
            f"Cov Raw={row['cov80_raw_pct']:.2f}% (w={row['width_raw']:.1f}) -> "
            f"CQR={row['cov80_cqr_pct']:.2f}% (w={row['width_cqr']:.1f})"
        )

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUTPUT_CSV, index=False)

    print("\n=== 8-ORIGIN ROLLING BACKTEST SUMMARY ===")
    print(res_df.to_string(index=False))
    print("\nMean across 8 origins:")
    print(res_df.drop(columns=["origin", "test_start", "test_end"]).mean().round(2).to_string())
    print(f"\nSaved -> {OUTPUT_CSV}")


if __name__ == "__main__":
    run()