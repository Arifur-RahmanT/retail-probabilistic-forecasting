from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import psycopg

from src.config import get_psycopg_conninfo

STORE_NBR = 1
FAMILY = "GROCERY I"
MODEL_ORDER = [
    ("lgbm_quantile_v1", "LightGBM Raw (v1)"),
    ("lgbm_mondrian_cqr_v2", "LightGBM + Mondrian CQR (v2)"),
    ("xgb_quantile_v1", "XGBoost Raw (v1)"),
]
MODEL_COMPARISON_PATH = Path("docs/images/forecast_comparison_store1_grocery.png")

REGIME_MODEL_VERSION = "lgbm_mondrian_cqr_v2"
CAL_START_DATE = "2017-07-15"
REGIME_ORDER = [
    ("4_continuous (<10% zeros)", "Continuous (<10% zeros)", "#1f77b4"),
    ("3_lumpy (10%-49% zeros)", "Lumpy (10%–49% zeros)", "#ff7f0e"),
    ("2_intermittent (50%-99% zeros)", "Intermittent (50%–99% zeros)", "#2ca02c"),
]
REGIME_COMPARISON_PATH = Path("docs/images/regime_comparison_mondrian_cqr_v2.png")


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _plot_band_panel(
    ax: plt.Axes,
    sub: pd.DataFrame,
    color: str,
    title: str,
) -> None:
    cov = sub["in_interval"].mean() * 100
    avg_w = sub["interval_width"].mean()

    ax.fill_between(
        sub["date"],
        sub["q10"],
        sub["q90"],
        color=color,
        alpha=0.20,
        label="80% Interval [q10, q90]",
    )
    ax.plot(
        sub["date"],
        sub["q50"],
        color=color,
        linewidth=2.0,
        label="Median Forecast (q50)",
    )
    ax.plot(sub["date"], sub["actual_sales"], color="#222222", linewidth=1.2, alpha=0.65)

    in_mask = sub["in_interval"] == 1
    ax.scatter(
        sub.loc[in_mask, "date"],
        sub.loc[in_mask, "actual_sales"],
        color="#222222",
        s=28,
        zorder=4,
        label="Actual (inside)",
    )
    if (~in_mask).any():
        ax.scatter(
            sub.loc[~in_mask, "date"],
            sub.loc[~in_mask, "actual_sales"],
            color="#d62728",
            marker="x",
            s=52,
            linewidths=1.8,
            zorder=5,
            label="Actual (outside)",
        )

    ax.set_title(f"{title}\nCov: {cov:.1f}%  |  Mean Width: {avg_w:.1f} units", fontsize=11, fontweight="bold")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.tick_params(axis="x", rotation=30)


def fetch_series(store_nbr: int, family: str) -> pd.DataFrame:
    query = """
    SELECT
        date,
        model_version,
        actual_sales,
        q10,
        q50,
        q90,
        interval_width,
        in_interval
    FROM predictions.val_quantile_forecasts
    WHERE store_nbr = %s
      AND family = %s
      AND model_version = ANY(%s)
    ORDER BY model_version, date;
    """
    versions = [m[0] for m in MODEL_ORDER]
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(query, (store_nbr, family, versions))
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]

    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    return df


def fetch_sample_regimes(model_version: str) -> pd.DataFrame:
    """Select one median-volume store-family per active regime (leak-free on date < CAL_START_DATE)."""
    query = f"""
    WITH train_regimes AS (
        SELECT
            store_nbr,
            family,
            AVG(sales) AS avg_sales,
            CASE
                WHEN MAX(sales) = 0 THEN '1_dead_series (100%% zeros)'
                WHEN AVG(CASE WHEN sales = 0 THEN 1.0 ELSE 0.0 END) >= 0.50 THEN '2_intermittent (50%%-99%% zeros)'
                WHEN AVG(CASE WHEN sales = 0 THEN 1.0 ELSE 0.0 END) >= 0.10 THEN '3_lumpy (10%%-49%% zeros)'
                ELSE '4_continuous (<10%% zeros)'
            END AS demand_regime
        FROM features.training_panel
        WHERE date < DATE '{CAL_START_DATE}'
        GROUP BY store_nbr, family
    ),
    ranked AS (
        SELECT
            store_nbr,
            family,
            demand_regime,
            ROW_NUMBER() OVER (PARTITION BY demand_regime ORDER BY avg_sales) AS rn,
            COUNT(*) OVER (PARTITION BY demand_regime) AS total_in_regime
        FROM train_regimes
        WHERE demand_regime = ANY(%s)
    ),
    picked AS (
        SELECT store_nbr, family, demand_regime
        FROM ranked
        WHERE rn = GREATEST(1, total_in_regime / 2)
    )
    SELECT
        f.date,
        f.store_nbr,
        f.family,
        p.demand_regime,
        f.actual_sales,
        f.q10,
        f.q50,
        f.q90,
        f.interval_width,
        f.in_interval
    FROM predictions.val_quantile_forecasts f
    JOIN picked p
      ON f.store_nbr = p.store_nbr AND f.family = p.family
    WHERE f.model_version = %s
    ORDER BY p.demand_regime, f.date;
    """
    regime_keys = [r[0] for r in REGIME_ORDER]
    with psycopg.connect(get_psycopg_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(query, (regime_keys, model_version))
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]

    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    return df


def plot_model_comparison(df: pd.DataFrame, store_nbr: int, family: str) -> None:
    MODEL_COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    _apply_style()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True, constrained_layout=True)
    colors = {
        "lgbm_quantile_v1": "#1f77b4",
        "lgbm_mondrian_cqr_v2": "#2ca02c",
        "xgb_quantile_v1": "#d95f02",
    }

    for ax, (version, title) in zip(axes, MODEL_ORDER):
        sub = df[df["model_version"] == version].sort_values("date")
        if sub.empty:
            ax.set_title(f"{title}\n(no data)")
            continue
        _plot_band_panel(ax, sub, colors[version], title)

    axes[0].set_ylabel("Daily Unit Sales", fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(
        f"Probabilistic Forecast Comparison — Store {store_nbr} | {family} (2017-07-31 to 2017-08-15)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )

    fig.savefig(MODEL_COMPARISON_PATH, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved chart -> {MODEL_COMPARISON_PATH}")


def plot_regime_comparison(df: pd.DataFrame, model_version: str) -> None:
    REGIME_COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    _apply_style()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=False, constrained_layout=True)
    legend_handles = []
    legend_labels = []

    for ax, (regime_key, label, color) in zip(axes, REGIME_ORDER):
        sub = df[df["demand_regime"] == regime_key].sort_values("date")
        if sub.empty:
            ax.set_title(f"{label}\n(no data)")
            continue

        s_nbr = int(sub["store_nbr"].iloc[0])
        fam = str(sub["family"].iloc[0])
        _plot_band_panel(ax, sub, color, f"{label}\nStore {s_nbr} | {fam}")

        h, l = ax.get_legend_handles_labels()
        for handle, text in zip(h, l):
            if text not in legend_labels:
                legend_handles.append(handle)
                legend_labels.append(text)

    axes[0].set_ylabel("Daily Unit Sales", fontweight="bold")
    fig.legend(legend_handles, legend_labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(
        f"Demand Regime Comparison — {model_version} (2017-07-31 to 2017-08-15, independent Y-axes)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )

    fig.savefig(REGIME_COMPARISON_PATH, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved chart -> {REGIME_COMPARISON_PATH}")


if __name__ == "__main__":
    model_df = fetch_series(STORE_NBR, FAMILY)
    if model_df.empty:
        raise SystemExit(f"No rows found for Store {STORE_NBR}, family '{FAMILY}'.")
    plot_model_comparison(model_df, STORE_NBR, FAMILY)

    regime_df = fetch_sample_regimes(REGIME_MODEL_VERSION)
    if regime_df.empty:
        raise SystemExit(f"No regime rows found for model_version='{REGIME_MODEL_VERSION}'.")
    plot_regime_comparison(regime_df, REGIME_MODEL_VERSION)