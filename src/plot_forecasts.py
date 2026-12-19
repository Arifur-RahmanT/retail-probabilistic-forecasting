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
OUTPUT_PATH = Path("docs/images/forecast_comparison_store1_grocery.png")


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


def plot_comparison(df: pd.DataFrame, store_nbr: int, family: str) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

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

        c = colors[version]
        cov = sub["in_interval"].mean() * 100
        avg_w = sub["interval_width"].mean()

        # 80% Prediction Interval Band
        ax.fill_between(
            sub["date"],
            sub["q10"],
            sub["q90"],
            color=c,
            alpha=0.20,
            label="80% Interval [q10, q90]",
        )
        # Median Forecast
        ax.plot(
            sub["date"],
            sub["q50"],
            color=c,
            linewidth=2.0,
            label="Median Forecast (q50)",
        )
        # Actual Sales (in-interval vs misses)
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

        ax.set_title(f"{title}\nCov: {cov:.1f}%  |  Mean Width: {avg_w:.0f} units", fontsize=11, fontweight="bold")
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.tick_params(axis="x", rotation=30)

    axes[0].set_ylabel("Daily Unit Sales", fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(
        f"Probabilistic Forecast Comparison — Store {store_nbr} | {family} (2017-07-31 to 2017-08-15)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )

    fig.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight", facecolor="white")
    print(f"Saved chart -> {OUTPUT_PATH}")


if __name__ == "__main__":
    data = fetch_series(STORE_NBR, FAMILY)
    if data.empty:
        raise SystemExit(f"No rows found for Store {STORE_NBR}, family '{FAMILY}'.")
    plot_comparison(data, STORE_NBR, FAMILY)