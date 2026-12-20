from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).parent / "data"

st.set_page_config(
    page_title="Retail Probabilistic Demand Forecasting",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_parquet(filename: str) -> pd.DataFrame | None:
    path = DATA_DIR / filename
    if not path.exists():
        return None
    return pd.read_parquet(path)


def plot_series(sub: pd.DataFrame, model_version: str, store_nbr: int, family: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 4.2), constrained_layout=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.25)

    ax.fill_between(
        sub["date"],
        sub["q10"],
        sub["q90"],
        color="#2ca02c",
        alpha=0.20,
        label="80% Prediction Interval [q10, q90]",
    )
    ax.plot(sub["date"], sub["q50"], color="#2ca02c", linewidth=2.2, label="Expected Sales (q50)")
    ax.plot(sub["date"], sub["q90"], color="#1b7837", linewidth=1.2, linestyle="--", label="Upper Planning Level (q90)")
    ax.plot(sub["date"], sub["actual_sales"], color="#222222", linewidth=1.2, alpha=0.7)

    in_mask = sub["in_interval"] == 1
    ax.scatter(
        sub.loc[in_mask, "date"],
        sub.loc[in_mask, "actual_sales"],
        color="#222222",
        s=32,
        zorder=4,
        label="Actual (inside 80% band)",
    )
    if (~in_mask).any():
        ax.scatter(
            sub.loc[~in_mask, "date"],
            sub.loc[~in_mask, "actual_sales"],
            color="#d62728",
            marker="x",
            s=60,
            linewidths=1.8,
            zorder=5,
            label="Actual (outside 80% band)",
        )

    fig.suptitle(f"{model_version} — Store {store_nbr} | {family}", fontweight="bold", fontsize=12)
    ax.set_ylabel("Daily Unit Sales")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.tick_params(axis="x", rotation=30)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    return fig


def main() -> None:
    st.title("Retail Probabilistic Demand Forecasting")
    st.info(
        "**Historical Replay Notice:** This app runs entirely on precomputed Parquet exports from the "
        "Corporación Favorita dataset (2013–2017; holdout window **2017-07-31 to 2017-08-15**). "
        "No live store feed or runtime database connection is used."
    )

    forecasts = load_parquet("val_forecasts.parquet")
    if forecasts is None:
        st.error("Missing `app/data/val_forecasts.parquet`. Run `uv run python -m src.export_app_data` first.")
        return

    metrics_df = load_parquet("metrics_summary.parquet")
    backtest_df = load_parquet("rolling_backtest.parquet")
    decision_df = load_parquet("decision_layer.parquet")

    # Sidebar filters
    st.sidebar.header("Forecast Explorer")
    models = sorted(forecasts["model_version"].unique())
    default_model_idx = models.index("lgbm_mondrian_cqr_v2") if "lgbm_mondrian_cqr_v2" in models else 0
    selected_model = st.sidebar.selectbox("Model version", models, index=default_model_idx)

    stores = sorted(forecasts["store_nbr"].unique())
    selected_store = st.sidebar.selectbox("Store number", stores, index=0)

    families = sorted(forecasts["family"].unique())
    default_fam_idx = families.index("GROCERY I") if "GROCERY I" in families else 0
    selected_family = st.sidebar.selectbox("Product family", families, index=default_fam_idx)

    sub = forecasts[
        (forecasts["model_version"] == selected_model)
        & (forecasts["store_nbr"] == selected_store)
        & (forecasts["family"] == selected_family)
    ].sort_values("date")

    # High-uncertainty flag: interval width > median forecast (when active)
    avg_q50 = float(sub["q50"].mean())
    avg_q90 = float(sub["q90"].mean())
    avg_width = float(sub["interval_width"].mean())
    coverage = float(sub["in_interval"].mean()) * 100.0
    high_uncertainty = (avg_q50 > 0) and ((avg_width / avg_q50) > 1.0)

    st.subheader("Planner Snapshot")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Expected Sales (avg q50, units/day)", f"{avg_q50:,.1f}")
    c2.metric("Upper Planning Level (avg q90, units/day)", f"{avg_q90:,.1f}")
    c3.metric("Empirical 80% Coverage", f"{coverage:.1f}%")
    c4.metric(
        "Uncertainty Flag",
        "High" if high_uncertainty else "Normal",
        delta=f"Width: {avg_width:,.1f} units",
        delta_color="inverse" if high_uncertainty else "normal",
    )

    st.pyplot(plot_series(sub, selected_model, selected_store, selected_family))

    with st.expander("View daily forecast table"):
        display_cols = ["date", "actual_sales", "q10", "q50", "q90", "interval_width", "in_interval"]
        st.dataframe(sub[display_cols].reset_index(drop=True), width="stretch")

    st.divider()
    tab_metrics, tab_backtest, tab_decision = st.tabs(
        ["Model Comparison", "8-Origin Rolling Backtest", "Decision Layer (q50 vs. q90)"]
    )

    with tab_metrics:
        if metrics_df is not None:
            st.caption("Holdout window: 2017-07-31 to 2017-08-15 (28,512 store-family-days).")
            st.dataframe(metrics_df, width="stretch", hide_index=True)
        else:
            st.warning("`metrics_summary.parquet` not found.")

    with tab_backtest:
        if backtest_df is not None:
            st.caption("8 non-overlapping 16-day rolling origins strictly before the untouched holdout.")
            st.dataframe(backtest_df, width="stretch", hide_index=True)
        else:
            st.warning("`rolling_backtest.parquet` not found.")

    with tab_decision:
        if decision_df is not None:
            st.caption(
                "Illustrative simulation using **assumed** costs (holding=1.0/unit, stockout=4.0/unit) "
                "because the dataset contains no real price, cost, or stockout ground truth."
            )
            st.dataframe(decision_df, width="stretch", hide_index=True)
        else:
            st.warning("`decision_layer.parquet` not found.")


if __name__ == "__main__":
    main()