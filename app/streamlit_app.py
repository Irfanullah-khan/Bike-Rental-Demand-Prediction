"""Streamlit Dashboard for Bike Rental Demand Prediction Using Machine Learning.

Implements:
- Overview: Dataset KPIs, high-level demand charts, project background, and Notebook 06
  test-set metrics for the best-performing Random Forest model.
- Demand Analysis: Interactive filters (Year, Season, Day Type), 7 analytical charts
  and dynamic key insights.
- Bike Rental Prediction: Interactive ML forecasting form backed by
  `app/prediction_pipeline.py` and the trained Random Forest Regressor.
- Model Performance: Notebook 06 test-set comparison, generalization gap diagnostics,
  metric explanations, and final model selection summary.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

try:
    from app.prediction_pipeline import load_model, predict_bike_rentals
except ModuleNotFoundError:
    from prediction_pipeline import load_model, predict_bike_rentals

# Configure clean Seaborn styling for all dashboard charts
sns.set_theme(style="whitegrid", context="notebook")

# Evaluated test-set performance of the best model from Notebook 06
BEST_MODEL_TEST_METRICS = {
    "model_name": "Random Forest Regressor (100 Estimators)",
    "mae": 51.5407,
    "rmse": 77.5954,
    "r2": 0.8761,
}

# Exact evaluation metrics recorded in Notebooks 05 and 06 (untouched test set: 3,476 rows)
MODEL_EVALUATION_RESULTS = [
    {
        "Model": "Linear Regression",
        "MAE": 120.8962,
        "RMSE": 164.4808,
        "Test R²": 0.4435,
        "Train R²": 0.5097,
        "Train - Test R² Gap": 0.0662,
    },
    {
        "Model": "Decision Tree Regressor",
        "MAE": 59.8734,
        "RMSE": 91.5367,
        "Test R²": 0.8276,
        "Train R²": 1.0000,
        "Train - Test R² Gap": 0.1724,
    },
    {
        "Model": "Random Forest Regressor",
        "MAE": 51.5407,
        "RMSE": 77.5954,
        "Test R²": 0.8761,
        "Train R²": 0.9929,
        "Train - Test R² Gap": 0.1168,
    },
]

NAVIGATION_SECTIONS = [
    "Overview",
    "Demand Analysis",
    "Bike Rental Prediction",
    "Model Performance",
]

MONTH_LABELS = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}

SEASON_LABELS = {
    1: "Spring",
    2: "Summer",
    3: "Fall",
    4: "Winter",
}

# In the original UCI dataset, codes 1-4 are shifted by one astronomical season
ASTRONOMICAL_SEASON_BY_UCI_CODE = {
    1: "Winter",
    2: "Spring",
    3: "Summer",
    4: "Fall",
}

WEEKDAY_LABELS = {
    0: "Sunday",
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
}

WEATHER_LABELS = {
    1: "1: Clear / Few Clouds",
    2: "2: Mist / Cloudy",
    3: "3: Light Rain / Snow",
    4: "4: Heavy Rain / Ice / Fog",
}

WEATHER_DESCRIPTIONS = {
    1: "1 — Clear, Few clouds, Partly cloudy",
    2: "2 — Mist + Cloudy, Mist + Broken clouds, Mist + Few clouds, Mist",
    3: "3 — Light Snow, Light Rain + Thunderstorm + Scattered clouds, Light Rain",
    4: "4 — Heavy Rain + Ice Pallets + Thunderstorm + Mist, Snow + Fog",
}

MIN_SUPPORTED_DATE = dt.date(2011, 1, 1)
MAX_SUPPORTED_DATE = dt.date(2012, 12, 31)


def get_cleaned_data_path() -> Path:
    """Resolve `data/processed/hour_cleaned.csv` relative to this Python file."""
    project_root = Path(__file__).resolve().parent.parent
    return project_root / "data" / "processed" / "hour_cleaned.csv"


@st.cache_data(show_spinner="Loading processed Capital Bikeshare dataset...")
def load_cleaned_data(data_path_str: str) -> pd.DataFrame:
    """Load and cache the processed hourly dataset from CSV."""
    data_path = Path(data_path_str)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at '{data_path}'. "
            "Please ensure Notebook 02 has been executed."
        )

    df = pd.read_csv(data_path)
    df["dteday"] = pd.to_datetime(df["dteday"], format="%Y-%m-%d")
    return df


def apply_custom_styling() -> None:
    """Apply clean, modern styling suitable for a university ML dashboard."""
    st.markdown(
        """
        <style>
        .main-header {
            padding: 0.75rem 1rem;
            border-left: 5px solid #2b6cb0;
            background-color: rgba(43, 108, 176, 0.08);
            border-radius: 6px;
            margin-bottom: 1.2rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 2rem;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            opacity: 0.85;
            font-size: 1rem;
        }
        div[data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.06);
            border: 1px solid rgba(128, 128, 128, 0.18);
            padding: 0.85rem 1rem;
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def plot_hourly_demand(df: pd.DataFrame, highlight_low: bool = False) -> plt.Figure:
    """Create a bar chart of average hourly bike rentals by hour of day (0-23)."""
    hourly_avg = df.groupby("hr")["cnt"].mean()
    peak_hr = int(hourly_avg.idxmax())
    low_hr = int(hourly_avg.idxmin())

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    colors = []
    for hr in hourly_avg.index:
        hr_int = int(hr)
        if hr_int == peak_hr:
            colors.append("#c53030")
        elif highlight_low and hr_int == low_hr:
            colors.append("#718096")
        else:
            colors.append("#2b6cb0")

    ax.bar(hourly_avg.index, hourly_avg.values, color=colors, edgecolor="white")
    ax.set_title("Hourly Average Rental Demand (0–23)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Hour of Day (hr)")
    ax.set_ylabel("Average Rentals (cnt)")
    ax.set_xticks(range(0, 24, 2))
    ax.set_ylim(0, hourly_avg.max() * 1.18)

    ax.annotate(
        f"Peak: {peak_hr}:00 ({hourly_avg.loc[peak_hr]:.1f})",
        xy=(peak_hr, hourly_avg.loc[peak_hr]),
        xytext=(max(0, peak_hr - 6), hourly_avg.loc[peak_hr] * 1.06),
        arrowprops=dict(arrowstyle="->", color="#c53030"),
        fontsize=9,
        fontweight="bold",
        color="#c53030",
    )

    if highlight_low and low_hr != peak_hr:
        ax.annotate(
            f"Lowest: {low_hr}:00 ({hourly_avg.loc[low_hr]:.1f})",
            xy=(low_hr, hourly_avg.loc[low_hr]),
            xytext=(min(18, low_hr + 2), hourly_avg.max() * 0.22),
            arrowprops=dict(arrowstyle="->", color="#4a5568"),
            fontsize=9,
            fontweight="bold",
            color="#4a5568",
        )

    fig.tight_layout()
    return fig


def plot_monthly_demand(df: pd.DataFrame, highlight_extremes: bool = False) -> plt.Figure:
    """Create a bar chart of average hourly bike rentals by calendar month."""
    monthly_avg = df.groupby("mnth")["cnt"].mean()
    labels = [MONTH_LABELS[m] for m in monthly_avg.index]
    high_m = int(monthly_avg.idxmax())
    low_m = int(monthly_avg.idxmin())

    if highlight_extremes and len(monthly_avg) > 1:
        colors = [
            "#2f855a" if int(m) == high_m else ("#718096" if int(m) == low_m else "#3182ce")
            for m in monthly_avg.index
        ]
    else:
        colors = "#3182ce"

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(labels, monthly_avg.values, color=colors, edgecolor="white")
    ax.set_title("Monthly Average Rental Demand", fontsize=12, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Rentals (cnt)")
    ax.set_ylim(0, monthly_avg.max() * 1.18)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 4, f"{height:.0f}", ha="center", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_seasonal_demand(df: pd.DataFrame) -> plt.Figure:
    """Create a bar chart of average hourly bike rentals across seasons."""
    season_avg = df.groupby("season")["cnt"].mean()
    labels = [SEASON_LABELS[s] for s in season_avg.index]
    palette_map = {1: "#68d391", 2: "#ecc94b", 3: "#dd6b20", 4: "#4299e1"}
    colors = [palette_map[int(s)] for s in season_avg.index]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(labels, season_avg.values, color=colors, edgecolor="white", width=0.55)
    ax.set_title("Seasonal Average Rental Demand", fontsize=12, fontweight="bold")
    ax.set_xlabel("Season")
    ax.set_ylabel("Average Rentals (cnt)")
    ax.set_ylim(0, season_avg.max() * 1.18)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 4, f"{height:.1f}", ha="center", fontweight="bold", fontsize=9)
    fig.tight_layout()
    return fig


def plot_weather_demand(df: pd.DataFrame, detailed_labels: bool = False) -> plt.Figure:
    """Create a bar chart of average hourly bike rentals by weather situation."""
    short_labels = {
        1: "Clear / Partly Cloudy",
        2: "Mist / Cloudy",
        3: "Light Rain / Snow",
        4: "Heavy Rain / Ice / Fog",
    }
    label_map = WEATHER_LABELS if detailed_labels else short_labels
    weather_stats = df.groupby("weathersit")["cnt"].agg(["mean", "count"])
    labels = [label_map.get(int(w), str(w)) for w in weather_stats.index]
    palette_map = {1: "#2b6cb0", 2: "#718096", 3: "#dd6b20", 4: "#9b2c2c"}
    colors = [palette_map.get(int(w), "#4a5568") for w in weather_stats.index]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(labels, weather_stats["mean"].values, color=colors, edgecolor="white", width=0.55)
    ax.set_title("Weather-Condition Average Rental Demand", fontsize=12, fontweight="bold")
    ax.set_xlabel("Weather Situation")
    ax.set_ylabel("Average Rentals (cnt)")
    ax.tick_params(axis="x", rotation=12)
    ax.set_ylim(0, weather_stats["mean"].max() * 1.22)
    for bar, cnt_val in zip(bars, weather_stats["count"].values):
        height = bar.get_height()
        label_txt = f"{height:.1f}\n(n={cnt_val:,})" if detailed_labels else f"{height:.1f}"
        ax.text(bar.get_x() + bar.get_width() / 2, height + 4, label_txt, ha="center", fontweight="bold", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_weekday_and_workingday(df: pd.DataFrame) -> plt.Figure:
    """Compare average rentals across all 7 weekdays and working vs. non-working days."""
    weekday_avg = df.groupby("weekday")["cnt"].mean()
    wd_labels = [WEEKDAY_LABELS[int(d)] for d in weekday_avg.index]
    wd_colors = ["#dd6b20" if int(d) in (0, 6) else "#3182ce" for d in weekday_avg.index]

    work_labels_map = {0: "Non-Working Day\n(Weekend / Holiday)", 1: "Working Day"}
    work_avg = df.groupby("workingday")["cnt"].mean()
    work_labels = [work_labels_map[int(w)] for w in work_avg.index]
    work_colors = ["#dd6b20" if int(w) == 0 else "#2f855a" for w in work_avg.index]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1.5, 1.0]})

    bars_wd = axes[0].bar(wd_labels, weekday_avg.values, color=wd_colors, edgecolor="white")
    axes[0].set_title("Average Demand by Weekday (Blue = Weekday, Orange = Weekend)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Day of Week")
    axes[0].set_ylabel("Average Rentals (cnt)")
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].set_ylim(0, weekday_avg.max() * 1.18)
    for bar in bars_wd:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 3, f"{h:.1f}", ha="center", fontsize=8.5)

    bars_wk = axes[1].bar(work_labels, work_avg.values, color=work_colors, edgecolor="white", width=0.5)
    axes[1].set_title("Working Day vs. Non-Working Day", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Day Type")
    axes[1].set_ylabel("Average Rentals (cnt)")
    axes[1].set_ylim(0, work_avg.max() * 1.18)
    for bar in bars_wk:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 3, f"{h:.1f}", ha="center", fontweight="bold", fontsize=9)

    fig.tight_layout()
    return fig


def plot_weekday_hour_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Create a weekday (rows) vs. hour 0-23 (columns) heatmap of average rental counts."""
    pivot = df.pivot_table(index="weekday", columns="hr", values="cnt", aggfunc="mean")
    pivot = pivot.reindex(index=sorted(pivot.index), columns=range(24))
    pivot.index = [WEEKDAY_LABELS[int(d)] for d in pivot.index]

    fig, ax = plt.subplots(figsize=(13.5, 4.8))
    sns.heatmap(
        pivot,
        cmap="YlGnBu",
        annot=False,
        linewidths=0.3,
        cbar_kws={"label": "Average Hourly Rentals (cnt)"},
        ax=ax,
    )
    ax.set_title("Hourly Demand Heatmap: Weekday vs. Hour of Day (0–23)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Hour of Day (hr)")
    ax.set_ylabel("Day of Week")
    fig.tight_layout()
    return fig


def plot_registered_vs_casual(df: pd.DataFrame) -> plt.Figure:
    """Compare average registered vs. casual rentals overall and across hours of day."""
    overall_means = df[["registered", "casual"]].mean()
    hourly_users = df.groupby("hr")[["registered", "casual"]].mean()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1.0, 1.7]})

    # Left: Overall average comparison
    bars = axes[0].bar(
        ["Registered Users", "Casual Users"],
        [overall_means["registered"], overall_means["casual"]],
        color=["#2f855a", "#dd6b20"],
        width=0.5,
        edgecolor="white",
    )
    axes[0].set_title("Overall Average Hourly Rentals by User Type", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Average Hourly Rentals")
    axes[0].set_ylim(0, max(overall_means.max() * 1.2, 10))
    for bar in bars:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 3, f"{h:.1f}", ha="center", fontweight="bold", fontsize=9.5)

    # Right: Hourly profile by user type
    axes[1].plot(hourly_users.index, hourly_users["registered"], marker="o", linewidth=2, color="#2f855a", label="Registered")
    axes[1].plot(hourly_users.index, hourly_users["casual"], marker="s", linewidth=2, color="#dd6b20", label="Casual")
    axes[1].set_title("Hourly Average Profile: Registered vs. Casual Users", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Hour of Day (hr)")
    axes[1].set_ylabel("Average Hourly Rentals")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].legend()

    fig.tight_layout()
    return fig


def render_overview_page(df: pd.DataFrame) -> None:
    """Render the complete Overview section with KPIs, 4 EDA charts, and model info."""
    st.subheader("Dataset Key Performance Indicators")

    total_obs = len(df)
    avg_rentals = df["cnt"].mean()
    max_rentals = int(df["cnt"].max())
    min_year = int(df["dteday"].dt.year.min())
    max_year = int(df["dteday"].dt.year.max())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Hourly Observations", f"{total_obs:,}")
    col2.metric("Average Hourly Rentals", f"{avg_rentals:.2f}")
    col3.metric("Maximum Hourly Rentals", f"{max_rentals:,}")
    col4.metric("Dataset Period", f"{min_year}–{max_year}")

    st.divider()
    st.subheader("Rental Demand Patterns (Computed from Cleaned Dataset)")

    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        st.pyplot(plot_hourly_demand(df), clear_figure=True)
    with row1_col2:
        st.pyplot(plot_monthly_demand(df), clear_figure=True)

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        st.pyplot(plot_seasonal_demand(df), clear_figure=True)
    with row2_col2:
        st.pyplot(plot_weather_demand(df), clear_figure=True)

    st.divider()
    st.subheader("Project Summary & Best Model Evaluation (Test-Set Results)")

    info_col, metrics_col = st.columns([1.45, 1.0])
    with info_col:
        st.markdown(
            """
            **Problem Overview:**
            Urban bike-sharing operators need accurate hourly rental forecasts to keep
            bicycles and docking slots balanced across stations throughout commuting peaks
            and changing weather conditions.

            **Dataset Source:**
            This project uses the **UCI Bike Sharing Dataset** collected from Washington, D.C.'s
            **Capital Bikeshare** system (`2011–2012`), containing `17,379` cleaned hourly records
            pairing ridership (`cnt`) with calendar and meteorological attributes.

            **Models Trained & Selected Winner:**
            Three regression models were trained on the chronological 80% training split
            (`21` leakage-free features) in Notebook 05 and evaluated on the untouched 20%
            chronological test split (`3,476` hours) in Notebook 06:
            - **Linear Regression** (`Pipeline` with `StandardScaler`)
            - **Decision Tree Regressor**
            - **Random Forest Regressor** (`100` estimators) — **Best Performing Model**
            """
        )

    with metrics_col:
        st.markdown(f"**{BEST_MODEL_TEST_METRICS['model_name']} — Untouched Test-Set Results**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Test MAE", f"{BEST_MODEL_TEST_METRICS['mae']:.4f}")
        m2.metric("Test RMSE", f"{BEST_MODEL_TEST_METRICS['rmse']:.4f}")
        m3.metric("Test R²", f"{BEST_MODEL_TEST_METRICS['r2']:.4f}")
        st.caption(
            "All three metrics above were measured strictly on the untouched chronological test set "
            "(2012-08-07 12:00 to 2012-12-31 23:00) in Notebook 06."
        )


def render_demand_analysis_page(df: pd.DataFrame) -> None:
    """Render the interactive Bike Rental Demand Analysis section."""
    st.subheader("Bike Rental Demand Analysis")
    st.markdown(
        "Explore temporal, seasonal, weather, and user-segment patterns across Capital Bikeshare operations. "
        "All metrics and visualizations below are calculated dynamically from the cleaned UCI hourly dataset "
        "(`data/processed/hour_cleaned.csv`)."
    )

    # Interactive filters
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        year_choice = st.selectbox(
            "Year",
            options=["Both (2011 & 2012)", "2011", "2012"],
            index=0,
        )
    with f_col2:
        season_options = ["Spring", "Summer", "Fall", "Winter"]
        selected_seasons = st.multiselect(
            "Season",
            options=season_options,
            default=season_options,
        )
    with f_col3:
        day_type_choice = st.selectbox(
            "Day Type",
            options=["All Days", "Working Days Only", "Non-Working Days Only"],
            index=0,
        )

    # Apply selected filters
    filtered_df = df.copy()
    if year_choice == "2011":
        filtered_df = filtered_df[filtered_df["yr"] == 0]
    elif year_choice == "2012":
        filtered_df = filtered_df[filtered_df["yr"] == 1]

    season_name_to_code = {v: k for k, v in SEASON_LABELS.items()}
    selected_season_codes = [season_name_to_code[s] for s in selected_seasons]
    if not selected_season_codes:
        st.warning("Please select at least one season to display demand analysis charts.")
        return
    filtered_df = filtered_df[filtered_df["season"].isin(selected_season_codes)]

    if day_type_choice == "Working Days Only":
        filtered_df = filtered_df[filtered_df["workingday"] == 1]
    elif day_type_choice == "Non-Working Days Only":
        filtered_df = filtered_df[filtered_df["workingday"] == 0]

    if filtered_df.empty:
        st.warning("No records match the selected filters. Adjust your filter selection to view results.")
        return

    st.caption(f"Showing **{len(filtered_df):,}** hourly observations matching current filters.")

    # Dynamic Key Insights calculated strictly from filtered_df
    hr_means = filtered_df.groupby("hr")["cnt"].mean()
    peak_hr = int(hr_means.idxmax())
    low_hr = int(hr_means.idxmin())

    mnth_means = filtered_df.groupby("mnth")["cnt"].mean()
    peak_mnth = int(mnth_means.idxmax())
    low_mnth = int(mnth_means.idxmin())

    season_means = filtered_df.groupby("season")["cnt"].mean()
    peak_season = int(season_means.idxmax())

    work_means = filtered_df.groupby("workingday")["cnt"].mean()
    work_avg_str = f"{work_means.loc[1]:.1f}" if 1 in work_means.index else "N/A"
    nonwork_avg_str = f"{work_means.loc[0]:.1f}" if 0 in work_means.index else "N/A"

    st.markdown("### Key Insights (Filtered Data)")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Peak Demand Hour", f"{peak_hr:02d}:00", f"{hr_means.loc[peak_hr]:.1f} avg/hr")
    k2.metric("Lowest Demand Hour", f"{low_hr:02d}:00", f"{hr_means.loc[low_hr]:.1f} avg/hr")
    k3.metric("Highest Demand Month", MONTH_LABELS[peak_mnth], f"{mnth_means.loc[peak_mnth]:.1f} avg/hr")
    k4.metric("Highest-Demand Season", SEASON_LABELS[peak_season], f"{season_means.loc[peak_season]:.1f} avg/hr")
    k5.metric("Working vs. Non-Working", f"{work_avg_str} vs. {nonwork_avg_str}", "Avg rentals/hr")

    st.divider()

    # Row 1: A. Hourly Demand Analysis & B. Monthly Demand Analysis
    r1_col1, r1_col2 = st.columns(2)
    with r1_col1:
        st.pyplot(plot_hourly_demand(filtered_df, highlight_low=True), clear_figure=True)
        st.caption(
            f"Peak demand occurs at **{peak_hr:02d}:00** ({hr_means.loc[peak_hr]:.1f} avg rentals) "
            f"and lowest demand at **{low_hr:02d}:00** ({hr_means.loc[low_hr]:.1f} avg rentals)."
        )
    with r1_col2:
        st.pyplot(plot_monthly_demand(filtered_df, highlight_extremes=True), clear_figure=True)
        st.caption(
            f"Highest monthly average: **{MONTH_LABELS[peak_mnth]}** ({mnth_means.loc[peak_mnth]:.1f} avg); "
            f"lowest monthly average: **{MONTH_LABELS[low_mnth]}** ({mnth_means.loc[low_mnth]:.1f} avg)."
        )

    # Row 2: C. Seasonal Demand Analysis & F. Weather Impact
    r2_col1, r2_col2 = st.columns(2)
    with r2_col1:
        st.pyplot(plot_seasonal_demand(filtered_df), clear_figure=True)
    with r2_col2:
        st.pyplot(plot_weather_demand(filtered_df, detailed_labels=True), clear_figure=True)

    st.markdown(
        "**Weather Categories:** `1` = Clear / Few Clouds, `2` = Mist / Cloudy, "
        "`3` = Light Snow or Rain, `4` = Heavy Rain / Ice Pallets / Thunderstorm / Fog."
    )

    st.divider()

    # D. Weekday vs Weekend & Working Day
    st.pyplot(plot_weekday_and_workingday(filtered_df), clear_figure=True)

    # E. Hourly Demand Heatmap (Weekday x Hour)
    st.pyplot(plot_weekday_hour_heatmap(filtered_df), clear_figure=True)

    st.divider()

    # G. Registered vs Casual Users
    st.pyplot(plot_registered_vs_casual(filtered_df), clear_figure=True)
    reg_mean = filtered_df["registered"].mean()
    cas_mean = filtered_df["casual"].mean()
    st.markdown(
        f"**Registered vs. Casual Riders:** Across the selected records, **registered members** average "
        f"**{reg_mean:.1f}** rentals/hour compared to **{cas_mean:.1f}** rentals/hour for **casual riders**. "
        "Registered users drive sharp morning and evening commuting peaks on working days, whereas casual "
        "ridership climbs steadily during midday and afternoon leisure hours."
    )


@st.cache_resource(show_spinner="Loading trained Random Forest model...")
def get_prediction_model():
    """Load and cache the trained Random Forest Regressor via prediction_pipeline."""
    return load_model()


def derive_season_from_date(selected_date: dt.date) -> int:
    """Derive UCI season code (1-4) from calendar date matching dataset boundaries.

    Boundaries verified across all 17,379 rows of `hour_cleaned.csv`:
    - Mar 21 – Jun 20 -> 2 (Summer)
    - Jun 21 – Sep 22 -> 3 (Fall)
    - Sep 23 – Dec 20 -> 4 (Winter)
    - Dec 21 – Mar 20 -> 1 (Spring)
    """
    month_day = (selected_date.month, selected_date.day)
    if (3, 21) <= month_day <= (6, 20):
        return 2
    if (6, 21) <= month_day <= (9, 22):
        return 3
    if (9, 23) <= month_day <= (12, 20):
        return 4
    return 1


def render_prediction_page() -> None:
    """Render the interactive Bike Rental Demand Prediction interface."""
    st.subheader("Bike Rental Demand Prediction")
    st.markdown(
        "Estimate hourly Capital Bikeshare rental demand using our trained **Random Forest Regressor** "
        "(`models/random_forest_model.pkl`), evaluated at **Test R² = 0.8761** in Notebook 06. "
        "Enter the date, hour, and weather conditions below and click **Predict Bike Rentals**."
    )

    with st.form("bike_prediction_form"):
        col_cal, col_weather = st.columns(2)

        with col_cal:
            st.markdown("#### Calendar & Time Inputs")
            selected_date = st.date_input(
                "Date (2011-01-01 to 2012-12-31)",
                value=dt.date(2012, 9, 12),
                min_value=MIN_SUPPORTED_DATE,
                max_value=MAX_SUPPORTED_DATE,
                help="Supported historical training period: January 1, 2011 through December 31, 2012.",
            )
            selected_hour = st.slider(
                "Hour of Day (0–23)",
                min_value=0,
                max_value=23,
                value=17,
                step=1,
                help="0 = 12:00 AM (midnight), 17 = 5:00 PM.",
            )
            holiday_choice = st.radio(
                "Public Holiday",
                options=["No", "Yes"],
                index=0,
                horizontal=True,
                help="Select 'Yes' if the selected date is a public holiday.",
            )
            st.caption(
                "Working Day status and the exact UCI `season` code (`1–4`) used during model training "
                "are derived automatically from the selected date and holiday flag."
            )

        with col_weather:
            st.markdown("#### Weather Inputs")
            weathersit_code = st.selectbox(
                "Weather Situation",
                options=[1, 2, 3, 4],
                format_func=lambda code: WEATHER_DESCRIPTIONS[code],
                index=0,
            )
            temperature_c = st.slider(
                "Temperature (°C)",
                min_value=0.0,
                max_value=41.0,
                value=24.6,
                step=0.5,
            )
            humidity_pct = st.slider(
                "Humidity (%)",
                min_value=0.0,
                max_value=100.0,
                value=55.0,
                step=1.0,
            )
            windspeed_kmh = st.slider(
                "Wind Speed (km/h)",
                min_value=0.0,
                max_value=67.0,
                value=12.0,
                step=0.5,
            )

        submitted = st.form_submit_button("Predict Bike Rentals", type="primary")

    if not submitted:
        return

    if not isinstance(selected_date, dt.date):
        st.error("Please select a valid calendar date.")
        return

    holiday_flag = 1 if holiday_choice == "Yes" else 0
    derived_season = derive_season_from_date(selected_date)

    try:
        rf_model = get_prediction_model()
        prediction_result = predict_bike_rentals(
            date_input=selected_date,
            hour=selected_hour,
            holiday=holiday_flag,
            temperature_c=temperature_c,
            humidity_pct=humidity_pct,
            windspeed_kmh=windspeed_kmh,
            season=derived_season,
            weathersit=weathersit_code,
            model=rf_model,
        )
    except ValueError as err:
        st.error(f"Invalid input: {err}")
        return
    except FileNotFoundError as err:
        st.error(f"Model file unavailable: {err}")
        return
    except Exception as err:
        st.error(f"Prediction failed due to an unexpected error: {err}")
        return

    derived = prediction_result["derived_inputs"]
    predicted_count = prediction_result["predicted_rentals"]
    raw_prediction = prediction_result["raw_prediction"]
    weekday_name = WEEKDAY_LABELS[derived["weekday"]]
    working_status = "Working Day" if derived["workingday"] == 1 else "Non-Working Day (Weekend/Holiday)"
    season_name = SEASON_LABELS[derived_season]
    astro_season_name = ASTRONOMICAL_SEASON_BY_UCI_CODE[derived_season]

    st.divider()
    st.markdown("### Prediction Result")

    res_col1, res_col2, res_col3 = st.columns([1.3, 1.0, 1.2])
    with res_col1:
        st.metric(
            label="Predicted Hourly Bike Rentals",
            value=f"{predicted_count:,} bikes",
            delta=f"{derived['date']} at {selected_hour:02d}:00",
        )
    with res_col2:
        st.metric(
            label="Raw Model Output (Unrounded)",
            value=f"{raw_prediction:.2f}",
            delta="Random Forest mean across 100 trees",
        )
    with res_col3:
        st.metric(
            label="Derived Day Classification",
            value=weekday_name,
            delta=working_status,
        )

    st.markdown("#### Derived & Selected Input Context")
    ctx_col1, ctx_col2 = st.columns(2)
    with ctx_col1:
        st.markdown(
            f"""
            - **Selected Date & Hour:** `{derived['date']}` at `{selected_hour:02d}:00`
            - **Derived Season:** `UCI Code {derived_season}` (`{season_name}` in UCI docs; Astronomical `{astro_season_name}`)
            - **Derived Weekday:** `{weekday_name}` (`weekday = {derived['weekday']}`)
            - **Derived Working Day:** `{working_status}` (`workingday = {derived['workingday']}`)
            - **Public Holiday:** `{holiday_choice}` (`holiday = {holiday_flag}`)
            - **Year Indicator:** `{selected_date.year}` (`yr = {derived['yr']}`)
            """
        )
    with ctx_col2:
        st.markdown(
            f"""
            - **Weather Situation:** `{WEATHER_DESCRIPTIONS[weathersit_code]}`
            - **Temperature:** `{temperature_c:.1f} °C`
            - **Humidity:** `{humidity_pct:.0f}%`
            - **Wind Speed:** `{windspeed_kmh:.1f} km/h`
            """
        )

    st.info(
        "Note: This figure is a machine learning estimate generated from historical 2011–2012 Capital "
        "Bikeshare patterns (Random Forest Test MAE ≈ 51.5 rentals/hour), not a guaranteed actual count."
    )


def plot_model_mae_comparison(eval_df: pd.DataFrame) -> plt.Figure:
    """Create a bar chart comparing Test MAE across all three trained models."""
    colors = ["#dd6b20", "#3182ce", "#2f855a"]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    bars = ax.bar(eval_df["Model"], eval_df["MAE"], color=colors, width=0.5, edgecolor="white")
    ax.set_title("Test MAE Comparison (Lower Is Better)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("Test MAE (Bikes / Hour)")
    ax.set_ylim(0, eval_df["MAE"].max() * 1.18)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.4f}", ha="center", fontweight="bold", fontsize=9)
    fig.tight_layout()
    return fig


def plot_model_rmse_comparison(eval_df: pd.DataFrame) -> plt.Figure:
    """Create a bar chart comparing Test RMSE across all three trained models."""
    colors = ["#dd6b20", "#3182ce", "#2f855a"]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    bars = ax.bar(eval_df["Model"], eval_df["RMSE"], color=colors, width=0.5, edgecolor="white")
    ax.set_title("Test RMSE Comparison (Lower Is Better)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("Test RMSE (Bikes / Hour)")
    ax.set_ylim(0, eval_df["RMSE"].max() * 1.18)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 3.0, f"{h:.4f}", ha="center", fontweight="bold", fontsize=9)
    fig.tight_layout()
    return fig


def plot_model_r2_comparison(eval_df: pd.DataFrame) -> plt.Figure:
    """Compare Training R² and Test R² side by side for all three models."""
    x = np.arange(len(eval_df))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    train_bars = ax.bar(x - width / 2, eval_df["Train R²"], width, label="Train R² (Notebook 05)", color="#a0aec0")
    test_bars = ax.bar(x + width / 2, eval_df["Test R²"], width, label="Test R² (Notebook 06)", color="#2b6cb0")

    ax.set_xticks(x)
    ax.set_xticklabels(eval_df["Model"])
    ax.set_title("R² Comparison: Training Fit vs. Held-Out Test Performance", fontsize=12, fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("R² Score (Higher Is Better)")
    ax.set_ylim(0, 1.16)
    ax.legend(loc="upper left")

    for bars in (train_bars, test_bars):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}", ha="center", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    return fig


def plot_model_generalization_gap(eval_df: pd.DataFrame) -> plt.Figure:
    """Visualize the Train - Test R² generalization gap for each model."""
    colors = ["#3182ce", "#c53030", "#2f855a"]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    bars = ax.bar(eval_df["Model"], eval_df["Train - Test R² Gap"], color=colors, width=0.5, edgecolor="white")
    ax.set_title("Model Generalization: Train − Test R² Gap (Smaller Gap = Less Overfitting)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("Train R² − Test R²")
    ax.set_ylim(0, eval_df["Train - Test R² Gap"].max() * 1.22)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.4f}", ha="center", fontweight="bold", fontsize=9)
    fig.tight_layout()
    return fig


def render_model_performance_page() -> None:
    """Render the Model Performance & Comparison page from Notebook 06 results."""
    st.subheader("Model Performance & Evaluation Comparison")
    st.markdown(
        "Comparison of all three baseline regression models trained on `X_train` (`13,903` hours, "
        "`21` leakage-free features) in Notebook 05 and evaluated on the untouched chronological test set "
        "`X_test` (`3,476` hours from `2012-08-07 12:00` to `2012-12-31 23:00`) in Notebook 06."
    )

    eval_df = pd.DataFrame(MODEL_EVALUATION_RESULTS)

    # Highlight best-performing model KPIs
    st.success(
        "**Best-Performing Model:** **Random Forest Regressor** — achieved the lowest test MAE "
        "(`51.5407`), lowest test RMSE (`77.5954`), and highest test R² (`0.8761`)."
    )
    k1, k2, k3 = st.columns(3)
    k1.metric("Random Forest Test MAE", f"{BEST_MODEL_TEST_METRICS['mae']:.4f} bikes", "Lowest test error")
    k2.metric("Random Forest Test RMSE", f"{BEST_MODEL_TEST_METRICS['rmse']:.4f} bikes", "Lowest large-error penalty")
    k3.metric("Random Forest Test R²", f"{BEST_MODEL_TEST_METRICS['r2']:.4f}", "~87.61% test variance explained")

    st.divider()

    # Model Comparison Table & Metric Definitions
    st.markdown("### Evaluation Metrics Comparison Table")
    display_df = eval_df[["Model", "MAE", "RMSE", "Test R²", "Train R²", "Train - Test R² Gap"]].copy()
    st.dataframe(
        display_df.style.format(
            {
                "MAE": "{:.4f}",
                "RMSE": "{:.4f}",
                "Test R²": "{:.4f}",
                "Train R²": "{:.4f}",
                "Train - Test R² Gap": "{:.4f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    with st.expander("Understanding These Evaluation Metrics", expanded=True):
        st.markdown(
            """
            - **MAE (Mean Absolute Error):** The average absolute prediction error measured in bikes per hour (**lower is better**).
            - **RMSE (Root Mean Squared Error):** Measures typical prediction error while penalizing larger prediction misses more heavily than MAE (**lower is better**).
            - **R² Score (Coefficient of Determination):** Indicates how much variation in hourly bike rental demand is explained by the model (**higher is better**, up to `1.0`).
            - **Train vs. Test R²:** Comparing training fit against held-out test performance helps identify **overfitting** (a large drop from Train R² to Test R² means the model memorized training patterns that do not generalize as well to unseen hours).
            """
        )

    st.divider()
    st.markdown("### Visual Performance & Generalization Comparison")

    r1_col1, r1_col2 = st.columns(2)
    with r1_col1:
        st.pyplot(plot_model_mae_comparison(eval_df), clear_figure=True)
    with r1_col2:
        st.pyplot(plot_model_rmse_comparison(eval_df), clear_figure=True)

    r2_col1, r2_col2 = st.columns(2)
    with r2_col1:
        st.pyplot(plot_model_r2_comparison(eval_df), clear_figure=True)
    with r2_col2:
        st.pyplot(plot_model_generalization_gap(eval_df), clear_figure=True)

    st.divider()
    st.markdown("### Model Interpretation")
    st.markdown(
        """
        - **Why Linear Regression Performs Less Effectively (`Test R² = 0.4435`, `MAE = 120.8962`, `RMSE = 164.4808`):**
          Hourly bike demand follows strongly **nonlinear** patterns—such as sharp morning (`8:00 AM`) and evening (`5:00 PM`) commuting peaks and complex interactions between working days, hour of day, and weather. A single linear equation cannot bend to fit those curves, resulting in underfitting across both training (`0.5097`) and test (`0.4435`) sets.
        - **Why Decision Tree Performs Well but Shows Overfitting (`Train R² = 1.0000` vs. `Test R² = 0.8276`):**
          A single Decision Tree captures nonlinear splits and improves test error substantially (`MAE = 59.8734`, `RMSE = 91.5367`), but without depth constraints it memorizes the training set completely (`Train R² = 1.0000`) and suffers the largest generalization drop (**train–test gap = `0.1724`**).
        - **Why Random Forest Performs Best Overall (`Train R² = 0.9929` vs. `Test R² = 0.8761`):**
          By averaging predictions across `100` bootstrapped decision trees trained on random feature subsets, Random Forest reduces variance and improves generalization over a single tree. Its **train–test R² gap of `0.1168`** (`0.9929 − 0.8761`) indicates mild overfitting—typical for unpruned tree ensembles—yet it still outperforms both alternatives on held-out data. Its **Test R² of `0.8761`** means it explains approximately **`87.61%`** of the variation in the held-out test data, though residual errors remain (especially during peak growth months) and predictions are statistical estimates rather than guarantees.
        """
    )

    st.divider()
    st.markdown("### Model Selection Summary")
    st.info(
        """
        **Selected Model: Random Forest Regressor**

        Selected because it achieved the **best overall test performance** among all three evaluated models on the untouched chronological test set:
        - **MAE:** `51.5407 bikes`
        - **RMSE:** `77.5954 bikes`
        - **R²:** `0.8761`
        """
    )


def main() -> None:
    """Application entry point for Bike Rental Intelligence."""
    st.set_page_config(
        page_title="Bike Rental Intelligence",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_custom_styling()

    # Dashboard header
    st.markdown(
        """
        <div class="main-header">
            <h1>Bike Rental Intelligence</h1>
            <p>Machine Learning Analytics &amp; Hourly Demand Forecasting Dashboard — Capital Bikeshare (UCI)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar navigation
    st.sidebar.title("Navigation")
    selected_section = st.sidebar.radio(
        "Go to section:",
        NAVIGATION_SECTIONS,
        index=0,
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("Stage 08 · Bike Rental Demand Prediction Using Machine Learning")

    # Load cleaned dataset gracefully
    data_path = get_cleaned_data_path()
    try:
        df = load_cleaned_data(str(data_path))
    except FileNotFoundError as err:
        st.error(f"Dataset file missing: {err}")
        st.stop()
    except Exception as err:
        st.error(f"Unable to load processed dataset: {err}")
        st.stop()

    # Route to selected section
    if selected_section == "Overview":
        render_overview_page(df)
    elif selected_section == "Demand Analysis":
        render_demand_analysis_page(df)
    elif selected_section == "Bike Rental Prediction":
        render_prediction_page()
    elif selected_section == "Model Performance":
        render_model_performance_page()


if __name__ == "__main__":
    main()
