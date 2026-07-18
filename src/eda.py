"""
eda.py — Exploratory Data Analysis
====================================
This script loads the raw Medical Appointment No-Show dataset, inspects its
structure, and answers 10 exploratory questions about no-show patterns.
Each question is answered with both printed statistics and a saved chart.

All charts are saved as PNGs to outputs/charts/ for the README and reporting.

Usage:
    python -m src.eda          (from project root)
    OR triggered via run_all.py
"""

import sys
import os

# ---------------------------------------------------------------------------
# Ensure project root is on the Python path
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — safe for scripts without a display
import matplotlib.pyplot as plt
import seaborn as sns

from config.paths import RAW_DATA_PATH, CHARTS_DIR


# =============================================================================
# CHART STYLE CONFIGURATION
# =============================================================================
# Set a consistent, clean visual style for all charts in the project.
# Using seaborn's 'whitegrid' for readability and a curated color palette.
sns.set_theme(style="whitegrid", font_scale=1.1)
PALETTE = sns.color_palette("Set2")       # Soft, colorblind-friendly palette
NO_SHOW_PALETTE = {0: "#4CAF50", 1: "#F44336"}  # Green = Showed, Red = No-show

# Standard figure size for consistency
FIG_SIZE = (10, 6)


def save_chart(fig, filename):
    """
    Save a matplotlib figure to the charts directory as a PNG.

    Parameters:
        fig (matplotlib.figure.Figure): The figure to save.
        filename (str): Name of the PNG file (without path).
    """
    filepath = os.path.join(CHARTS_DIR, filename)
    fig.savefig(filepath, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    -> Chart saved: {filepath}")


# =============================================================================
# STAGE 1: DATA LOADING & BASIC INSPECTION
# =============================================================================
def load_and_inspect(filepath):
    """
    Load the CSV file and print basic dataset information:
    shape, column names, data types, null counts, and descriptive statistics.

    Parameters:
        filepath (str): Path to the raw CSV file.

    Returns:
        pd.DataFrame: The loaded DataFrame.
    """
    print("\n--- Loading Dataset ---")
    df = pd.read_csv(filepath)
    print(f"    Loaded {filepath}")

    # --- Shape: how many rows and columns? ---
    print(f"\n--- Dataset Shape ---")
    print(f"    Rows:    {df.shape[0]:,}")
    print(f"    Columns: {df.shape[1]}")

    # --- Column names and data types ---
    print(f"\n--- Column Names & Data Types ---")
    for col in df.columns:
        print(f"    {col:20s} -> {df[col].dtype}")

    # --- Null/missing value check ---
    print(f"\n--- Missing Values ---")
    null_counts = df.isnull().sum()
    if null_counts.sum() == 0:
        print("    No missing values found! Dataset is complete.")
    else:
        print(null_counts[null_counts > 0])

    # --- Descriptive statistics for numeric columns ---
    print(f"\n--- Descriptive Statistics (Numeric) ---")
    print(df.describe().to_string())

    # --- Preview first 5 rows ---
    print(f"\n--- First 5 Rows ---")
    print(df.head().to_string())

    return df


# =============================================================================
# STAGE 2: EXPLORATORY QUESTIONS & VISUALIZATIONS
# =============================================================================

def q1_noshow_distribution(df):
    """
    Q1: What is the overall no-show rate?
    Shows the class distribution of the target variable.
    """
    print("\n" + "=" * 60)
    print("  Q1: What is the overall no-show rate?")
    print("=" * 60)

    # Count how many patients showed up vs. didn't
    counts = df["No-show"].value_counts()
    total = len(df)

    print(f"    Showed up (No):   {counts.get('No', 0):,}  ({counts.get('No', 0)/total*100:.1f}%)")
    print(f"    No-show   (Yes):  {counts.get('Yes', 0):,}  ({counts.get('Yes', 0)/total*100:.1f}%)")

    # --- Bar chart of no-show distribution ---
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(["Showed Up", "No-Show"], [counts.get("No", 0), counts.get("Yes", 0)],
                  color=["#4CAF50", "#F44336"], edgecolor="white", linewidth=1.5)

    # Add value labels on top of each bar
    for bar, count in zip(bars, [counts.get("No", 0), counts.get("Yes", 0)]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 500,
                f"{count:,}\n({count/total*100:.1f}%)",
                ha="center", va="bottom", fontweight="bold", fontsize=12)

    ax.set_title("Overall Appointment Outcome Distribution", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Appointments", fontsize=12)
    ax.set_ylim(0, counts.max() * 1.15)  # Add headroom for labels
    save_chart(fig, "01_noshow_distribution.png")


def q2_gender_vs_noshow(df):
    """
    Q2: Does gender affect no-show rates?
    Compare no-show rates between male and female patients.
    """
    print("\n" + "=" * 60)
    print("  Q2: Does gender affect no-show rates?")
    print("=" * 60)

    # Cross-tabulate gender with no-show, normalized by row to get percentages
    gender_noshow = pd.crosstab(df["Gender"], df["No-show"], normalize="index") * 100
    print(gender_noshow.round(2).to_string())

    # --- Grouped bar chart ---
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    gender_counts = df.groupby(["Gender", "No-show"]).size().unstack(fill_value=0)
    gender_counts.plot(kind="bar", ax=ax, color=["#4CAF50", "#F44336"],
                       edgecolor="white", linewidth=1.2)
    ax.set_title("Appointment Outcomes by Gender", fontsize=14, fontweight="bold")
    ax.set_xlabel("Gender", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.legend(["Showed Up", "No-Show"], title="Outcome")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    save_chart(fig, "02_gender_vs_noshow.png")


def q3_age_distribution(df):
    """
    Q3: How does age relate to no-show behavior?
    Compare age distributions for showed-up vs. no-show patients.
    """
    print("\n" + "=" * 60)
    print("  Q3: How does age relate to no-show behavior?")
    print("=" * 60)

    # Print mean and median age for each group
    for label in ["No", "Yes"]:
        subset = df[df["No-show"] == label]["Age"]
        status = "Showed Up" if label == "No" else "No-Show"
        print(f"    {status:12s} -> Mean age: {subset.mean():.1f}, Median: {subset.median():.0f}")

    # --- Overlapping histograms ---
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.hist(df[df["No-show"] == "No"]["Age"], bins=50, alpha=0.6,
            color="#4CAF50", label="Showed Up", density=True)
    ax.hist(df[df["No-show"] == "Yes"]["Age"], bins=50, alpha=0.6,
            color="#F44336", label="No-Show", density=True)
    ax.set_title("Age Distribution by Appointment Outcome", fontsize=14, fontweight="bold")
    ax.set_xlabel("Age", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.legend(fontsize=11)
    save_chart(fig, "03_age_distribution.png")


def q4_scholarship_vs_noshow(df):
    """
    Q4: Does enrollment in the Bolsa Familia scholarship program affect no-show rates?
    Scholarship is a welfare program indicator (1 = enrolled, 0 = not enrolled).
    """
    print("\n" + "=" * 60)
    print("  Q4: Does scholarship (Bolsa Familia) affect no-show rates?")
    print("=" * 60)

    # Calculate no-show rate for each scholarship status
    scholarship_rate = df.groupby("Scholarship")["No-show"].apply(
        lambda x: (x == "Yes").mean() * 100
    )
    for status, rate in scholarship_rate.items():
        label = "Enrolled" if status == 1 else "Not Enrolled"
        print(f"    {label:15s} -> No-show rate: {rate:.2f}%")

    # --- Bar chart ---
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(["Not Enrolled", "Enrolled"], scholarship_rate.values,
                  color=["#42A5F5", "#FF7043"], edgecolor="white", linewidth=1.5)
    for bar, rate in zip(bars, scholarship_rate.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{rate:.1f}%", ha="center", fontweight="bold", fontsize=13)
    ax.set_title("No-Show Rate by Scholarship Status", fontsize=14, fontweight="bold")
    ax.set_ylabel("No-Show Rate (%)", fontsize=12)
    ax.set_ylim(0, scholarship_rate.max() * 1.25)
    save_chart(fig, "04_scholarship_vs_noshow.png")


def q5_sms_received_vs_noshow(df):
    """
    Q5: Does receiving an SMS reminder reduce no-shows?
    Intuition: SMS reminders should lower the no-show rate.
    """
    print("\n" + "=" * 60)
    print("  Q5: Does receiving an SMS reminder reduce no-shows?")
    print("=" * 60)

    sms_rate = df.groupby("SMS_received")["No-show"].apply(
        lambda x: (x == "Yes").mean() * 100
    )
    for status, rate in sms_rate.items():
        label = "Received SMS" if status == 1 else "No SMS"
        print(f"    {label:15s} -> No-show rate: {rate:.2f}%")

    # --- Bar chart ---
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(["No SMS", "Received SMS"], sms_rate.values,
                  color=["#78909C", "#26A69A"], edgecolor="white", linewidth=1.5)
    for bar, rate in zip(bars, sms_rate.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{rate:.1f}%", ha="center", fontweight="bold", fontsize=13)
    ax.set_title("No-Show Rate by SMS Reminder Status", fontsize=14, fontweight="bold")
    ax.set_ylabel("No-Show Rate (%)", fontsize=12)
    ax.set_ylim(0, sms_rate.max() * 1.25)
    save_chart(fig, "05_sms_vs_noshow.png")


def q6_chronic_conditions_vs_noshow(df):
    """
    Q6: Do patients with chronic conditions (hypertension, diabetes) show up more?
    Hypothesis: chronic patients have more regular appointments and lower no-show rates.
    """
    print("\n" + "=" * 60)
    print("  Q6: Do chronic conditions (hypertension, diabetes) affect no-show rates?")
    print("=" * 60)

    conditions = ["Hipertension", "Diabetes", "Alcoholism"]
    rates = {}

    for cond in conditions:
        # No-show rate for patients WITH the condition (value == 1)
        rate_with = (df[df[cond] == 1]["No-show"] == "Yes").mean() * 100
        # No-show rate for patients WITHOUT the condition (value == 0)
        rate_without = (df[df[cond] == 0]["No-show"] == "Yes").mean() * 100
        rates[cond] = {"With": rate_with, "Without": rate_without}
        print(f"    {cond:15s} -> With: {rate_with:.2f}%  |  Without: {rate_without:.2f}%")

    # --- Grouped bar chart ---
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    x = np.arange(len(conditions))
    width = 0.35
    with_rates = [rates[c]["With"] for c in conditions]
    without_rates = [rates[c]["Without"] for c in conditions]

    bars1 = ax.bar(x - width/2, without_rates, width, label="Without Condition",
                   color="#90CAF9", edgecolor="white")
    bars2 = ax.bar(x + width/2, with_rates, width, label="With Condition",
                   color="#EF5350", edgecolor="white")

    ax.set_title("No-Show Rate by Chronic Condition", fontsize=14, fontweight="bold")
    ax.set_ylabel("No-Show Rate (%)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=11)
    ax.legend(fontsize=11)

    # Add value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f"{bar.get_height():.1f}%", ha="center", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f"{bar.get_height():.1f}%", ha="center", fontsize=9)

    save_chart(fig, "06_chronic_conditions_vs_noshow.png")


def q7_day_of_week_pattern(df):
    """
    Q7: Which day of the week has the highest no-show rate?
    We extract the day of the week from AppointmentDay.
    """
    print("\n" + "=" * 60)
    print("  Q7: Which day of the week has the highest no-show rate?")
    print("=" * 60)

    # Convert AppointmentDay to datetime to extract day name
    df_temp = df.copy()
    df_temp["AppointmentDay"] = pd.to_datetime(df_temp["AppointmentDay"])
    df_temp["DayOfWeek"] = df_temp["AppointmentDay"].dt.day_name()

    # Compute no-show rate by day
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_rates = df_temp.groupby("DayOfWeek")["No-show"].apply(
        lambda x: (x == "Yes").mean() * 100
    ).reindex(day_order).dropna()

    for day, rate in day_rates.items():
        marker = " <-- HIGHEST" if rate == day_rates.max() else ""
        print(f"    {day:12s} -> {rate:.2f}%{marker}")

    # --- Bar chart ---
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    colors = ["#F44336" if r == day_rates.max() else "#42A5F5" for r in day_rates.values]
    ax.bar(day_rates.index, day_rates.values, color=colors, edgecolor="white", linewidth=1.2)
    ax.set_title("No-Show Rate by Day of the Week", fontsize=14, fontweight="bold")
    ax.set_ylabel("No-Show Rate (%)", fontsize=12)
    ax.set_xticks(range(len(day_rates.index)))
    ax.set_xticklabels(day_rates.index, rotation=45, ha="right")

    # Add value labels
    for i, (day, rate) in enumerate(day_rates.items()):
        ax.text(i, rate + 0.2, f"{rate:.1f}%", ha="center", fontweight="bold", fontsize=10)

    save_chart(fig, "07_day_of_week_noshow.png")


def q8_lead_time_vs_noshow(df):
    """
    Q8: Does the gap between scheduling and appointment day affect no-shows?
    We compute appointment_lead_time = AppointmentDay - ScheduledDay in days.
    Hypothesis: longer lead times lead to more no-shows (people forget).
    """
    print("\n" + "=" * 60)
    print("  Q8: Does appointment lead time affect no-show rates?")
    print("=" * 60)

    df_temp = df.copy()
    df_temp["ScheduledDay"] = pd.to_datetime(df_temp["ScheduledDay"])
    df_temp["AppointmentDay"] = pd.to_datetime(df_temp["AppointmentDay"])

    # Lead time in days (can be 0 for same-day appointments)
    df_temp["lead_time"] = (df_temp["AppointmentDay"] - df_temp["ScheduledDay"]).dt.days

    # Print stats for each outcome group
    for label in ["No", "Yes"]:
        subset = df_temp[df_temp["No-show"] == label]["lead_time"]
        status = "Showed Up" if label == "No" else "No-Show"
        print(f"    {status:12s} -> Mean lead time: {subset.mean():.1f} days, "
              f"Median: {subset.median():.0f} days")

    # --- Box plot comparing lead times ---
    fig, ax = plt.subplots(figsize=FIG_SIZE)

    # Cap lead time at 60 days for cleaner visualization (outliers exist)
    plot_data = df_temp[df_temp["lead_time"].between(0, 60)]

    showed = plot_data[plot_data["No-show"] == "No"]["lead_time"]
    noshow = plot_data[plot_data["No-show"] == "Yes"]["lead_time"]

    bp = ax.boxplot([showed, noshow], labels=["Showed Up", "No-Show"],
                    patch_artist=True, widths=0.5,
                    medianprops=dict(color="black", linewidth=2))
    bp["boxes"][0].set_facecolor("#4CAF50")
    bp["boxes"][1].set_facecolor("#F44336")

    ax.set_title("Appointment Lead Time by Outcome (capped at 60 days)",
                 fontsize=14, fontweight="bold")
    ax.set_ylabel("Lead Time (days)", fontsize=12)
    save_chart(fig, "08_lead_time_vs_noshow.png")


def q9_top_neighbourhoods_noshow(df):
    """
    Q9: Which neighbourhoods have the highest no-show rates?
    We look at the top 15 neighbourhoods by appointment volume and their no-show rates.
    """
    print("\n" + "=" * 60)
    print("  Q9: Which neighbourhoods have the highest no-show rates?")
    print("=" * 60)

    # Focus on neighbourhoods with enough data (at least 500 appointments)
    # to avoid misleading rates from small samples
    neighbourhood_counts = df["Neighbourhood"].value_counts()
    big_neighbourhoods = neighbourhood_counts[neighbourhood_counts >= 500].index

    # Compute no-show rate for these neighbourhoods
    rates = df[df["Neighbourhood"].isin(big_neighbourhoods)].groupby("Neighbourhood")["No-show"].apply(
        lambda x: (x == "Yes").mean() * 100
    ).sort_values(ascending=False).head(15)

    print("    Top 15 neighbourhoods by no-show rate (min 500 appointments):")
    for hood, rate in rates.items():
        print(f"    {hood:30s} -> {rate:.2f}%")

    # --- Horizontal bar chart ---
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(rates.index[::-1], rates.values[::-1], color="#FF7043", edgecolor="white")
    ax.set_title("Top 15 Neighbourhoods by No-Show Rate (min 500 appts)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("No-Show Rate (%)", fontsize=12)

    # Add value labels
    for i, (rate) in enumerate(rates.values[::-1]):
        ax.text(rate + 0.2, i, f"{rate:.1f}%", va="center", fontsize=9)

    save_chart(fig, "09_top_neighbourhoods_noshow.png")


def q10_handicap_vs_noshow(df):
    """
    Q10: Does disability level (Handcap) affect no-show rates?
    The Handcap column ranges from 0 to 4, indicating severity levels.
    """
    print("\n" + "=" * 60)
    print("  Q10: Does disability level affect no-show rates?")
    print("=" * 60)

    handicap_rate = df.groupby("Handcap")["No-show"].apply(
        lambda x: (x == "Yes").mean() * 100
    )
    for level, rate in handicap_rate.items():
        count = (df["Handcap"] == level).sum()
        print(f"    Level {level} -> No-show: {rate:.2f}%  (n={count:,})")

    # --- Bar chart ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(handicap_rate.index.astype(str), handicap_rate.values,
           color=["#42A5F5", "#66BB6A", "#FFA726", "#EF5350", "#AB47BC"],
           edgecolor="white", linewidth=1.5)
    ax.set_title("No-Show Rate by Disability Level (Handcap)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Disability Level", fontsize=12)
    ax.set_ylabel("No-Show Rate (%)", fontsize=12)

    for i, rate in enumerate(handicap_rate.values):
        ax.text(i, rate + 0.3, f"{rate:.1f}%", ha="center", fontweight="bold", fontsize=11)

    ax.set_ylim(0, handicap_rate.max() * 1.25)
    save_chart(fig, "10_handicap_vs_noshow.png")


def q_bonus_correlation_heatmap(df):
    """
    BONUS: Correlation heatmap of all numeric features.
    This helps identify which features are correlated with each other
    and with the target variable.
    """
    print("\n" + "=" * 60)
    print("  BONUS: Correlation Heatmap of Numeric Features")
    print("=" * 60)

    # Create a copy with binary no-show for correlation
    df_corr = df.copy()
    df_corr["no_show_binary"] = (df_corr["No-show"] == "Yes").astype(int)

    # Select only numeric columns for correlation
    numeric_cols = ["Age", "Scholarship", "Hipertension", "Diabetes",
                    "Alcoholism", "Handcap", "SMS_received", "no_show_binary"]
    corr_matrix = df_corr[numeric_cols].corr()

    print(corr_matrix.round(3).to_string())

    # --- Heatmap ---
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Correlation Heatmap of Numeric Features", fontsize=14, fontweight="bold")
    save_chart(fig, "11_correlation_heatmap.png")


# =============================================================================
# MAIN FUNCTION — Runs the full EDA pipeline
# =============================================================================
def main():
    """Execute the complete EDA pipeline: load, inspect, and explore."""
    print("\n" + "*" * 70)
    print("*  SECTION 2: DATA LOADING & EXPLORATORY DATA ANALYSIS")
    print("*" * 70)

    # Step 1: Load and inspect the dataset
    df = load_and_inspect(RAW_DATA_PATH)

    # Step 2: Answer 10 exploratory questions with visualizations
    q1_noshow_distribution(df)
    q2_gender_vs_noshow(df)
    q3_age_distribution(df)
    q4_scholarship_vs_noshow(df)
    q5_sms_received_vs_noshow(df)
    q6_chronic_conditions_vs_noshow(df)
    q7_day_of_week_pattern(df)
    q8_lead_time_vs_noshow(df)
    q9_top_neighbourhoods_noshow(df)
    q10_handicap_vs_noshow(df)
    q_bonus_correlation_heatmap(df)

    print("\n" + "*" * 70)
    print(f"*  EDA COMPLETE — 11 charts saved to: {CHARTS_DIR}")
    print("*" * 70)


# ---------------------------------------------------------------------------
# Entry Point — allows running this script directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
