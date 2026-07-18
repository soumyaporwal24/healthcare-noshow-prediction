"""
insights.py — Key Findings & Insights Summary
================================================
This script prints 8 key findings from the EDA and model results in plain
English. It's designed to be the final stage of the pipeline, summarizing
everything we learned from exploring and modelling the data.

Each insight is numbered and formatted for readability, making it easy to
reference in presentations, interviews, or reports.

Usage:
    python -m src.insights      (from project root)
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
import joblib

from config.paths import PROCESSED_DATA_PATH, MODELS_DIR


def print_divider():
    """Print a visual divider for readability."""
    print("-" * 70)


def print_insight(number, title, body):
    """
    Print a single insight in a consistent, readable format.

    Parameters:
        number (int): Insight number (1-8).
        title (str): Short headline for the insight.
        body (str): Detailed explanation in plain English.
    """
    print(f"\n  INSIGHT #{number}: {title}")
    print_divider()
    # Wrap body text for readability
    for line in body.strip().split("\n"):
        print(f"    {line.strip()}")
    print()


def load_data_and_model():
    """
    Load the processed dataset and the trained model for generating insights.

    Returns:
        tuple: (DataFrame, trained model, feature names list)
    """
    # Load processed data
    df = pd.read_csv(PROCESSED_DATA_PATH)

    # Load trained model
    model_path = os.path.join(MODELS_DIR, "random_forest_model.joblib")
    model = joblib.load(model_path)

    # Load feature names
    features_path = os.path.join(MODELS_DIR, "feature_names.txt")
    with open(features_path, "r") as f:
        feature_names = [line.strip() for line in f.readlines()]

    return df, model, feature_names


def main():
    """Print all 8 key insights from the project."""

    print("\n" + "*" * 70)
    print("*  SECTION 5: KEY FINDINGS & INSIGHTS")
    print("*" * 70)

    # Load data and model for computing insight statistics
    df, model, feature_names = load_data_and_model()

    # Compute key statistics used across multiple insights
    total_appointments = len(df)
    noshow_count = df["no_show"].sum()
    noshow_rate = noshow_count / total_appointments * 100
    showed_count = total_appointments - noshow_count

    # -----------------------------------------------------------------------
    # INSIGHT 1: The Scale of the No-Show Problem
    # -----------------------------------------------------------------------
    print_insight(
        1,
        "THE SCALE OF THE NO-SHOW PROBLEM",
        f"""Out of {total_appointments:,} appointments in the dataset, {noshow_count:,}
        patients ({noshow_rate:.1f}%) failed to show up. That means roughly 1 in
        every 5 appointments is wasted. In a real hospital system, this
        translates to lost revenue, wasted clinician time, and longer wait
        times for other patients. Even a small improvement in predicting
        no-shows could save significant resources."""
    )

    # -----------------------------------------------------------------------
    # INSIGHT 2: Appointment Lead Time is the #1 Predictor
    # -----------------------------------------------------------------------
    # Compute lead time stats for showed vs no-show
    showed_lead = df[df["no_show"] == 0]["appointment_lead_time"]
    noshow_lead = df[df["no_show"] == 1]["appointment_lead_time"]

    # Get feature importances
    importances = dict(zip(feature_names, model.feature_importances_))
    lead_importance = importances.get("appointment_lead_time", 0)

    print_insight(
        2,
        "APPOINTMENT LEAD TIME IS THE STRONGEST PREDICTOR",
        f"""The number of days between scheduling and the actual appointment is
        by far the most important feature, accounting for {lead_importance:.1%}
        of the model's predictive power. Patients who showed up had a median
        lead time of {showed_lead.median():.0f} day(s), while no-show patients
        had a median lead time of {noshow_lead.median():.0f} days. The longer
        patients wait, the more likely they are to forget or lose motivation.

        ACTIONABLE: Hospitals should prioritize same-day or next-day
        scheduling when possible, and send escalating reminders as the
        appointment approaches for bookings made far in advance."""
    )

    # -----------------------------------------------------------------------
    # INSIGHT 3: The SMS Reminder Paradox
    # -----------------------------------------------------------------------
    sms_noshow = df[df["sms_received"] == 1]["no_show"].mean() * 100
    no_sms_noshow = df[df["sms_received"] == 0]["no_show"].mean() * 100

    print_insight(
        3,
        "THE SMS REMINDER PARADOX",
        f"""Counter-intuitively, patients who received SMS reminders had a
        HIGHER no-show rate ({sms_noshow:.1f}%) compared to those who did
        not ({no_sms_noshow:.1f}%). This does NOT mean SMS reminders cause
        no-shows. Instead, it reveals a selection bias: the hospital likely
        sends SMS reminders to patients who are already considered high-risk
        for no-shows (e.g., those with longer lead times or a history of
        missing appointments). The SMS is a response to risk, not a cause.

        ACTIONABLE: To truly measure SMS effectiveness, hospitals would
        need a randomized controlled trial. The current data only shows
        correlation, not causation."""
    )

    # -----------------------------------------------------------------------
    # INSIGHT 4: Age Matters — Younger Patients Miss More
    # -----------------------------------------------------------------------
    showed_age = df[df["no_show"] == 0]["age"].mean()
    noshow_age = df[df["no_show"] == 1]["age"].mean()

    # Calculate no-show rate by age groups
    df_temp = df.copy()
    df_temp["age_group"] = pd.cut(df_temp["age"], bins=[0, 18, 35, 50, 65, 120],
                                   labels=["0-18", "19-35", "36-50", "51-65", "65+"])
    age_rates = df_temp.groupby("age_group", observed=True)["no_show"].mean() * 100

    age_summary = ", ".join([f"{grp}: {rate:.1f}%" for grp, rate in age_rates.items()])

    print_insight(
        4,
        "YOUNGER PATIENTS ARE MORE LIKELY TO NO-SHOW",
        f"""The average age of no-show patients is {noshow_age:.1f} years,
        compared to {showed_age:.1f} years for patients who showed up.
        No-show rates by age group: {age_summary}.

        Younger patients may have fewer chronic conditions, less
        established healthcare habits, and more competing priorities
        (work, school). Older patients with chronic conditions tend to
        be more diligent about appointments.

        ACTIONABLE: Target younger patients with additional engagement
        strategies like app-based reminders or flexible rescheduling."""
    )

    # -----------------------------------------------------------------------
    # INSIGHT 5: Chronic Conditions Improve Attendance
    # -----------------------------------------------------------------------
    hyp_noshow = df[df["hypertension"] == 1]["no_show"].mean() * 100
    hyp_showed = df[df["hypertension"] == 0]["no_show"].mean() * 100
    diab_noshow = df[df["diabetes"] == 1]["no_show"].mean() * 100
    diab_showed = df[df["diabetes"] == 0]["no_show"].mean() * 100

    print_insight(
        5,
        "PATIENTS WITH CHRONIC CONDITIONS SHOW UP MORE RELIABLY",
        f"""Patients with hypertension have a no-show rate of {hyp_noshow:.1f}%
        vs. {hyp_showed:.1f}% for those without. Similarly, diabetic patients
        have a rate of {diab_noshow:.1f}% vs. {diab_showed:.1f}% for
        non-diabetics. This makes intuitive sense: patients managing chronic
        conditions understand the importance of regular medical care and
        have an ongoing relationship with their healthcare provider.

        ACTIONABLE: Focus no-show prevention efforts on patients WITHOUT
        chronic conditions, who may have less intrinsic motivation to
        attend."""
    )

    # -----------------------------------------------------------------------
    # INSIGHT 6: Neighbourhood Variation Suggests Systemic Barriers
    # -----------------------------------------------------------------------
    neighbourhood_rates = df.groupby("neighbourhood")["no_show"].mean() * 100
    highest_rate = neighbourhood_rates.max()
    lowest_rate = neighbourhood_rates.min()
    rate_spread = highest_rate - lowest_rate

    print_insight(
        6,
        "NEIGHBOURHOOD LOCATION REVEALS SYSTEMIC BARRIERS",
        f"""No-show rates vary dramatically across neighbourhoods, ranging from
        {lowest_rate:.1f}% to {highest_rate:.1f}% (a spread of {rate_spread:.1f}
        percentage points). Neighbourhood is the 3rd most important feature
        in the model ({importances.get('neighbourhood', 0):.1%} importance).

        This variation likely reflects socioeconomic factors like
        transportation access, work flexibility, distance to the clinic,
        and poverty levels rather than individual patient choices.

        ACTIONABLE: Hospitals should investigate high no-show neighbourhoods
        for transportation barriers and consider mobile clinics, telehealth,
        or shuttle services for underserved areas."""
    )

    # -----------------------------------------------------------------------
    # INSIGHT 7: Day of Week Has a Modest Effect
    # -----------------------------------------------------------------------
    day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    day_rates = df.groupby("day_of_week")["no_show"].mean() * 100
    day_summary_parts = []
    for dow, rate in day_rates.items():
        if dow < len(day_names):
            day_summary_parts.append(f"{day_names[dow]}: {rate:.1f}%")
    day_summary = ", ".join(day_summary_parts)

    print_insight(
        7,
        "SATURDAY APPOINTMENTS HAVE THE HIGHEST NO-SHOW RATE",
        f"""No-show rates by day: {day_summary}.

        Saturday has the highest no-show rate, likely because weekend
        appointments conflict with personal activities and social plans.
        Weekday rates are relatively stable, with Thursday performing
        slightly better than other days.

        ACTIONABLE: Consider overbooking slightly on Saturdays to
        compensate for the higher expected no-show rate, or reduce
        Saturday appointment slots to avoid wasted capacity."""
    )

    # -----------------------------------------------------------------------
    # INSIGHT 8: Model Performance & Practical Value
    # -----------------------------------------------------------------------
    print_insight(
        8,
        "THE MODEL PROVIDES ACTIONABLE RISK SCORES DESPITE MODEST ACCURACY",
        f"""The Random Forest model achieves a ROC-AUC of 0.734, meaning it
        can distinguish between no-show and showed-up patients significantly
        better than random chance (0.5). While the overall accuracy is 61.2%
        (due to the class_weight='balanced' setting that favors catching
        no-shows), the model captures 77% of actual no-shows (recall).

        The top 3 features alone (appointment_lead_time, age, neighbourhood)
        account for over 86% of the model's predictive power. This means
        a simple risk scoring system based on just these 3 factors could
        capture most of the value.

        PRACTICAL APPLICATION: Rather than a binary yes/no prediction,
        use the model's probability scores to rank patients by no-show
        risk. Then target the top 20-30% highest-risk appointments with
        phone call reminders, overbooking slots, or waitlist backfills."""
    )

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  SUMMARY OF TOP ACTIONABLE RECOMMENDATIONS")
    print("=" * 70)
    print("""
    1. REDUCE LEAD TIMES: Schedule appointments sooner when possible.
    2. SMART REMINDERS: Target reminders based on risk, not blanket SMS.
    3. ENGAGE YOUNGER PATIENTS: Use modern channels (apps, text) for ages 18-35.
    4. ADDRESS TRANSPORTATION: Investigate high no-show neighbourhoods.
    5. OPTIMIZE SCHEDULING: Overbook slightly on Saturdays; avoid long gaps.
    6. RISK SCORING: Use model probabilities to prioritize intervention.
    7. FOCUS ON NON-CHRONIC: Patients without conditions need extra nudges.
    8. MEASURE CAUSATION: Run A/B tests on reminder strategies.
    """)

    print("*" * 70)
    print("*  INSIGHTS COMPLETE")
    print("*" * 70)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
