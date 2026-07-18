"""
data_cleaning.py — Data Cleaning & Feature Engineering
========================================================
This script takes the raw Medical Appointment No-Show dataset and transforms
it into a clean, model-ready DataFrame. Every transformation is documented
inline so you can explain each step in an interview.

Pipeline Steps:
    1. Column name cleanup (standardize casing & naming)
    2. Convert date strings to proper datetime objects
    3. Engineer new features: appointment_lead_time, day_of_week
    4. Handle data quality issues (negative ages, negative lead times)
    5. Drop raw ID and date columns (no longer needed after engineering)
    6. Encode categorical variables (Gender, Neighbourhood, day_of_week)
    7. Binary encode the target variable (No-show: Yes=1, No=0)
    8. Save the processed DataFrame to data/processed/

Usage:
    python -m src.data_cleaning    (from project root)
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

from config.paths import RAW_DATA_PATH, PROCESSED_DATA_PATH


# =============================================================================
# STEP 1: LOAD RAW DATA
# =============================================================================
def load_raw_data(filepath):
    """
    Load the raw CSV dataset.

    Parameters:
        filepath (str): Path to the raw CSV file.

    Returns:
        pd.DataFrame: Raw DataFrame as loaded from CSV.
    """
    print("\n--- Step 1: Loading raw data ---")
    df = pd.read_csv(filepath)
    print(f"    Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"    Original columns: {list(df.columns)}")
    return df


# =============================================================================
# STEP 2: COLUMN NAME CLEANUP
# =============================================================================
def clean_column_names(df):
    """
    Standardize column names to snake_case for consistency.

    The raw dataset has inconsistent casing:
      - 'PatientId' (camelCase)
      - 'AppointmentID' (PascalCase with caps ID)
      - 'No-show' (hyphenated)
      - 'Hipertension' (Portuguese spelling — we keep the original meaning
        but rename for clarity)
      - 'Handcap' (typo in original dataset — should be 'handicap')

    We rename everything to clean, consistent snake_case.

    Parameters:
        df (pd.DataFrame): DataFrame with original column names.

    Returns:
        pd.DataFrame: DataFrame with cleaned column names.
    """
    print("\n--- Step 2: Cleaning column names ---")

    # Define the renaming map: original_name -> clean_name
    rename_map = {
        "PatientId": "patient_id",
        "AppointmentID": "appointment_id",
        "Gender": "gender",
        "ScheduledDay": "scheduled_day",
        "AppointmentDay": "appointment_day",
        "Age": "age",
        "Neighbourhood": "neighbourhood",
        "Scholarship": "scholarship",
        "Hipertension": "hypertension",    # Fix Portuguese spelling
        "Diabetes": "diabetes",
        "Alcoholism": "alcoholism",
        "Handcap": "handicap",             # Fix typo in original dataset
        "SMS_received": "sms_received",
        "No-show": "no_show",              # Remove hyphen, use underscore
    }

    df = df.rename(columns=rename_map)
    print(f"    Renamed columns: {list(df.columns)}")
    return df


# =============================================================================
# STEP 3: DATETIME CONVERSION
# =============================================================================
def convert_datetimes(df):
    """
    Convert scheduled_day and appointment_day from strings to datetime objects.

    The raw data has ISO 8601 timestamps:
      - scheduled_day:   '2016-04-29T18:38:08Z'  (includes time component)
      - appointment_day: '2016-04-29T00:00:00Z'  (time is always midnight)

    We parse both to datetime. For appointment_day, we only care about the
    date portion (the time is meaningless — always 00:00:00).

    Parameters:
        df (pd.DataFrame): DataFrame with string date columns.

    Returns:
        pd.DataFrame: DataFrame with proper datetime columns.
    """
    print("\n--- Step 3: Converting date columns to datetime ---")

    # Parse the ISO 8601 strings into pandas datetime objects
    df["scheduled_day"] = pd.to_datetime(df["scheduled_day"])
    df["appointment_day"] = pd.to_datetime(df["appointment_day"])

    print(f"    scheduled_day dtype:   {df['scheduled_day'].dtype}")
    print(f"    appointment_day dtype: {df['appointment_day'].dtype}")
    print(f"    Date range: {df['appointment_day'].min().date()} to "
          f"{df['appointment_day'].max().date()}")

    return df


# =============================================================================
# STEP 4: FEATURE ENGINEERING
# =============================================================================
def engineer_features(df):
    """
    Create new features from existing columns:

    1. appointment_lead_time:
       - Days between when the appointment was scheduled and the actual
         appointment date.
       - Formula: appointment_day - scheduled_day (in days)
       - Insight from EDA: longer lead times correlate with higher no-show rates
         (patients forget about appointments booked far in advance).

    2. day_of_week:
       - Day of the week for the appointment (Monday=0, Sunday=6).
       - Insight from EDA: Saturday had the highest no-show rate.

    Parameters:
        df (pd.DataFrame): DataFrame with datetime columns.

    Returns:
        pd.DataFrame: DataFrame with new engineered features.
    """
    print("\n--- Step 4: Engineering new features ---")

    # --- Feature 1: Appointment Lead Time (in days) ---
    # We normalize both to date-only (strip time) before computing the
    # difference, because scheduled_day has a time component but
    # appointment_day is always midnight.
    df["appointment_lead_time"] = (
        df["appointment_day"].dt.normalize() - df["scheduled_day"].dt.normalize()
    ).dt.days

    print(f"    appointment_lead_time -> min: {df['appointment_lead_time'].min()}, "
          f"max: {df['appointment_lead_time'].max()}, "
          f"mean: {df['appointment_lead_time'].mean():.1f}")

    # --- Feature 2: Day of Week ---
    # Extract the day of the week as an integer (Monday=0, Sunday=6)
    df["day_of_week"] = df["appointment_day"].dt.dayofweek

    print(f"    day_of_week -> unique values: {sorted(df['day_of_week'].unique())}")

    return df


# =============================================================================
# STEP 5: DATA QUALITY FIXES
# =============================================================================
def fix_data_quality(df):
    """
    Handle known data quality issues in this dataset:

    1. Negative ages: A small number of records have age < 0, which is invalid.
       We remove these rows.

    2. Negative lead times: Some appointments have scheduled_day AFTER
       appointment_day (lead_time < 0). These are data entry errors.
       We remove these rows.

    Parameters:
        df (pd.DataFrame): DataFrame potentially containing invalid records.

    Returns:
        pd.DataFrame: Cleaned DataFrame with invalid records removed.
    """
    print("\n--- Step 5: Fixing data quality issues ---")
    initial_count = len(df)

    # --- Fix 1: Remove rows with negative ages ---
    negative_age_count = (df["age"] < 0).sum()
    if negative_age_count > 0:
        print(f"    Removing {negative_age_count} rows with negative age")
        df = df[df["age"] >= 0]

    # --- Fix 2: Remove rows with negative lead times ---
    negative_lead_count = (df["appointment_lead_time"] < 0).sum()
    if negative_lead_count > 0:
        print(f"    Removing {negative_lead_count} rows with negative lead time")
        df = df[df["appointment_lead_time"] >= 0]

    rows_removed = initial_count - len(df)
    print(f"    Total rows removed: {rows_removed} "
          f"({rows_removed/initial_count*100:.2f}%)")
    print(f"    Remaining rows: {len(df):,}")

    return df


# =============================================================================
# STEP 6: DROP RAW ID AND DATE COLUMNS
# =============================================================================
def drop_raw_columns(df):
    """
    Drop columns that are no longer needed after feature engineering:

    - patient_id: Unique patient identifier — not a predictive feature.
    - appointment_id: Unique appointment identifier — not a predictive feature.
    - scheduled_day: Already used to compute appointment_lead_time.
    - appointment_day: Already used to compute day_of_week and lead_time.

    We keep these until this step (rather than dropping earlier) so that
    all previous steps can reference them if needed for debugging.

    Parameters:
        df (pd.DataFrame): DataFrame with raw columns still present.

    Returns:
        pd.DataFrame: DataFrame with raw columns removed.
    """
    print("\n--- Step 6: Dropping raw ID and date columns ---")

    cols_to_drop = ["patient_id", "appointment_id", "scheduled_day", "appointment_day"]
    df = df.drop(columns=cols_to_drop)
    print(f"    Dropped: {cols_to_drop}")
    print(f"    Remaining columns: {list(df.columns)}")

    return df


# =============================================================================
# STEP 7: ENCODE CATEGORICAL VARIABLES
# =============================================================================
def encode_categoricals(df):
    """
    Encode categorical variables into numeric form for ML models.

    Encoding strategy:
    1. gender: Binary encode (F=0, M=1) — only 2 values
    2. neighbourhood: Label encode (integer per unique value) — too many
       categories for one-hot encoding (81 unique neighbourhoods would create
       81 new columns). Label encoding is reasonable for tree-based models
       like Random Forest, which can handle ordinal-looking integers.
    3. day_of_week: Already numeric (0-6), but we could one-hot encode it
       if we wanted to treat each day independently. For Random Forest,
       keeping it as an integer is fine since the model can split on it.

    Parameters:
        df (pd.DataFrame): DataFrame with categorical string columns.

    Returns:
        pd.DataFrame: DataFrame with all features as numeric values.
    """
    print("\n--- Step 7: Encoding categorical variables ---")

    # --- Encode gender: F -> 0, M -> 1 ---
    df["gender"] = df["gender"].map({"F": 0, "M": 1})
    print(f"    gender: F->0, M->1  |  Distribution: {df['gender'].value_counts().to_dict()}")

    # --- Encode neighbourhood: Label encoding ---
    # Use pandas Categorical to assign a consistent integer to each neighbourhood
    df["neighbourhood"] = df["neighbourhood"].astype("category").cat.codes
    n_unique = df["neighbourhood"].nunique()
    print(f"    neighbourhood: Label encoded into {n_unique} unique integer codes")

    # --- day_of_week: Already numeric (0=Monday ... 6=Sunday), no encoding needed ---
    print(f"    day_of_week: Already numeric (0=Mon, 6=Sun), keeping as-is")

    return df


# =============================================================================
# STEP 8: ENCODE TARGET VARIABLE
# =============================================================================
def encode_target(df):
    """
    Binary encode the target variable (no_show).

    Original values:
      - 'No'  = Patient showed up    -> 0
      - 'Yes' = Patient was a no-show -> 1

    Note the somewhat confusing naming in the original dataset:
    'No-show: No' means the patient DID show up.
    'No-show: Yes' means the patient DID NOT show up.

    Parameters:
        df (pd.DataFrame): DataFrame with string target column.

    Returns:
        pd.DataFrame: DataFrame with binary target column.
    """
    print("\n--- Step 8: Encoding target variable (no_show) ---")

    df["no_show"] = df["no_show"].map({"No": 0, "Yes": 1})
    print(f"    no_show: No->0 (showed up), Yes->1 (no-show)")
    print(f"    Distribution: {df['no_show'].value_counts().to_dict()}")
    print(f"    No-show rate: {df['no_show'].mean()*100:.2f}%")

    return df


# =============================================================================
# STEP 9: FINAL VALIDATION & SAVE
# =============================================================================
def validate_and_save(df, output_path):
    """
    Run final validation checks and save the processed DataFrame to CSV.

    Validation checks:
    - No null values remaining
    - All columns are numeric
    - Target column exists and is binary (0/1)

    Parameters:
        df (pd.DataFrame): Fully processed DataFrame.
        output_path (str): Path to save the processed CSV.
    """
    print("\n--- Step 9: Final validation & save ---")

    # --- Check for nulls ---
    null_count = df.isnull().sum().sum()
    if null_count == 0:
        print("    [OK] No null values")
    else:
        print(f"    [WARNING] Found {null_count} null values!")
        print(df.isnull().sum()[df.isnull().sum() > 0])

    # --- Check all columns are numeric ---
    non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
    if len(non_numeric) == 0:
        print("    [OK] All columns are numeric")
    else:
        print(f"    [WARNING] Non-numeric columns remaining: {non_numeric}")

    # --- Check target is binary ---
    target_values = set(df["no_show"].unique())
    if target_values == {0, 1}:
        print("    [OK] Target variable is binary (0, 1)")
    else:
        print(f"    [WARNING] Unexpected target values: {target_values}")

    # --- Print final shape and column list ---
    print(f"\n    Final shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"    Final columns: {list(df.columns)}")
    print(f"\n    Data types:")
    for col in df.columns:
        print(f"      {col:25s} -> {df[col].dtype}")

    # --- Save to CSV ---
    df.to_csv(output_path, index=False)
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\n    Saved processed data to: {output_path}")
    print(f"    File size: {file_size_mb:.2f} MB")

    return df


# =============================================================================
# MAIN FUNCTION — Runs the full cleaning & feature engineering pipeline
# =============================================================================
def main():
    """Execute the complete data cleaning and feature engineering pipeline."""
    print("\n" + "*" * 70)
    print("*  SECTION 3: DATA CLEANING & FEATURE ENGINEERING")
    print("*" * 70)

    # Run each step in sequence — the output of each step feeds into the next
    df = load_raw_data(RAW_DATA_PATH)
    df = clean_column_names(df)
    df = convert_datetimes(df)
    df = engineer_features(df)
    df = fix_data_quality(df)
    df = drop_raw_columns(df)
    df = encode_categoricals(df)
    df = encode_target(df)
    df = validate_and_save(df, PROCESSED_DATA_PATH)

    print("\n" + "*" * 70)
    print("*  DATA CLEANING & FEATURE ENGINEERING COMPLETE")
    print("*" * 70)

    return df


# ---------------------------------------------------------------------------
# Entry Point — allows running this script directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
