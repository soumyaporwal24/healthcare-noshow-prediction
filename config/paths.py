"""
paths.py — Centralized Path Configuration
==========================================
This module defines all file and directory paths used throughout the project.
By centralizing paths here, we avoid hardcoding paths in individual scripts,
making the project easier to maintain and relocate.

Usage:
    from config.paths import RAW_DATA_PATH, CHARTS_DIR
"""

import os

# ---------------------------------------------------------------------------
# Project Root
# ---------------------------------------------------------------------------
# We compute the project root dynamically by going one level up from this
# file's directory (config/). This ensures paths work regardless of where
# the project is cloned.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# Data Directories
# ---------------------------------------------------------------------------
# Raw data directory — place the Kaggle CSV here before running the pipeline
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

# ---------------------------------------------------------------------------
# Raw Dataset File Path
# ---------------------------------------------------------------------------
# The original Kaggle CSV file name
RAW_DATA_FILE = "noshowappointments-kagglev2-may-2016.csv"
RAW_DATA_PATH = os.path.join(RAW_DATA_DIR, RAW_DATA_FILE)

# ---------------------------------------------------------------------------
# Processed Dataset File Path
# ---------------------------------------------------------------------------
# After cleaning & feature engineering, the processed dataset is saved here
PROCESSED_DATA_FILE = "processed_appointments.csv"
PROCESSED_DATA_PATH = os.path.join(PROCESSED_DATA_DIR, PROCESSED_DATA_FILE)

# ---------------------------------------------------------------------------
# Output Directories
# ---------------------------------------------------------------------------
# All generated outputs (charts, model artifacts, reports) go here
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
CHARTS_DIR = os.path.join(OUTPUTS_DIR, "charts")
MODELS_DIR = os.path.join(OUTPUTS_DIR, "models")

# ---------------------------------------------------------------------------
# Source Code Directory
# ---------------------------------------------------------------------------
SRC_DIR = os.path.join(PROJECT_ROOT, "src")

# ---------------------------------------------------------------------------
# Directory Auto-Creation
# ---------------------------------------------------------------------------
# Ensure all required directories exist when this module is imported.
# This prevents FileNotFoundError when scripts try to save outputs.
REQUIRED_DIRS = [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    CHARTS_DIR,
    MODELS_DIR,
]

for directory in REQUIRED_DIRS:
    os.makedirs(directory, exist_ok=True)


# ---------------------------------------------------------------------------
# Quick Sanity Check (runs only when this file is executed directly)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  Healthcare No-Show Prediction — Path Configuration")
    print("=" * 60)
    print(f"  Project Root      : {PROJECT_ROOT}")
    print(f"  Raw Data Path     : {RAW_DATA_PATH}")
    print(f"  Processed Data    : {PROCESSED_DATA_PATH}")
    print(f"  Charts Directory  : {CHARTS_DIR}")
    print(f"  Models Directory  : {MODELS_DIR}")
    print("=" * 60)

    # Check if the raw dataset exists
    if os.path.exists(RAW_DATA_PATH):
        print("  [OK] Raw dataset found!")
    else:
        print(f"  [WARNING] Raw dataset NOT found at: {RAW_DATA_PATH}")
        print(f"     Please download it from Kaggle and place it in: {RAW_DATA_DIR}")
    print("=" * 60)
