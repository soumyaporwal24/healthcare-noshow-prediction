"""
run_all.py — Full Pipeline Orchestrator
========================================
This script runs the entire Healthcare No-Show Prediction pipeline end to end.
Each stage is timed and logged so you can see exactly how long each step takes.

Usage:
    python run_all.py

Pipeline Stages:
    1. Data Loading & Exploratory Data Analysis (EDA)
    2. Data Cleaning & Feature Engineering
    3. Model Training & Evaluation
    4. Insights Summary

The orchestrator imports and calls each stage's main() function in sequence.
If any stage fails, the pipeline stops and prints a clear error message.
"""

import time
import sys
import os

# ---------------------------------------------------------------------------
# Ensure the project root is on the Python path so imports work correctly
# regardless of where the script is called from.
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)


def format_duration(seconds):
    """Convert seconds into a human-readable string (e.g., '1m 23.4s')."""
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes = int(seconds // 60)
    remaining = seconds % 60
    return f"{minutes}m {remaining:.2f}s"


def run_stage(stage_number, stage_name, stage_function):
    """
    Run a single pipeline stage with timing and error handling.

    Parameters:
        stage_number (int): The stage number for display purposes.
        stage_name (str): Human-readable name of the stage.
        stage_function (callable): The function to execute for this stage.
    """
    print("\n" + "=" * 70)
    print(f"  STAGE {stage_number}: {stage_name}")
    print("=" * 70)

    start_time = time.time()

    try:
        stage_function()
        elapsed = time.time() - start_time
        print(f"\n  [OK] Stage {stage_number} completed in {format_duration(elapsed)}")
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"\n  [FAIL] Stage {stage_number} FAILED after {format_duration(elapsed)}")
        print(f"     Error: {e}")
        raise  # Re-raise so the pipeline stops on failure


def main():
    """Run the full prediction pipeline from data loading to insights."""

    print("\n" + "#" * 70)
    print("#" + " " * 68 + "#")
    print("#   HEALTHCARE APPOINTMENT NO-SHOW PREDICTION PIPELINE" + " " * 15 + "#")
    print("#" + " " * 68 + "#")
    print("#" * 70)

    pipeline_start = time.time()

    # -------------------------------------------------------------------
    # Stage 1: Data Loading & Exploratory Data Analysis
    # -------------------------------------------------------------------
    from src.eda import main as eda_main
    run_stage(1, "Data Loading & Exploratory Data Analysis", eda_main)

    # -------------------------------------------------------------------
    # Stage 2: Data Cleaning & Feature Engineering
    # -------------------------------------------------------------------
    from src.data_cleaning import main as cleaning_main
    run_stage(2, "Data Cleaning & Feature Engineering", cleaning_main)

    # -------------------------------------------------------------------
    # Stage 3: Model Training & Evaluation
    # -------------------------------------------------------------------
    from src.model_training import main as model_main
    run_stage(3, "Model Training & Evaluation", model_main)

    # -------------------------------------------------------------------
    # Stage 4: Insights Summary
    # -------------------------------------------------------------------
    from src.insights import main as insights_main
    run_stage(4, "Insights Summary", insights_main)

    # -------------------------------------------------------------------
    # Pipeline Summary
    # -------------------------------------------------------------------
    total_elapsed = time.time() - pipeline_start
    print("\n" + "#" * 70)
    print(f"#  PIPELINE COMPLETE -- Total time: {format_duration(total_elapsed)}")
    print(f"#  Charts saved to: outputs/charts/")
    print(f"#  Model saved to: outputs/models/")
    print("#" * 70 + "\n")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
