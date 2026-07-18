"""
model_training.py — Model Training & Evaluation
==================================================
This script loads the processed (cleaned & engineered) dataset, trains a
Random Forest Classifier, and evaluates its performance with multiple metrics.

Pipeline Steps:
    1. Load the processed dataset
    2. Split features (X) from target (y)
    3. Train/test split (80/20, stratified on target)
    4. Train a Random Forest Classifier
    5. Generate predictions and probabilities
    6. Evaluate: accuracy, confusion matrix, classification report, ROC-AUC
    7. Plot and save: ROC curve, confusion matrix heatmap, feature importance
    8. Save the trained model to disk

Usage:
    python -m src.model_training   (from project root)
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
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)

from config.paths import PROCESSED_DATA_PATH, CHARTS_DIR, MODELS_DIR

# ---------------------------------------------------------------------------
# Chart style — consistent with EDA charts
# ---------------------------------------------------------------------------
sns.set_theme(style="whitegrid", font_scale=1.1)


# =============================================================================
# STEP 1: LOAD PROCESSED DATA
# =============================================================================
def load_processed_data(filepath):
    """
    Load the cleaned, feature-engineered dataset.

    Parameters:
        filepath (str): Path to the processed CSV.

    Returns:
        pd.DataFrame: The processed DataFrame, ready for modelling.
    """
    print("\n--- Step 1: Loading processed data ---")
    df = pd.read_csv(filepath)
    print(f"    Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"    Columns: {list(df.columns)}")
    return df


# =============================================================================
# STEP 2: SEPARATE FEATURES AND TARGET
# =============================================================================
def split_features_target(df, target_col="no_show"):
    """
    Separate the DataFrame into feature matrix (X) and target vector (y).

    Parameters:
        df (pd.DataFrame): The full processed dataset.
        target_col (str): Name of the target column.

    Returns:
        tuple: (X, y) where X is the feature DataFrame and y is the target Series.
    """
    print("\n--- Step 2: Separating features (X) and target (y) ---")

    # X = all columns except the target
    X = df.drop(columns=[target_col])

    # y = just the target column
    y = df[target_col]

    print(f"    Features (X): {X.shape[1]} columns -> {list(X.columns)}")
    print(f"    Target (y):   '{target_col}' -> {y.value_counts().to_dict()}")
    print(f"    Positive class rate (no-show): {y.mean()*100:.2f}%")

    return X, y


# =============================================================================
# STEP 3: TRAIN/TEST SPLIT
# =============================================================================
def perform_train_test_split(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets.

    We use stratified splitting to ensure both sets have the same proportion
    of no-show vs. showed-up appointments. This is important because our
    dataset is imbalanced (~80/20 split).

    Parameters:
        X (pd.DataFrame): Feature matrix.
        y (pd.Series): Target vector.
        test_size (float): Fraction of data to reserve for testing (default 20%).
        random_state (int): Random seed for reproducibility.

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    print("\n--- Step 3: Train/test split (80/20, stratified) ---")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # Ensures both sets have ~20% no-show rate
    )

    print(f"    Training set: {X_train.shape[0]:,} rows ({(1-test_size)*100:.0f}%)")
    print(f"    Test set:     {X_test.shape[0]:,} rows ({test_size*100:.0f}%)")
    print(f"    Train no-show rate: {y_train.mean()*100:.2f}%")
    print(f"    Test  no-show rate: {y_test.mean()*100:.2f}%")

    return X_train, X_test, y_train, y_test


# =============================================================================
# STEP 4: TRAIN RANDOM FOREST CLASSIFIER
# =============================================================================
def train_random_forest(X_train, y_train):
    """
    Train a Random Forest Classifier.

    Hyperparameters chosen:
      - n_estimators=200: Number of trees. More trees = better performance
        but slower training. 200 is a good balance for ~100K rows.
      - max_depth=15: Limits tree depth to prevent overfitting. Without this,
        trees can grow very deep and memorize the training data.
      - min_samples_split=10: Minimum samples required to split a node.
        Higher values prevent the model from learning overly specific rules.
      - min_samples_leaf=5: Minimum samples in a leaf node. Ensures each
        prediction is based on at least 5 training examples.
      - class_weight='balanced': Automatically adjusts weights inversely
        proportional to class frequencies. This helps the model pay more
        attention to the minority class (no-shows at ~20%).
      - random_state=42: For reproducible results.
      - n_jobs=-1: Use all CPU cores for parallel training.

    Parameters:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training labels.

    Returns:
        RandomForestClassifier: The trained model.
    """
    print("\n--- Step 4: Training Random Forest Classifier ---")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    print("    Hyperparameters:")
    print(f"      n_estimators:     {model.n_estimators}")
    print(f"      max_depth:        {model.max_depth}")
    print(f"      min_samples_split:{model.min_samples_split}")
    print(f"      min_samples_leaf: {model.min_samples_leaf}")
    print(f"      class_weight:     {model.class_weight}")
    print("    Training... (this may take a moment)")

    model.fit(X_train, y_train)

    print("    Training complete!")

    return model


# =============================================================================
# STEP 5: GENERATE PREDICTIONS
# =============================================================================
def generate_predictions(model, X_test):
    """
    Generate both class predictions and probability estimates.

    - y_pred: Hard predictions (0 or 1) — used for accuracy, confusion matrix
    - y_proba: Probability of being a no-show (class 1) — used for ROC-AUC

    Parameters:
        model: Trained classifier.
        X_test (pd.DataFrame): Test features.

    Returns:
        tuple: (y_pred, y_proba)
    """
    print("\n--- Step 5: Generating predictions ---")

    # Hard predictions (0 or 1)
    y_pred = model.predict(X_test)

    # Probability estimates — we take the probability of class 1 (no-show)
    # predict_proba returns [P(class=0), P(class=1)] for each sample
    y_proba = model.predict_proba(X_test)[:, 1]

    print(f"    Predictions generated for {len(y_pred):,} test samples")
    print(f"    Predicted no-shows: {y_pred.sum():,} ({y_pred.mean()*100:.2f}%)")

    return y_pred, y_proba


# =============================================================================
# STEP 6: EVALUATE MODEL PERFORMANCE
# =============================================================================
def evaluate_model(y_test, y_pred, y_proba):
    """
    Compute and print all evaluation metrics:
      - Accuracy: Overall correct predictions / total predictions
      - Confusion Matrix: True Positives, True Negatives, False Positives, False Negatives
      - Classification Report: Precision, Recall, F1-score for each class
      - ROC-AUC Score: Area Under the Receiver Operating Characteristic curve

    Parameters:
        y_test (pd.Series): True labels.
        y_pred (np.ndarray): Predicted labels.
        y_proba (np.ndarray): Predicted probabilities for the positive class.

    Returns:
        dict: Dictionary of computed metrics for later use.
    """
    print("\n--- Step 6: Model Evaluation ---")

    # --- Accuracy ---
    acc = accuracy_score(y_test, y_pred)
    print(f"\n    Accuracy: {acc:.4f} ({acc*100:.2f}%)")

    # --- Confusion Matrix ---
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"\n    Confusion Matrix:")
    print(f"                       Predicted: Showed Up | Predicted: No-Show")
    print(f"    Actual: Showed Up       {tn:,}          |      {fp:,}")
    print(f"    Actual: No-Show          {fn:,}          |      {tp:,}")

    # --- Classification Report ---
    report = classification_report(y_test, y_pred, target_names=["Showed Up", "No-Show"])
    print(f"\n    Classification Report:")
    # Indent each line for cleaner output
    for line in report.split("\n"):
        print(f"    {line}")

    # --- ROC-AUC Score ---
    roc_auc = roc_auc_score(y_test, y_proba)
    print(f"\n    ROC-AUC Score: {roc_auc:.4f}")
    print(f"    (1.0 = perfect, 0.5 = random guessing)")

    # Bundle metrics for use in charts and insights
    metrics = {
        "accuracy": acc,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }

    return metrics


# =============================================================================
# STEP 7: PLOT AND SAVE CHARTS
# =============================================================================

def plot_confusion_matrix(cm):
    """
    Plot the confusion matrix as a styled heatmap.

    The confusion matrix shows:
      - True Negatives (top-left): Correctly predicted as showed up
      - False Positives (top-right): Incorrectly predicted as no-show
      - False Negatives (bottom-left): Missed no-shows (predicted as showed up)
      - True Positives (bottom-right): Correctly predicted as no-show

    Parameters:
        cm (np.ndarray): 2x2 confusion matrix from sklearn.
    """
    print("\n    Plotting confusion matrix...")
    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues",
                xticklabels=["Showed Up", "No-Show"],
                yticklabels=["Showed Up", "No-Show"],
                linewidths=1.5, linecolor="white",
                annot_kws={"size": 16, "fontweight": "bold"},
                ax=ax)

    ax.set_title("Confusion Matrix", fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Predicted Label", fontsize=13, labelpad=10)
    ax.set_ylabel("True Label", fontsize=13, labelpad=10)

    filepath = os.path.join(CHARTS_DIR, "12_confusion_matrix.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    -> Chart saved: {filepath}")


def plot_roc_curve(y_test, y_proba, roc_auc):
    """
    Plot the Receiver Operating Characteristic (ROC) curve.

    The ROC curve shows the trade-off between:
      - True Positive Rate (Sensitivity): How many actual no-shows we catch
      - False Positive Rate (1 - Specificity): How many showed-up we falsely flag

    The diagonal dashed line represents random guessing (AUC = 0.5).
    Our curve should be above this line, curving toward the top-left corner.

    Parameters:
        y_test (pd.Series): True labels.
        y_proba (np.ndarray): Predicted probabilities for the positive class.
        roc_auc (float): Pre-computed ROC-AUC score.
    """
    print("\n    Plotting ROC curve...")

    # Compute the ROC curve points
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)

    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot the ROC curve
    ax.plot(fpr, tpr, color="#1976D2", linewidth=2.5,
            label=f"Random Forest (AUC = {roc_auc:.4f})")

    # Plot the diagonal (random classifier baseline)
    ax.plot([0, 1], [0, 1], color="#BDBDBD", linewidth=1.5,
            linestyle="--", label="Random Guessing (AUC = 0.5)")

    # Shade the area under the curve for visual impact
    ax.fill_between(fpr, tpr, alpha=0.15, color="#1976D2")

    ax.set_title("ROC Curve — No-Show Prediction", fontsize=14, fontweight="bold")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.legend(loc="lower right", fontsize=11)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    filepath = os.path.join(CHARTS_DIR, "13_roc_curve.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    -> Chart saved: {filepath}")


def plot_feature_importance(model, feature_names, top_n=15):
    """
    Plot the top N most important features from the Random Forest model.

    Feature importance in Random Forest is measured by the mean decrease in
    impurity (Gini importance). Features that cause larger decreases in
    impurity when used for splitting are considered more important.

    Parameters:
        model: Trained RandomForestClassifier.
        feature_names (list): Names of the features.
        top_n (int): Number of top features to display.
    """
    print(f"\n    Plotting top {top_n} feature importances...")

    # Get feature importances and sort them
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False).head(top_n)

    print(f"\n    Top {top_n} Feature Importances:")
    for i, row in feature_importance_df.iterrows():
        print(f"      {row['feature']:25s} -> {row['importance']:.4f}")

    # --- Horizontal bar chart (sorted descending, most important at top) ---
    fig, ax = plt.subplots(figsize=(10, 7))

    # Reverse for plotting (matplotlib plots bottom to top)
    plot_data = feature_importance_df.iloc[::-1]

    # Color gradient — darker = more important
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(plot_data)))

    bars = ax.barh(plot_data["feature"], plot_data["importance"],
                   color=colors, edgecolor="white", linewidth=1.2)

    # Add value labels at the end of each bar
    for bar, imp in zip(bars, plot_data["importance"]):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{imp:.4f}", va="center", fontsize=10)

    ax.set_title(f"Top {top_n} Feature Importances (Gini Importance)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance", fontsize=12)

    filepath = os.path.join(CHARTS_DIR, "14_feature_importance.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    -> Chart saved: {filepath}")

    return feature_importance_df


# =============================================================================
# STEP 8: SAVE THE TRAINED MODEL
# =============================================================================
def save_model(model, feature_names):
    """
    Save the trained model and feature names to disk using joblib.

    We save both the model and the feature names so that anyone loading
    the model later knows exactly which features it expects.

    Parameters:
        model: Trained RandomForestClassifier.
        feature_names (list): Ordered list of feature names the model expects.
    """
    print("\n--- Step 8: Saving trained model ---")

    # Save the model
    model_path = os.path.join(MODELS_DIR, "random_forest_model.joblib")
    joblib.dump(model, model_path)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"    Model saved to: {model_path}")
    print(f"    Model file size: {model_size_mb:.2f} MB")

    # Save feature names alongside the model for reference
    features_path = os.path.join(MODELS_DIR, "feature_names.txt")
    with open(features_path, "w") as f:
        for name in feature_names:
            f.write(name + "\n")
    print(f"    Feature names saved to: {features_path}")


# =============================================================================
# MAIN FUNCTION — Runs the full model training & evaluation pipeline
# =============================================================================
def main():
    """Execute the complete model training and evaluation pipeline."""
    print("\n" + "*" * 70)
    print("*  SECTION 4: MODEL TRAINING & EVALUATION")
    print("*" * 70)

    # Step 1: Load processed data
    df = load_processed_data(PROCESSED_DATA_PATH)

    # Step 2: Separate features and target
    X, y = split_features_target(df)

    # Step 3: Train/test split
    X_train, X_test, y_train, y_test = perform_train_test_split(X, y)

    # Step 4: Train the model
    model = train_random_forest(X_train, y_train)

    # Step 5: Generate predictions
    y_pred, y_proba = generate_predictions(model, X_test)

    # Step 6: Evaluate performance
    metrics = evaluate_model(y_test, y_pred, y_proba)

    # Step 7: Plot and save charts
    print("\n--- Step 7: Generating evaluation charts ---")
    plot_confusion_matrix(metrics["confusion_matrix"])
    plot_roc_curve(y_test, y_proba, metrics["roc_auc"])
    feature_importance_df = plot_feature_importance(model, list(X.columns))

    # Step 8: Save the model
    save_model(model, list(X.columns))

    print("\n" + "*" * 70)
    print("*  MODEL TRAINING & EVALUATION COMPLETE")
    print("*" * 70)


# ---------------------------------------------------------------------------
# Entry Point — allows running this script directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
