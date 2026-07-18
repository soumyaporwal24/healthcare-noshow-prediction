# Healthcare Appointment No-Show Prediction

A complete, end-to-end machine learning project that predicts whether a patient will miss their scheduled medical appointment using the [Medical Appointment No-Show dataset](https://www.kaggle.com/datasets/joniarroba/noshowappointments) from Kaggle.

Built with **Python, Pandas, NumPy, Scikit-Learn, Matplotlib, and Seaborn** — no Jupyter notebooks, production-style `.py` files only.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Folder Structure](#folder-structure)
- [Getting Started](#getting-started)
- [Pipeline Stages](#pipeline-stages)
- [EDA Findings](#eda-findings)
- [Model Results](#model-results)
- [Feature Importance](#feature-importance)
- [Key Insights](#key-insights)
- [Charts Gallery](#charts-gallery)
- [Tech Stack](#tech-stack)
- [License](#license)

---

## Project Overview

Missed medical appointments (no-shows) waste healthcare resources, increase wait times, and disrupt clinic operations. In this dataset alone, **~20% of appointments** result in no-shows.

This project builds a **Random Forest Classifier** to predict no-shows based on patient demographics, medical history, and appointment scheduling patterns. The goal is to provide **actionable risk scores** that hospitals can use to:

- Send targeted reminders to high-risk patients
- Optimize overbooking strategies
- Reduce wasted appointment slots

---

## Dataset

| Property | Value |
|----------|-------|
| **Source** | [Kaggle: Medical Appointment No-Show](https://www.kaggle.com/datasets/joniarroba/noshowappointments) |
| **Records** | 110,527 appointments |
| **Time Period** | April–June 2016 |
| **Location** | Public hospitals in Vitória, Espírito Santo, Brazil |
| **Target Variable** | `No-show` (Yes = missed, No = attended) |
| **Class Balance** | 79.8% attended, 20.2% no-show |

### Original Columns

| Column | Type | Description |
|--------|------|-------------|
| PatientId | float | Unique patient identifier |
| AppointmentID | int | Unique appointment identifier |
| Gender | str | Patient gender (M/F) |
| ScheduledDay | str | Date/time when appointment was scheduled |
| AppointmentDay | str | Date of the actual appointment |
| Age | int | Patient age |
| Neighbourhood | str | Location of the hospital |
| Scholarship | int | Enrolled in Bolsa Família welfare program (0/1) |
| Hipertension | int | Patient has hypertension (0/1) |
| Diabetes | int | Patient has diabetes (0/1) |
| Alcoholism | int | Patient has alcoholism (0/1) |
| Handcap | int | Disability level (0–4) |
| SMS_received | int | Whether patient received SMS reminder (0/1) |
| No-show | str | Target — did the patient miss? (Yes/No) |

---

## Folder Structure

```
healthcare-noshow-prediction/
│
├── config/
│   ├── __init__.py
│   └── paths.py                  # Centralized path configuration
│
├── data/
│   ├── raw/                      # Place Kaggle CSV here
│   │   └── .gitkeep
│   └── processed/                # Pipeline generates processed CSV here
│       └── .gitkeep
│
├── outputs/
│   ├── charts/                   # All PNG visualizations saved here
│   │   ├── 01_noshow_distribution.png
│   │   ├── 02_gender_vs_noshow.png
│   │   ├── ...
│   │   └── 14_feature_importance.png
│   └── models/                   # Trained model & feature names
│       ├── random_forest_model.joblib
│       └── feature_names.txt
│
├── src/
│   ├── __init__.py
│   ├── eda.py                    # Exploratory Data Analysis (10 questions)
│   ├── data_cleaning.py          # Data cleaning & feature engineering
│   ├── model_training.py         # Random Forest training & evaluation
│   └── insights.py               # 8 key findings in plain English
│
├── .gitignore
├── requirements.txt
├── run_all.py                    # Full pipeline orchestrator with timing
└── README.md                     # This file
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/healthcare-noshow-prediction.git
cd healthcare-noshow-prediction

# 2. (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Download the Dataset

1. Go to [Kaggle: Medical Appointment No-Show](https://www.kaggle.com/datasets/joniarroba/noshowappointments)
2. Download the CSV file
3. Place it in `data/raw/` as `noshowappointments-kagglev2-may-2016.csv`

### Run the Full Pipeline

```bash
python run_all.py
```

This runs all 4 stages in sequence with timing logs:

```
  STAGE 1: Data Loading & Exploratory Data Analysis
  STAGE 2: Data Cleaning & Feature Engineering
  STAGE 3: Model Training & Evaluation
  STAGE 4: Insights Summary
```

### Run Individual Stages

```bash
python -m src.eda                # EDA only
python -m src.data_cleaning      # Cleaning only
python -m src.model_training     # Model only
python -m src.insights           # Insights only
```

---

## Pipeline Stages

### Stage 1: Exploratory Data Analysis (`src/eda.py`)
- Loads raw CSV and prints shape, dtypes, null counts
- Answers 10 exploratory questions with visualizations
- Saves 11 charts to `outputs/charts/`

### Stage 2: Data Cleaning & Feature Engineering (`src/data_cleaning.py`)
- Renames columns to clean snake_case
- Converts date strings to datetime objects
- Engineers 2 new features: `appointment_lead_time`, `day_of_week`
- Removes 6 invalid records (negative age/lead time)
- Encodes categoricals and binary-encodes target
- Saves processed CSV to `data/processed/`

### Stage 3: Model Training & Evaluation (`src/model_training.py`)
- 80/20 stratified train/test split
- Trains Random Forest (200 trees, balanced class weights)
- Evaluates with accuracy, confusion matrix, ROC-AUC
- Plots ROC curve, confusion matrix, feature importance
- Saves model to `outputs/models/`

### Stage 4: Insights (`src/insights.py`)
- Prints 8 key findings with actionable recommendations
- Computes statistics from processed data and trained model

---

## EDA Findings

| # | Question | Finding |
|---|----------|---------|
| 1 | Overall no-show rate | **20.2%** — ~1 in 5 appointments is missed |
| 2 | Gender effect | Negligible (F: 20.3%, M: 20.0%) |
| 3 | Age pattern | No-show patients are younger (mean 34.3 vs 37.8 years) |
| 4 | Scholarship (welfare) | Higher no-show for enrolled (23.7% vs 19.8%) |
| 5 | SMS reminders | **Paradox**: SMS recipients have *higher* no-show (27.6% vs 16.7%) — selection bias |
| 6 | Chronic conditions | Hypertension/diabetes patients show up more reliably |
| 7 | Day of week | Saturday has highest no-show rate (23.1%) |
| 8 | Lead time | **Strongest signal** — no-show mean 14.8 days vs 7.8 days |
| 9 | Neighbourhoods | Santos Dumont has highest rate (28.9%); large variation across areas |
| 10 | Disability | Levels 0–2 similar (~20%); levels 3–4 have too few samples |

---

## Model Results

### Random Forest Classifier

| Metric | Value |
|--------|-------|
| **Accuracy** | 61.24% |
| **ROC-AUC** | 0.7340 |
| **No-Show Recall** | 77% |
| **No-Show Precision** | 31% |
| **Showed-Up Recall** | 57% |
| **Showed-Up Precision** | 91% |

### Confusion Matrix

|  | Predicted: Showed Up | Predicted: No-Show |
|--|---------------------|-------------------|
| **Actual: Showed Up** | 10,113 (TN) | 7,529 (FP) |
| **Actual: No-Show** | 1,038 (FN) | 3,425 (TP) |

> **Note:** The model uses `class_weight='balanced'` to intentionally favor catching no-shows (high recall) at the cost of more false positives. In a healthcare setting, missing a no-show (FN) is typically costlier than a false alarm (FP).

### Hyperparameters

```python
RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
```

---

## Feature Importance

| Rank | Feature | Importance | Interpretation |
|------|---------|-----------|----------------|
| 1 | `appointment_lead_time` | **0.5837** | Days between booking and appointment — dominant predictor |
| 2 | `age` | 0.1613 | Patient age — younger patients miss more |
| 3 | `neighbourhood` | 0.1178 | Hospital location — reflects socioeconomic barriers |
| 4 | `sms_received` | 0.0450 | SMS reminder received — confounded by selection bias |
| 5 | `day_of_week` | 0.0416 | Day of appointment — Saturday is worst |
| 6 | `gender` | 0.0165 | Patient gender — minimal impact |
| 7 | `hypertension` | 0.0096 | Has hypertension — chronic patients attend more |
| 8 | `scholarship` | 0.0084 | Bolsa Família enrollment — modest effect |
| 9 | `diabetes` | 0.0057 | Has diabetes — similar to hypertension |
| 10 | `handicap` | 0.0055 | Disability level — minimal impact |
| 11 | `alcoholism` | 0.0049 | Has alcoholism — minimal impact |

> The top 3 features account for **86.3%** of the model's predictive power.

---

## Key Insights

1. **The Scale of the Problem**: 1 in 5 appointments (~22,000 in this dataset) results in a no-show, wasting significant healthcare resources.

2. **Lead Time is King**: Appointment lead time alone accounts for 58% of the model's predictive power. Same-day appointments have near-zero no-show rates; 2+ week bookings have dramatically higher rates.

3. **The SMS Paradox**: SMS reminders correlate with *higher* no-show rates due to selection bias (high-risk patients receive SMS). Correlation ≠ causation.

4. **Age Effect**: Younger patients (18–35) have the highest no-show rates. Older patients with chronic conditions are the most reliable attendees.

5. **Neighbourhood Matters**: Geographic variation in no-show rates suggests systemic barriers (transportation, poverty) rather than individual patient behavior.

6. **Saturday Is Worst**: Weekend appointments have the highest no-show rates, likely due to competing personal activities.

7. **Chronic Conditions Help**: Patients with hypertension or diabetes show up more reliably, likely due to ongoing care relationships.

8. **Risk Scores Over Binary Predictions**: Rather than a binary yes/no prediction, the model's probability scores can rank patients by no-show risk for targeted intervention.

---

## Charts Gallery

All charts are saved to `outputs/charts/` after running the pipeline:

| Chart | Description |
|-------|-------------|
| `01_noshow_distribution.png` | Overall appointment outcome distribution |
| `02_gender_vs_noshow.png` | Outcomes by gender |
| `03_age_distribution.png` | Age distribution by outcome |
| `04_scholarship_vs_noshow.png` | No-show rate by scholarship status |
| `05_sms_vs_noshow.png` | No-show rate by SMS reminder |
| `06_chronic_conditions_vs_noshow.png` | Chronic conditions effect |
| `07_day_of_week_noshow.png` | No-show rate by weekday |
| `08_lead_time_vs_noshow.png` | Lead time comparison |
| `09_top_neighbourhoods_noshow.png` | Top 15 neighbourhoods |
| `10_handicap_vs_noshow.png` | Disability level effect |
| `11_correlation_heatmap.png` | Feature correlation heatmap |
| `12_confusion_matrix.png` | Model confusion matrix |
| `13_roc_curve.png` | ROC curve with AUC |
| `14_feature_importance.png` | Top feature importances |

---

## Tech Stack

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.8+ | Core language |
| Pandas | >= 2.0 | Data manipulation |
| NumPy | >= 1.24 | Numerical operations |
| Scikit-Learn | >= 1.3 | ML model, metrics, preprocessing |
| Matplotlib | >= 3.7 | Core plotting |
| Seaborn | >= 0.12 | Statistical visualizations |
| Joblib | >= 1.3 | Model serialization |

---

## License

This project is open source and available under the [MIT License](LICENSE).

---

**Built as a portfolio project for demonstrating end-to-end ML pipeline skills.**
