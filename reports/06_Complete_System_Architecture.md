# 06 — Complete System Architecture

## 1. End-to-End Architecture Diagram

```mermaid
flowchart TD
    RAW["data/raw/hour.csv & day.csv (Immutable UCI Source)"]
    NB01["01_data_understanding.ipynb (Schema, Target & Quality Audit)"]
    NB02["02_data_cleaning.ipynb (Datetime, Timestamps & Range Validation)"]
    CLEANED["data/processed/hour_cleaned.csv (17,379 x 17)"]
    NB03["03_exploratory_data_analysis.ipynb (Patterns, Weather & Correlations)"]
    NB04["04_feature_engineering.ipynb (Leakage Removal, Cyclical, Train-Only OHE, 80/20 Chronological Split)"]
    SPLITS["data/processed/X_train, y_train, X_test, y_test"]
    NB05["05_model_training.ipynb (21 Features, Train Only)"]
    MODELS["models/*.pkl (LR Pipeline, Decision Tree, Random Forest)"]
    NB06["06_model_evaluation.ipynb (Held-Out Test Metrics & Residuals)"]
    PIPE["app/prediction_pipeline.py (Validation + Feature Transform + Inference)"]
    UI["app/streamlit_app.py (4-Page Bike Rental Intelligence Dashboard)"]

    RAW --> NB01 --> NB02 --> CLEANED
    CLEANED --> NB03
    CLEANED --> NB04 --> SPLITS
    SPLITS --> NB05 --> MODELS
    SPLITS --> NB06
    MODELS --> NB06
    MODELS --> PIPE --> UI
    CLEANED --> UI
```

---

## 2. Data & Model Lifecycle Boundaries

1. **Offline Analytics & Training Layer (`notebooks/01`–`06`):**
   - **Strict Leakage Isolation:**
     - Target components `casual` and `registered` (and row index `instant` and collinear `atemp`) are dropped before feature splitting in Notebook 04.
     - `OneHotEncoder` (Notebook 04) and `StandardScaler` inside the Linear Regression `Pipeline` (Notebook 05) are fitted **strictly on training rows** (`13,903` rows).
     - Notebook 05 never reads `X_test.csv` or `y_test.csv`.
     - Notebook 06 evaluates frozen `.pkl` artifacts on untouched `X_test.csv`/`y_test.csv` (`3,476` rows) without tuning or retraining.

2. **Inference Service Layer (`app/prediction_pipeline.py`):**
   - Decouples input validation and feature transformation from the UI.
   - Reads `models/random_forest_model.pkl` via `joblib` and aligns the 21-column inference DataFrame dynamically to `model.feature_names_in_`, ensuring exact parity with Notebook 05 training columns.

3. **Presentation Layer (`app/streamlit_app.py`):**
   - Reads `data/processed/hour_cleaned.csv` (cached via `@st.cache_data`) for **Overview** and **Demand Analysis**.
   - Caches the loaded model (via `@st.cache_resource`) and delegates all live inference calculations in **Bike Rental Prediction** directly to `predict_bike_rentals()`.
   - Presents verified Notebook 05/06 comparison results in **Model Performance**.
