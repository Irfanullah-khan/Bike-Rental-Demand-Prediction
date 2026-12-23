# 01 — Project Overview

## Project Title
**Bike Rental Demand Prediction Using Machine Learning**

---

## 1. Problem Context and Motivation
Urban bike-sharing systems provide flexible, low-emission last-mile transportation, allowing commuters and recreational riders to rent bicycles from automated docking stations and return them across a city network. Because demand fluctuates sharply across hours of the day, weekdays versus weekends, seasons, and weather conditions, operators face a continuous fleet-rebalancing challenge:
- **Underestimating demand** leaves stations empty during peak morning and evening commutes.
- **Overestimating demand** wastes operational capacity moving bicycles to low-demand areas.

Accurate hourly rental forecasting enables proactive fleet allocation and data-driven operational planning.

---

## 2. Project Objective
The objective of this university semester project is to execute a complete, end-to-end Data Science lifecycle—from raw data understanding and cleaning through feature engineering, model training, rigorous held-out test evaluation, and an interactive Streamlit web dashboard—to predict **total hourly bike rentals (`cnt`)**.

---

## 3. Dataset Summary
- **Source:** Publicly available **UCI Bike Sharing Dataset** (Fanaee-T & Gama, 2013), collected from Washington, D.C.'s **Capital Bikeshare** system.
- **Time Span:** `2011-01-01` through `2012-12-31` (`731` unique calendar days across 2011 and leap-year 2012).
- **Raw Files:**
  - `data/raw/hour.csv` — **Primary dataset** (`17,379` hourly observations × `17` columns).
  - `data/raw/day.csv` — **Daily reference dataset** (`731` daily observations × `16` columns, excluding `hr`).
- **Target Variable:** `cnt` (total hourly bike rentals, ranging from `1` to `977`, with `mean = 189.46`, `median = 142.0`, `std = 181.39`).
- **Target Composition:** `cnt = casual + registered` holds across 100% of records (`0` mismatches); therefore `casual` and `registered` are excluded from predictive features to prevent target leakage.

---

## 4. End-to-End Workflow Stages
1. **Data Collection:** Acquired raw UCI `hour.csv` and `day.csv`.
2. **Data Understanding (`notebooks/01_data_understanding.ipynb`):** Inspected schema, feature encodings, summary statistics, target variable, and baseline quality.
3. **Data Cleaning (`notebooks/02_data_cleaning.ipynb`):** Validated data types (`dteday` converted to `datetime64`), audited `0` NaNs/`0` duplicates, investigated `165` missing storm/overnight hours and `0.0` weather readings, and exported `data/processed/hour_cleaned.csv`.
4. **Exploratory Data Analysis (`notebooks/03_exploratory_data_analysis.ipynb`):** Analyzed hourly bimodal rush-hour peaks, seasonal/monthly trends, 2011→2012 ridership growth (`+63.2%`), weather effects, and predictor collinearity.
5. **Feature Engineering (`notebooks/04_feature_engineering.ipynb`):** Removed leakage/ID columns, dropped collinear `atemp`, engineered `day` and cyclical sine/cosine pairs, applied leakage-safe `OneHotEncoder` on the 80% training split, and saved chronological train/test splits (`13,903` train / `3,476` test).
6. **Model Training (`notebooks/05_model_training.ipynb`):** Trained Linear Regression (`Pipeline` + `StandardScaler`), Decision Tree Regressor, and Random Forest Regressor (`100` estimators) strictly on `21` training features and saved `.pkl` artifacts.
7. **Model Evaluation (`notebooks/06_model_evaluation.ipynb`):** Evaluated all three saved models on the untouched chronological test set using MAE, RMSE, Test R², and residual diagnostics.
8. **Prediction Pipeline & Deployment (`app/prediction_pipeline.py` & `app/streamlit_app.py`):** Built a validated inference module and a 4-page **Bike Rental Intelligence** Streamlit dashboard.

---

## 5. Key Results Summary
On the untouched chronological test set (`3,476` hours from `2012-08-07 12:00` to `2012-12-31 23:00`):
- **Selected Best Model:** **Random Forest Regressor** (`models/random_forest_model.pkl`)
- **Test MAE:** `51.5407` bikes/hour
- **Test RMSE:** `77.5954` bikes/hour
- **Test R²:** `0.8761` (~`87.61%` of held-out test variance explained)
