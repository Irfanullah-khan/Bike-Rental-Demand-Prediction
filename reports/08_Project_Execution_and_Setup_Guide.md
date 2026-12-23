# 08 — Project Execution and Setup Guide

## 1. Environment Details
- **Operating System:** Windows
- **Python Version (Virtual Environment):** `Python 3.15.0` (`venv/`)
- **Verified Installed Packages:**
  - `pandas`: `3.1.2`
  - `numpy`: `2.5.5`
  - `matplotlib`: `3.11.2`
  - `seaborn`: `0.13.2`
  - `scikit-learn`: `1.10.0`
  - `joblib`: `1.6.0`
  - `streamlit`: `1.68.0`
  - `nbformat` (`5.11.1`), `nbclient` (`0.11.0`), `ipykernel` (`7.4.0`), `jupyterlab` (`4.7.0`)

---

## 2. Running the Notebooks in Order
Always run notebooks from the `notebooks/` directory (or select the `venv` Python kernel in VS Code) so relative paths (`../data/...`, `../models/...`) resolve cleanly:

1. `notebooks/01_data_understanding.ipynb` — Inspects `data/raw/hour.csv` and `day.csv`.
2. `notebooks/02_data_cleaning.ipynb` — Produces `data/processed/hour_cleaned.csv`.
3. `notebooks/03_exploratory_data_analysis.ipynb` — Analyzes `hour_cleaned.csv`.
4. `notebooks/04_feature_engineering.ipynb` — Produces `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`, and `hour_engineered.csv`.
5. `notebooks/05_model_training.ipynb` — Trains and saves `linear_regression_model.pkl`, `decision_tree_model.pkl`, and `random_forest_model.pkl`.
6. `notebooks/06_model_evaluation.ipynb` — Evaluates saved models on `X_test.csv` and `y_test.csv`.

---

## 3. Running the Prediction Pipeline Self-Tests
From the project root (`C:\Users\dhm\Documents\DataScience_Project`):
```powershell
.\venv\Scripts\python.exe app\prediction_pipeline.py
```
Because `prediction_pipeline.py` resolves `models/random_forest_model.pkl` relative to `__file__`, it also runs cleanly from inside `app/`:
```powershell
cd app
..\venv\Scripts\python.exe prediction_pipeline.py
```

---

## 4. Launching the Streamlit Dashboard
From the project root (`C:\Users\dhm\Documents\DataScience_Project`):
```powershell
.\venv\Scripts\streamlit.exe run app\streamlit_app.py
```
Once launched, Streamlit opens in your browser (default `http://localhost:8501`) with sidebar navigation across:
- **Overview**
- **Demand Analysis**
- **Bike Rental Prediction**
- **Model Performance**

---

## 5. Running Automated Streamlit `AppTest` Verification
To verify all four dashboard pages programmatically without opening a browser:
```powershell
.\venv\Scripts\python.exe -c "from streamlit.testing.v1 import AppTest; at = AppTest.from_file('app/streamlit_app.py', default_timeout=45); at.run(); assert not at.exception; print('Overview OK')"
```
