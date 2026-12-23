# Bike Rental Demand Prediction Using Machine Learning

An end-to-end university Data Science and Machine Learning project that analyzes historical Washington, D.C. Capital Bikeshare rental data (`2011–2012`), trains and evaluates multiple regression models, and provides an interactive **Bike Rental Intelligence** Streamlit dashboard for demand exploration and hourly rental forecasting.

---

## 1. Project Objectives
- Explore and clean two years of historical hourly bike-sharing logs alongside calendar and weather attributes.
- Engineer leakage-free temporal, cyclical, and categorical features using a strict chronological split.
- Train and compare three baseline regression models (**Linear Regression**, **Decision Tree Regressor**, and **Random Forest Regressor**) to predict total hourly bike rentals (`cnt`).
- Evaluate generalization rigorously on an untouched chronological test set using **MAE**, **RMSE**, and **R²**.
- Deliver a reusable prediction pipeline and a four-page interactive Streamlit dashboard for team exploration and live forecasting.

---

## 2. Dataset Information and Source
- **Source:** [UCI Machine Learning Repository — Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (Fanaee-T & Gama, 2013), collected from the **Capital Bikeshare** system in Washington, D.C.
- **Time Coverage:** January 1, 2011 to December 31, 2012 (`731` unique calendar days).
- **Files:**
  - `data/raw/hour.csv` — Primary hourly dataset (`17,379` rows × `17` columns).
  - `data/raw/day.csv` — Daily aggregated reference dataset (`731` rows × `16` columns, excluding `hr`).
- **Target Variable:** `cnt` (total hourly bike rentals = `casual + registered`, ranging from `1` to `977`, mean `189.46`, median `142.0`).
- **Target Leakage Prevention:** `casual` and `registered` sum directly to `cnt` for 100% of records (`0` mismatches) and are excluded from all model inputs.

---

## 3. Technologies Used
- **Language:** Python `3.15.0`
- **Data Processing & Numerics:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning & Serialization:** `scikit-learn`, `joblib`
- **Notebooks:** `jupyterlab`, `notebook`, `ipykernel`, `nbformat`, `nbclient`
- **Web Dashboard:** `streamlit`

---

## 4. Project Folder Structure

```text
DataScience_Project/
├── app/
│   ├── prediction_pipeline.py       # Reusable validation, feature engineering & inference module
│   └── streamlit_app.py             # 4-page Bike Rental Intelligence Streamlit dashboard
├── data/
│   ├── raw/
│   │   ├── day.csv                  # Original UCI daily dataset (731 x 16)
│   │   └── hour.csv                 # Original UCI hourly dataset (17,379 x 17)
│   └── processed/
│       ├── hour_cleaned.csv         # Cleaned hourly dataset (17,379 x 17)
│       ├── hour_engineered.csv      # Complete engineered dataset (17,379 x 25)
│       ├── X_train.csv              # Chronological 80% training features (13,903 x 24)
│       ├── y_train.csv              # Chronological 80% training target (13,903 x 1)
│       ├── X_test.csv               # Chronological 20% test features (3,476 x 24)
│       └── y_test.csv               # Chronological 20% test target (3,476 x 1)
├── models/
│   ├── linear_regression_model.pkl  # Pipeline(StandardScaler, LinearRegression)
│   ├── decision_tree_model.pkl      # DecisionTreeRegressor(random_state=42)
│   └── random_forest_model.pkl      # RandomForestRegressor(n_estimators=100, random_state=42) [>100 MB - Git LFS]
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   └── 06_model_evaluation.ipynb
├── reports/                         # 10 technical project documentation reports (01–10)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 5. Data Science Workflow

1. **`notebooks/01_data_understanding.ipynb`** — Audited dimensions, stored vs. semantic dtypes, feature encodings, `cnt` statistics, and verified `cnt = casual + registered`.
2. **`notebooks/02_data_cleaning.ipynb`** — Converted `dteday` to `datetime64`, verified `0` NaNs/`0` duplicates, audited `165` missing storm/overnight timestamps and `0.0` weather floors, validated IQR outliers, and saved `data/processed/hour_cleaned.csv`.
3. **`notebooks/03_exploratory_data_analysis.ipynb`** — Analyzed `cnt` skewness (`1.28`), bimodal hourly peaks (`8:00 AM` and `5:00 PM`), seasonal/monthly profiles, `+63.2%` 2011→2012 growth, weather impact, and `temp`/`atemp` collinearity (`r = 0.9877`).
4. **`notebooks/04_feature_engineering.ipynb`** — Excluded `instant`, `casual`, `registered`, and `atemp`; added `day` and cyclical `sin`/`cos` encodings (`hr`, `mnth`, `weekday`); split chronologically `80/20` (`13,903` train / `3,476` test); and fitted `OneHotEncoder` strictly on training data.
5. **`notebooks/05_model_training.ipynb`** — Dropped raw `hr`, `mnth`, and `weekday` to align all models on **`21` features**; trained all three models strictly on `X_train`/`y_train`; and saved `.pkl` files to `models/`.
6. **`notebooks/06_model_evaluation.ipynb`** — Evaluated all three saved models on the untouched `X_test`/`y_test` split (`2012-08-07 12:00` to `2012-12-31 23:00`).
7. **`app/prediction_pipeline.py` & `app/streamlit_app.py`** — Packaged validated inference and an interactive dashboard.

---

## 6. Trained Models and Evaluation Results

All three models were trained on `13,903` chronological training rows (`21` features) and evaluated on `3,476` held-out chronological test rows:

| Model | Test MAE (Bikes/Hr) | Test RMSE (Bikes/Hr) | Test R² | Train R² (NB05) | Train − Test R² Gap |
|---|---:|---:|---:|---:|---:|
| **Random Forest Regressor** *(Selected)* | **`51.5407`** | **`77.5954`** | **`0.8761`** | `0.9929` | `0.1168` |
| **Decision Tree Regressor** | `59.8734` | `91.5367` | `0.8276` | `1.0000` | `0.1724` |
| **Linear Regression (Pipeline)** | `120.8962` | `164.4808` | `0.4435` | `0.5097` | `0.0662` |

### Selected Best Model: **Random Forest Regressor** (`models/random_forest_model.pkl`)
- **Test MAE:** `51.5407` bikes/hour
- **Test RMSE:** `77.5954` bikes/hour
- **Test R²:** `0.8761` (explains approximately `87.61%` of variance in the held-out test set)

---

## 7. Streamlit Dashboard Pages (`Bike Rental Intelligence`)

1. **Overview:** Displays dataset KPIs (`17,379` observations, `189.46` average rentals/hr, `977` max, `2011–2012`), four summary charts (hourly, monthly, seasonal, weather), project background, and Random Forest test-set metrics.
2. **Demand Analysis:** Interactive filters (**Year**, **Season**, **Day Type**) updating 5 dynamic key-insight cards and 7 charts (hourly, monthly, seasonal, weekday vs. working/non-working day, weekday-by-hour heatmap, weather impact, and registered vs. casual rider comparison).
3. **Bike Rental Prediction:** Interactive input form (`2011-01-01`–`2012-12-31` date, hour `0–23`, public holiday, weather situation `1–4`, temperature °C, humidity %, wind speed km/h) with automatic UCI season derivation and live predictions from `app/prediction_pipeline.py`.
4. **Model Performance:** Full comparison table of all three models, metric explanations, 4 evaluation/generalization charts, model interpretation, and the Random Forest selection summary.

---

## 8. Setup and Usage Guide (Windows)

### Step 1: Clone the Repository (with Git LFS for Large Model Files)
> **Important GitHub File Size Note:** `models/random_forest_model.pkl` is **`163.92 MiB` (`171.88 MB`)**, which exceeds GitHub's `100 MB` standard file limit and must be stored with **Git LFS**.
```powershell
git lfs install
git clone <your-github-repo-url>
cd DataScience_Project
git lfs pull
```
*(If `models/random_forest_model.pkl` is not pulled via Git LFS, you can regenerate all `.pkl` files locally by executing `notebooks/05_model_training.ipynb`.)*

### Step 2: Create and Activate a Virtual Environment (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
*(In Command Prompt `cmd.exe`, activate with `venv\Scripts\activate.bat`.)*

### Step 3: Install Dependencies
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```
> **Compatibility Note:** The saved `.pkl` models were serialized with `scikit-learn 1.10.0` on Python `3.15.0`. If you run a different Python/scikit-learn version and encounter pickle compatibility warnings, re-run `notebooks/05_model_training.ipynb` and `notebooks/06_model_evaluation.ipynb` in your environment.

### Step 4: Launch the Streamlit Dashboard
Run from the **project root** (`DataScience_Project/`):
```powershell
streamlit run app\streamlit_app.py
```
Then open the local URL printed in the terminal (typically `http://localhost:8501`).

### Step 5: Using the Notebooks and Prediction Pipeline (For Group Members)
- **Run Pipeline Self-Tests:**
  ```powershell
  python app\prediction_pipeline.py
  ```
- **Run Notebooks Sequentially:** Open VS Code or Jupyter (`jupyter lab`) inside the **`notebooks/`** directory and select the `venv` Python kernel. Every notebook uses relative paths (`../data/...`, `../models/...`) designed to run from `notebooks/`.
- **Read Full Documentation:** Browse the 10 detailed reports in `reports/` (`01_Project_Overview.md` through `10_Final_Project_Summary.md`).
