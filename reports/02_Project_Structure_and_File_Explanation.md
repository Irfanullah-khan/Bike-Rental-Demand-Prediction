# 02 — Project Structure and File Explanation

## 1. Complete Workspace Directory Tree

```text
DataScience_Project/
├── data/
│   ├── raw/
│   │   ├── day.csv
│   │   └── hour.csv
│   └── processed/
│       ├── hour_cleaned.csv
│       ├── hour_engineered.csv
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   └── 06_model_evaluation.ipynb
├── models/
│   ├── linear_regression_model.pkl
│   ├── decision_tree_model.pkl
│   └── random_forest_model.pkl
├── app/
│   ├── prediction_pipeline.py
│   └── streamlit_app.py
├── reports/
│   ├── 01_Project_Overview.md
│   ├── 02_Project_Structure_and_File_Explanation.md
│   ├── 03_Notebooks_and_Data_Science_Workflow.md
│   ├── 04_Machine_Learning_Models_and_Evaluation.md
│   ├── 05_Application_and_Prediction_Pipeline.md
│   ├── 06_Complete_System_Architecture.md
│   ├── 07_Technical_Glossary.md
│   ├── 08_Project_Execution_and_Setup_Guide.md
│   ├── 09_Project_Limitations_and_Future_Improvements.md
│   └── 10_Final_Project_Summary.md
├── venv/
└── README.md
```

---

## 2. Folder and File Explanations

### `data/raw/` (Immutable Source Data)
- **`hour.csv`** (`1,156,736` bytes): Original UCI hourly dataset (`17,379` rows × `17` columns). Never modified by any notebook or script.
- **`day.csv`** (`57,569` bytes): Original UCI daily aggregated dataset (`731` rows × `16` columns, excluding `hr`). Used as a secondary reference in Notebook 01.

### `data/processed/` (Verified Intermediate & Modeling Datasets)
- **`hour_cleaned.csv`** (`1,161,688` bytes): Output of Notebook 02 (`17,379` × `17`), retaining all valid hourly records with `dteday` validated as `YYYY-MM-DD` datetime.
- **`X_train.csv`** (`2,123,960` bytes) & **`y_train.csv`** (`62,072` bytes): First 80% chronological split (`13,903` rows, `2011-01-01 00:00` to `2012-08-07 11:00`), `24` engineered features and `1` target column (`cnt`).
- **`X_test.csv`** (`548,025` bytes) & **`y_test.csv`** (`15,998` bytes): Held-out final 20% chronological split (`3,476` rows, `2012-08-07 12:00` to `2012-12-31 23:00`).
- **`hour_engineered.csv`** (`2,732,458` bytes): Combined reference table (`17,379` rows × `25` columns: `24` engineered features + `cnt`).

### `notebooks/` (Sequential Analytical Pipeline)
- **`01_data_understanding.ipynb`** (`28` cells: `16` Markdown, `12` code): Initial read-only inspection, feature dictionary, target identification, and leakage check.
- **`02_data_cleaning.ipynb`** (`36` cells: `19` Markdown, `17` code): Datetime parsing, missing timestamp audit (`165` storm/overnight gaps), `0.0` weather checks, IQR outlier audit, and cross-column consistency checks.
- **`03_exploratory_data_analysis.ipynb`** (`30` cells: `20` Markdown, `10` code): Target distribution, hourly/weekday/seasonal/monthly/yearly demand patterns, weather scatter analysis, and correlation heatmap.
- **`04_feature_engineering.ipynb`** (`24` cells: `13` Markdown, `11` code): Leakage removal, `day` extraction, cyclical sine/cosine encoding, `atemp` exclusion, chronological 80/20 split, and train-only `OneHotEncoder`.
- **`05_model_training.ipynb`** (`20` cells: `11` Markdown, `9` code): Feature consistency check (`21` features), baseline training of three models strictly on `X_train`/`y_train`, timing, and `joblib` export.
- **`06_model_evaluation.ipynb`** (`27` cells: `15` Markdown, `12` code): Evaluation of all three saved models on untouched `X_test`/`y_test` with MAE, RMSE, R², and residual diagnostics.

### `models/` (Serialized Trained Models)
- **`linear_regression_model.pkl`** (`2,370` bytes): Scikit-learn `Pipeline(StandardScaler, LinearRegression)`.
- **`decision_tree_model.pkl`** (`2,710,386` bytes): `DecisionTreeRegressor(random_state=42)`.
- **`random_forest_model.pkl`** (`171,881,713` bytes): `RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)` — selected production model.

### `app/` (Inference & Dashboard Layer)
- **`prediction_pipeline.py`** (`17,009` bytes): Standalone, tested inference module that loads `random_forest_model.pkl`, validates raw user inputs, applies identical feature engineering, and enforces `model.feature_names_in_`.
- **`streamlit_app.py`** (`40,813` bytes): Four-page interactive **Bike Rental Intelligence** Streamlit application (`Overview`, `Demand Analysis`, `Bike Rental Prediction`, `Model Performance`).

### `reports/` & `venv/`
- **`reports/`**: Ten structured Markdown documentation files (`01`–`10`) summarizing every technical stage of the project.
- **`venv/`**: Isolated Python `3.15.0` virtual environment containing Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, joblib, Jupyter, and Streamlit.
