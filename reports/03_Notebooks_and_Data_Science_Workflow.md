# 03 — Notebooks and Data Science Workflow

Each Jupyter Notebook in `notebooks/` implements one dedicated stage of the Data Science lifecycle using relative file paths (`../data/...`, `../models/...`) and Markdown explanations before every code cell.

---

## 1. Stage 2 — Data Understanding (`01_data_understanding.ipynb`)
- **Cells:** `28` total (`16` Markdown, `12` code), `0` errors.
- **Inputs:** `../data/raw/hour.csv` (`hour_df`), `../data/raw/day.csv` (`day_df`).
- **Key Findings:**
  - `hour_df` has `17,379` rows × `17` columns (`12` `int64`, `4` `float64`, `1` `str` column `dteday`); `day_df` has `731` rows × `16` columns (without `hr`).
  - Date coverage spans `2011-01-01` to `2012-12-31` (`731` days × `24` hours = `17,544` potential hours, `165` fewer recorded rows).
  - Target variable `cnt` ranges from `1` to `977` (`mean = 189.4631`, `median = 142.0`, `std = 181.3876`).
  - Verified `casual + registered == cnt` across 100% of rows (`0` mismatches) and flagged `casual`/`registered` as target-leakage variables to exclude in modeling.
  - Confirmed `0` missing values and `0` exact duplicate rows.

---

## 2. Stage 3 — Data Cleaning (`02_data_cleaning.ipynb`)
- **Cells:** `36` total (`19` Markdown, `17` code), `0` errors.
- **Inputs → Output:** `../data/raw/hour.csv` → `../data/processed/hour_cleaned.csv`.
- **Investigations & Justified Decisions:**
  - **Datetime Conversion:** Converted `dteday` from `str` to `datetime64` in `cleaned_df` (`0` failed parses).
  - **Missing Timestamps (`165` gaps):** Clustered around severe storms—Hurricane Sandy (`2012-10-29`: `23` hrs, `2012-10-30`: `13` hrs), Jan 2011 winter storms (`2011-01-26/27`: `24` hrs, `2011-01-18`: `12` hrs), Hurricane Irene (`2011-08-27/28`: `13` hrs)—and `3:00–4:00 AM` zero-rental hours (`34` missing each). Preserved original observations without fabricating rows.
  - **Zero Weather Readings:** Retained `atemp == 0.0` (`2` freezing winter rows on `2011-01-22`), `windspeed == 0.0` (`2,180` rows / `12.54%` calm-wind floor), and `hum == 0.0` (`22` rows on `2011-03-10` during `weathersit == 3`, documented as a single-day humidity sensor anomaly).
  - **IQR Outliers:** Retained all `505` upper `cnt` hours (`643–977`) as genuine peak-demand traffic.
  - **Logical Consistency:** Verified `yr`, `mnth`, `weekday`, `workingday`, astronomical `season` transitions, chronological ordering, and `cnt == casual + registered`.

---

## 3. Stage 4 — Exploratory Data Analysis (`03_exploratory_data_analysis.ipynb`)
- **Cells:** `30` total (`20` Markdown, `10` code), `8` figures rendered, `0` errors.
- **Input:** `../data/processed/hour_cleaned.csv` (`eda_df`).
- **Key Findings:**
  - **Right-Skewed Target:** `cnt` has `skewness = 1.2774` (`mean = 189.46` > `median = 142.0`).
  - **Bimodal Hourly Profile:** Peak hour is **`17:00` (`461.45` avg/hr)** with a morning peak at `8:00 AM` (`359.01`), and lowest demand at **`4:00 AM` (`6.35` avg/hr)**.
  - **Working vs. Non-Working Days:** Working days (`193.21`) slightly exceed non-working days (`181.41`), with `registered` commuters driving working days (`167.65` vs. `123.96`) and `casual` riders surging on non-working days (`57.44` vs. `25.56`).
  - **Seasonal & Monthly Trends:** UCI `Fall` (`season = 3`) averages highest (`236.02`) and `Spring` (`season = 1`) lowest (`111.11`); monthly demand peaks in **September (`240.77`)** and **June (`240.52`)** and dips in **January (`94.42`)**.
  - **Year-over-Year Growth:** Average hourly rentals rose **`+63.2%`** from **`143.79` (2011)** to **`234.67` (2012)**.
  - **Weather & Correlations:** Clear weather (`weathersit = 1`) averages `204.87` vs. `111.58` in light rain/snow (`3`); `temp` (`r = +0.4048`) and `hum` (`r = -0.3229`) correlate moderately with `cnt`; `temp` and `atemp` exhibit `r = 0.9877` multicollinearity.

---

## 4. Stage 5 — Feature Engineering (`04_feature_engineering.ipynb`)
- **Cells:** `24` total (`13` Markdown, `11` code), `0` errors.
- **Inputs → Outputs:** `../data/processed/hour_cleaned.csv` → `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`, `hour_engineered.csv`.
- **Transformations:**
  - Excluded `instant`, `casual`, `registered`, `dteday`, and collinear `atemp`.
  - Extracted non-redundant `day` (`1–31`) from `dteday`.
  - Added deterministic cyclical sine/cosine pairs for `hr`, `mnth`, and `weekday`.
  - Sorted chronologically and split 80% train (`13,903` rows: `2011-01-01 00:00`–`2012-08-07 11:00`) / 20% test (`3,476` rows: `2012-08-07 12:00`–`2012-12-31 23:00`).
  - Fitted `OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=int)` strictly on training data for `season` and `weathersit`, generating `24` total features in the saved CSVs.

---

## 5. Stage 6 — Model Training (`05_model_training.ipynb`)
- **Cells:** `20` total (`11` Markdown, `9` code), `0` errors.
- **Inputs → Outputs:** `X_train.csv`, `y_train.csv` → `models/linear_regression_model.pkl`, `models/decision_tree_model.pkl`, `models/random_forest_model.pkl`.
- **Key Actions:** Dropped raw `hr`, `mnth`, and `weekday` (retaining cyclical sine/cosine features) to form a consistent `21`-feature training matrix; trained all three baseline models strictly on training data without touching `X_test`; verified reload prediction parity (`np.allclose == True`).

---

## 6. Stage 7 — Model Evaluation (`06_model_evaluation.ipynb`)
- **Cells:** `27` total (`15` Markdown, `12` code), `6` charts rendered, `0` errors.
- **Inputs:** `X_test.csv`, `y_test.csv`, and all three `.pkl` models.
- **Key Actions:** Applied identical `21`-feature selection without refitting scalers; verified `3,476` finite predictions per model; evaluated MAE, RMSE, Test R², Train–Test R² gaps, actual-vs-predicted plots, and residual diagnostics; selected **Random Forest Regressor** on held-out test evidence.
