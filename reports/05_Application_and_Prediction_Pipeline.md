# 05 — Application and Prediction Pipeline

Stage 07 and Stage 08 deliver the production inference module (`app/prediction_pipeline.py`) and the interactive web dashboard (`app/streamlit_app.py`).

---

## 1. Reusable Prediction Pipeline (`app/prediction_pipeline.py`)

### Purpose and Design Principles
- **Path Independence:** `get_default_model_path()` resolves `models/random_forest_model.pkl` via `Path(__file__).resolve().parent.parent`, allowing execution from any working directory.
- **Authoritative Schema:** `load_model()` verifies `model.feature_names_in_` exists and has length `21`, avoiding duplicate hardcoded feature lists or global mutable state.
- **Strict Input Validation (`_validate_date`, `_validate_int_range`, `_validate_float_range`):**
  - `date_input`: Accepts `datetime.date`, `datetime.datetime`, `pd.Timestamp`, or `'YYYY-MM-DD'` strictly within **`2011-01-01` to `2012-12-31`** (raises `ValueError` outside the training period rather than extrapolating `yr`).
  - `hour`: Integer `[0, 23]`.
  - `holiday`: Integer `{0, 1}`.
  - `temperature_c`: Float `[0.0, 41.0]` °C.
  - `humidity_pct`: Float `[0.0, 100.0]` %.
  - `windspeed_kmh`: Float `[0.0, 67.0]` km/h.
  - `season`: Integer `{1, 2, 3, 4}`.
  - `weathersit`: Integer `{1, 2, 3, 4}`.

### Feature Engineering & Inference (`build_feature_dataframe`, `predict_bike_rentals`)
1. Derives `yr = date.year - 2011`, `month = date.month`, `day = date.day`, UCI `weekday = (date.weekday() + 1) % 7`, and `workingday = 1 if (weekday not in (0, 6) and holiday == 0) else 0`.
2. Computes `hour_sin`/`hour_cos`, `month_sin`/`month_cos`, and `weekday_sin`/`weekday_cos` using Notebook 04 trigonometric formulas.
3. Normalizes weather inputs (`temperature_c / 41.0`, `humidity_pct / 100.0`, `windspeed_kmh / 67.0`).
4. Builds one-hot columns `season_1..4` and `weathersit_1..4` (each summing to `1`) and reorders the single-row DataFrame strictly to `list(model.feature_names_in_)`.
5. Verifies shape `(1, 21)`, column order, zero NaNs, and finite values, then returns `predicted_rentals` (non-negative rounded `int`), `raw_prediction` (`float`), and `derived_inputs`.

### Verified Pipeline Self-Tests (`__main__`)
- Working day (`2012-09-12 17:00`, clear weather, `24.6°C`, `55%`, `12 km/h`): `746` (`raw = 746.23`, `workingday = 1`).
- Weekend (`2012-09-15 14:00`, `22.0°C`, `60%`, `10 km/h`): `566` (`raw = 566.22`, `weekday = 6`, `workingday = 0`).
- Public holiday (`2012-07-04 12:00`, `holiday = 1`, `30.0°C`, `50%`, `15 km/h`): `504` (`raw = 504.27`, `weekday = 3`, `workingday = 0`).
- Invalid hours (`24`, `-1`), season (`5`), weathersit (`0`), temperature (`45.0`), humidity (`105.0`), windspeed (`-3.0`), and out-of-range dates (`2013-01-01`, `2010-12-31`) all raised descriptive `ValueError` exceptions.

---

## 2. Streamlit Dashboard (`app/streamlit_app.py`)
Configured with `page_title="Bike Rental Intelligence"`, `layout="wide"`, custom CSS card styling, `@st.cache_data` CSV loading (`load_cleaned_data`), `@st.cache_resource` model loading (`get_prediction_model`), and sidebar radio navigation across four complete pages:

1. **Overview (`render_overview_page`):**
   - 4 dataset KPIs (`17,379` observations, `189.46` avg/hr, `977` max/hr, `2011–2012`), 4 dynamically computed charts (`plot_hourly_demand`, `plot_monthly_demand`, `plot_seasonal_demand`, `plot_weather_demand`), project background, and Random Forest Notebook 06 test metrics.
2. **Demand Analysis (`render_demand_analysis_page`):**
   - Interactive filters for **Year**, **Season**, and **Day Type** (`All Days`, `Working Days Only`, `Non-Working Days Only`), 5 live insight metrics, and 7 dynamic charts (including `plot_weekday_and_workingday`, `plot_weekday_hour_heatmap`, and `plot_registered_vs_casual`).
3. **Bike Rental Prediction (`render_prediction_page`):**
   - Interactive `st.form` collecting date (`2011-01-01`–`2012-12-31`), hour (`0–23`), public holiday (`Yes`/`No`), weather situation (`1–4`), temperature, humidity, and wind speed.
   - Automatically derives the exact UCI `season` code (`derive_season_from_date()`, verified at `0` mismatches across all `17,379` rows) while displaying both the UCI label and true Northern Hemisphere astronomical season alongside `predict_bike_rentals()` output.
4. **Model Performance (`render_model_performance_page`):**
   - Displays the exact Notebook 05/06 metrics table, KPI highlights, beginner-friendly metric definitions, 4 comparison charts (`plot_model_mae_comparison`, `plot_model_rmse_comparison`, `plot_model_r2_comparison`, `plot_model_generalization_gap`), model interpretation, and the **Selected Model: Random Forest Regressor** summary.
