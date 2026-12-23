# 09 — Project Limitations and Future Improvements

## 1. Current Project Limitations

### 1.1 Historical Date Range (`2011–2012`) and `yr` Feature Constraint
- The UCI Capital Bikeshare dataset covers only **2011 (`yr = 0`) and 2012 (`yr = 1`)**.
- Because tree-based models (`RandomForestRegressor`) cannot extrapolate trends beyond values seen during training, `app/prediction_pipeline.py` restricts `date_input` strictly to `2011-01-01` through `2012-12-31` rather than silently extrapolating `yr` to modern years.

### 1.2 Chronological Shift and Slight Underprediction on Test Data
- Capital Bikeshare ridership grew **`+63.2%`** from 2011 (`143.79` avg/hr) to 2012 (`234.67` avg/hr).
- Because the final 20% chronological test split (`2012-08-07 12:00` to `2012-12-31 23:00`) falls at the highest end of the growth curve, all three baseline models show slightly positive mean test residuals (Random Forest mean residual = `+28.48` bikes/hour).

### 1.3 Mild Overfitting in Baseline Random Forest
- Random Forest achieved `Train R² = 0.9929` versus `Test R² = 0.8761` (train–test gap = `0.1168`), indicating moderate variance from unpruned trees (`max_depth=None`).
- No hyperparameter tuning or cross-validation was performed in Notebook 05 by design (baseline establishment).

### 1.4 Known Raw Data Quirks
- **Missing Hourly Timestamps (`165` of `17,544` hours):** Occurred during severe storms (Hurricane Sandy, Hurricane Irene, Jan 2011 winter storms) and `2–5 AM` zero-rental hours.
- **Single-Day Humidity Sensor Anomaly (`2011-03-10`):** `22` rows recorded `hum = 0.0` during `weathersit = 3` (Light Rain/Snow).
- **`windspeed = 0.0` Floor:** `2,180` rows (`12.54%`) sit at `0.0` due to weather station reporting thresholds.

### 1.5 Unverified Live Browser UI Rendering
- Dashboard pages, filter transitions, prediction submissions, and HTTP health (`200`) were verified via Streamlit's `AppTest` harness and headless `streamlit run` probes; manual interactive browser inspection remains a final user check.

---

## 2. Recommended Future Improvements

1. **Hyperparameter Tuning with `TimeSeriesSplit`:** Tune `max_depth`, `min_samples_leaf`, `min_samples_split`, and `max_features` using time-series cross-validation to narrow the `0.1168` train–test R² gap and reduce `models/random_forest_model.pkl` disk footprint (`167.85 MB`).
2. **Additional Gradient Boosting Models:** Benchmark `HistGradientBoostingRegressor`, XGBoost, or LightGBM on the same 21-feature chronological split.
3. **Feature Enhancements:** Add interaction features (such as `workingday × hour_sin/cos`) or rolling/lag demand features (`cnt_lag_1h`, `cnt_lag_24h`) for short-horizon operational forecasting.
4. **Separate User-Segment Forecasting:** Train dedicated models for `casual` and `registered` riders and sum their predictions (`cnt_hat = casual_hat + registered_hat`) to capture commuter vs. leisure dynamics separately.
5. **Modern Data Ingestion:** Retrain on current multi-year Capital Bikeshare trip logs and live weather API feeds to support forecasting for present-day dates.
