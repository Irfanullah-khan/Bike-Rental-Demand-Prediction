# 04 — Machine Learning Models and Evaluation

## 1. Consistent 21-Feature Modeling Schema
All three regression models were trained and evaluated on the exact same **`21` leakage-free numerical features** (prepared by dropping raw `hr`, `mnth`, and `weekday` from `X_train.csv`/`X_test.csv` while keeping their cyclical representations):
1. **Calendar & Binary Indicators (`4`):** `yr`, `day`, `holiday`, `workingday`
2. **Normalized Weather (`3`):** `temp`, `hum`, `windspeed`
3. **Cyclical Time Encodings (`6`):** `hour_sin`, `hour_cos`, `month_sin`, `month_cos`, `weekday_sin`, `weekday_cos`
4. **One-Hot Season (`4`):** `season_1`, `season_2`, `season_3`, `season_4`
5. **One-Hot Weather Situation (`4`):** `weathersit_1`, `weathersit_2`, `weathersit_3`, `weathersit_4`

- **Training Split:** `13,903` chronological rows (`2011-01-01 00:00` to `2012-08-07 11:00`).
- **Held-Out Test Split:** `3,476` chronological rows (`2012-08-07 12:00` to `2012-12-31 23:00`).

---

## 2. Trained Model Configurations

1. **Linear Regression (`models/linear_regression_model.pkl`)**
   - Architecture: `Pipeline([("scaler", StandardScaler()), ("regressor", LinearRegression())])`
   - Training Time (Notebook 05): `0.2839` seconds
   - Scaling is fitted strictly on `X_train` inside the pipeline and automatically applied at inference.

2. **Decision Tree Regressor (`models/decision_tree_model.pkl`)**
   - Architecture: `DecisionTreeRegressor(random_state=42)` (unconstrained baseline depth = `30`, `13,021` leaves)
   - Training Time (Notebook 05): `0.3070` seconds

3. **Random Forest Regressor (`models/random_forest_model.pkl`)**
   - Architecture: `RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)`
   - Training Time (Notebook 05): `3.4233` seconds

---

## 3. Evaluation Results (Training vs. Held-Out Test Set)

| Model | Test MAE | Test RMSE | Test R² | Train R² (NB05) | Train − Test R² Gap |
|---|---:|---:|---:|---:|---:|
| **Random Forest Regressor** | **`51.5407`** | **`77.5954`** | **`0.8761`** | `0.9929` | `0.1168` |
| **Decision Tree Regressor** | `59.8734` | `91.5367` | `0.8276` | `1.0000` | `0.1724` |
| **Linear Regression** | `120.8962` | `164.4808` | `0.4435` | `0.5097` | `0.0662` |

### Additional Test Diagnostics Observed in Notebook 06
- **Prediction Ranges on `X_test`:**
  - Linear Regression: `-36.18` to `446.95` (produces invalid negative counts)
  - Decision Tree: `1.00` to `900.00`
  - Random Forest: `2.05` to `858.83` (all positive)
- **Mean / Std of Test Residuals ($y - \hat{y}$):**
  - Random Forest: `mean = +28.48`, `std = 72.19`
  - Decision Tree: `mean = +26.06`, `std = 87.76`
  - Linear Regression: `mean = +9.85`, `std = 164.21`

---

## 4. Analytical Interpretation

### Why Linear Regression Underperforms (`Test R² = 0.4435`)
Hourly bike-sharing demand is inherently **nonlinear**—peaking sharply at `8:00 AM` and `5:00 PM` on working days while following a single midday plateau on weekends—and depends on interactions between time, day type, and weather. A single linear hyperplane cannot model these curves, leading to underfitting on both training (`0.5097`) and test (`0.4435`) data.

### Why Decision Tree Shows Overfitting (`Train R² = 1.0000` vs. `Test R² = 0.8276`)
Without depth or leaf constraints, the single Decision Tree grew to `depth = 30` with `13,021` leaves across `13,903` training rows—memorizing individual training hours to achieve `Train R² = 1.0000`. When evaluated on unseen late-2012 hours, its score dropped by **`0.1724`**, proving why training R² alone cannot be used to choose a winning model.

### Why Random Forest Is the Selected Best Model (`Test R² = 0.8761`)
By averaging `100` bootstrapped decision trees trained on random feature subsets, Random Forest suppresses single-tree variance and reduces Test RMSE from `91.5367` to **`77.5954`** and Test MAE from `59.8734` to **`51.5407`**. Its Test R² of **`0.8761`** indicates it explains approximately **`87.61%`** of variance in the held-out test set. Its `0.1168` train–test R² gap (`0.9929 − 0.8761`) shows mild overfitting, and positive mean residuals (`+28.48`) reflect modest underprediction during late-2012 peak growth—meaning outputs should always be treated as statistical estimates rather than guarantees.
