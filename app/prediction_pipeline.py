"""Reusable prediction pipeline for the Bike Rental Demand Prediction project.

This module loads the trained Random Forest Regressor saved in Notebook 05,
validates raw user inputs, applies the exact feature engineering transformations
defined in Notebooks 04 and 05, and generates hourly bike rental predictions.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Union

import joblib
import numpy as np
import pandas as pd

# Supported historical training period from the UCI Bike Sharing dataset
MIN_SUPPORTED_DATE = dt.date(2011, 1, 1)
MAX_SUPPORTED_DATE = dt.date(2012, 12, 31)

# Physical upper bounds corresponding to UCI normalization constants
MAX_TEMP_C = 41.0
MAX_HUMIDITY_PCT = 100.0
MAX_WINDSPEED_KMH = 67.0

EXPECTED_FEATURE_COUNT = 21


def get_default_model_path() -> Path:
    """Resolve the trained Random Forest model path relative to the project root."""
    project_root = Path(__file__).resolve().parent.parent
    return project_root / "models" / "random_forest_model.pkl"


def load_model(model_path: Union[str, Path, None] = None) -> Any:
    """Load the saved Random Forest model and validate its feature metadata.

    Parameters
    ----------
    model_path : str, Path, or None, optional
        Optional custom path to the serialized model file. Defaults to
        `<project_root>/models/random_forest_model.pkl`.

    Returns
    -------
    Any
        The loaded scikit-learn RandomForestRegressor model.
    """
    resolved_path = Path(model_path) if model_path is not None else get_default_model_path()
    if not resolved_path.exists():
        raise FileNotFoundError(f"Trained model file not found at: {resolved_path}")

    model = joblib.load(resolved_path)

    if not hasattr(model, "feature_names_in_"):
        raise ValueError("Loaded model does not expose 'feature_names_in_' metadata.")

    if len(model.feature_names_in_) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} model features, "
            f"but loaded model expects {len(model.feature_names_in_)}."
        )

    return model


def _validate_date(date_input: Union[dt.date, dt.datetime, pd.Timestamp, str]) -> dt.date:
    """Parse and validate a date within the supported 2011-01-01 to 2012-12-31 range."""
    if isinstance(date_input, pd.Timestamp):
        if pd.isna(date_input):
            raise ValueError("Date cannot be NaT / missing.")
        parsed_date = date_input.date()
    elif isinstance(date_input, dt.datetime):
        parsed_date = date_input.date()
    elif isinstance(date_input, dt.date):
        parsed_date = date_input
    elif isinstance(date_input, str):
        stripped = date_input.strip()
        if not stripped:
            raise ValueError("Date string cannot be empty.")
        try:
            parsed_date = dt.date.fromisoformat(stripped)
        except ValueError as err:
            raise ValueError(
                f"Invalid date string '{date_input}'. Expected format 'YYYY-MM-DD'."
            ) from err
    else:
        raise ValueError(
            f"Unsupported date type '{type(date_input).__name__}'. "
            "Provide a datetime.date, datetime.datetime, or 'YYYY-MM-DD' string."
        )

    if not (MIN_SUPPORTED_DATE <= parsed_date <= MAX_SUPPORTED_DATE):
        raise ValueError(
            f"Date {parsed_date.isoformat()} is outside the supported training range "
            f"({MIN_SUPPORTED_DATE.isoformat()} to {MAX_SUPPORTED_DATE.isoformat()})."
        )

    return parsed_date


def _validate_int_range(value: Any, name: str, min_val: int, max_val: int) -> int:
    """Validate that an input is an integer (excluding bool) within [min_val, max_val]."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer between {min_val} and {max_val}.")
    int_value = int(value)
    if not (min_val <= int_value <= max_val):
        raise ValueError(f"{name} must be between {min_val} and {max_val}; got {int_value}.")
    return int_value


def _validate_float_range(value: Any, name: str, min_val: float, max_val: float) -> float:
    """Validate that an input is a finite number (excluding bool) within [min_val, max_val]."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a numeric value between {min_val} and {max_val}.")
    float_value = float(value)
    if not np.isfinite(float_value):
        raise ValueError(f"{name} must be finite (not NaN or infinity).")
    if not (min_val <= float_value <= max_val):
        raise ValueError(
            f"{name} must be between {min_val} and {max_val}; got {float_value}."
        )
    return float_value


def build_feature_dataframe(
    date_input: Union[dt.date, dt.datetime, pd.Timestamp, str],
    hour: int,
    holiday: int,
    temperature_c: float,
    humidity_pct: float,
    windspeed_kmh: float,
    season: int,
    weathersit: int,
    expected_features: list[str],
) -> pd.DataFrame:
    """Validate raw inputs and transform them into a single-row 21-feature DataFrame.

    Parameters
    ----------
    date_input : date, datetime, Timestamp, or str ('YYYY-MM-DD')
        Calendar date within 2011-01-01 through 2012-12-31.
    hour : int
        Hour of the day (0 to 23).
    holiday : int
        Public holiday flag (0 = non-holiday, 1 = public holiday).
    temperature_c : float
        Ambient temperature in degrees Celsius (0.0 to 41.0).
    humidity_pct : float
        Relative humidity percentage (0.0 to 100.0).
    windspeed_kmh : float
        Wind speed in km/h (0.0 to 67.0).
    season : int
        Season code (1 = Spring, 2 = Summer, 3 = Fall, 4 = Winter).
    weathersit : int
        Weather situation code (1 = Clear, 2 = Mist/Cloudy, 3 = Light Rain/Snow,
        4 = Heavy Rain/Ice/Fog).
    expected_features : list[str]
        Authoritative ordered feature names from `model.feature_names_in_`.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame ordered strictly according to `expected_features`.
    """
    # 1. Validate all raw inputs before transformation
    parsed_date = _validate_date(date_input)
    hour_val = _validate_int_range(hour, "hour", 0, 23)
    holiday_val = _validate_int_range(holiday, "holiday", 0, 1)
    season_val = _validate_int_range(season, "season", 1, 4)
    weathersit_val = _validate_int_range(weathersit, "weathersit", 1, 4)

    temp_c = _validate_float_range(temperature_c, "temperature_c", 0.0, MAX_TEMP_C)
    hum_pct = _validate_float_range(humidity_pct, "humidity_pct", 0.0, MAX_HUMIDITY_PCT)
    wind_kmh = _validate_float_range(windspeed_kmh, "windspeed_kmh", 0.0, MAX_WINDSPEED_KMH)

    # 2. Derive calendar features matching Notebooks 01-04
    yr = parsed_date.year - 2011
    month = parsed_date.month
    day = parsed_date.day
    # Convert Python weekday (Mon=0..Sun=6) to UCI weekday (Sun=0..Sat=6)
    weekday = (parsed_date.weekday() + 1) % 7
    # Working day is 1 when neither weekend (Sun=0, Sat=6) nor holiday
    workingday = 1 if (weekday not in (0, 6) and holiday_val == 0) else 0

    # 3. Apply cyclical sine/cosine encodings from Notebook 04
    hour_sin = float(np.sin(2 * np.pi * hour_val / 24))
    hour_cos = float(np.cos(2 * np.pi * hour_val / 24))
    month_sin = float(np.sin(2 * np.pi * (month - 1) / 12))
    month_cos = float(np.cos(2 * np.pi * (month - 1) / 12))
    weekday_sin = float(np.sin(2 * np.pi * weekday / 7))
    weekday_cos = float(np.cos(2 * np.pi * weekday / 7))

    # 4. Normalize physical weather inputs using UCI scaling constants
    temp_norm = temp_c / MAX_TEMP_C
    hum_norm = hum_pct / MAX_HUMIDITY_PCT
    windspeed_norm = wind_kmh / MAX_WINDSPEED_KMH

    # 5. Assemble engineered feature dictionary (including one-hot encodings)
    feature_dict = {
        "yr": yr,
        "day": day,
        "holiday": holiday_val,
        "workingday": workingday,
        "temp": temp_norm,
        "hum": hum_norm,
        "windspeed": windspeed_norm,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "month_sin": month_sin,
        "month_cos": month_cos,
        "weekday_sin": weekday_sin,
        "weekday_cos": weekday_cos,
        "season_1": 1 if season_val == 1 else 0,
        "season_2": 1 if season_val == 2 else 0,
        "season_3": 1 if season_val == 3 else 0,
        "season_4": 1 if season_val == 4 else 0,
        "weathersit_1": 1 if weathersit_val == 1 else 0,
        "weathersit_2": 1 if weathersit_val == 2 else 0,
        "weathersit_3": 1 if weathersit_val == 3 else 0,
        "weathersit_4": 1 if weathersit_val == 4 else 0,
    }

    # Verify one-hot groups each have exactly one active category
    if sum(feature_dict[f"season_{i}"] for i in range(1, 5)) != 1:
        raise ValueError("Internal error: season one-hot encoding must contain exactly one 1.")
    if sum(feature_dict[f"weathersit_{i}"] for i in range(1, 5)) != 1:
        raise ValueError("Internal error: weathersit one-hot encoding must contain exactly one 1.")

    # Verify exact feature set alignment with the trained model before reordering
    if set(feature_dict.keys()) != set(expected_features):
        missing = set(expected_features) - set(feature_dict.keys())
        extra = set(feature_dict.keys()) - set(expected_features)
        raise ValueError(f"Feature mismatch! Missing: {missing}, Extra: {extra}")

    features_df = pd.DataFrame([feature_dict])[expected_features]

    # 6. Final sanity checks before model inference
    if features_df.shape != (1, EXPECTED_FEATURE_COUNT):
        raise ValueError(f"Expected feature shape (1, {EXPECTED_FEATURE_COUNT}), got {features_df.shape}.")
    if list(features_df.columns) != expected_features:
        raise ValueError("Feature column order does not match model.feature_names_in_.")
    if features_df.isnull().sum().sum() != 0:
        raise ValueError("Engineered feature DataFrame contains missing values.")
    if not np.isfinite(features_df.to_numpy(dtype=float)).all():
        raise ValueError("Engineered feature DataFrame contains non-finite values.")

    return features_df


def predict_bike_rentals(
    date_input: Union[dt.date, dt.datetime, pd.Timestamp, str],
    hour: int,
    holiday: int,
    temperature_c: float,
    humidity_pct: float,
    windspeed_kmh: float,
    season: int,
    weathersit: int,
    model: Any = None,
) -> dict[str, Any]:
    """Predict hourly bike rental demand from raw calendar and weather inputs.

    Parameters
    ----------
    date_input : date, datetime, Timestamp, or str ('YYYY-MM-DD')
        Date between 2011-01-01 and 2012-12-31.
    hour : int
        Hour of the day (0 to 23).
    holiday : int
        Public holiday indicator (0 or 1).
    temperature_c : float
        Temperature in degrees Celsius (0.0 to 41.0).
    humidity_pct : float
        Relative humidity percentage (0.0 to 100.0).
    windspeed_kmh : float
        Wind speed in km/h (0.0 to 67.0).
    season : int
        Season code (1 = Spring, 2 = Summer, 3 = Fall, 4 = Winter).
    weathersit : int
        Weather situation code (1 to 4).
    model : Any, optional
        Pre-loaded scikit-learn model. If None, loads the default saved Random Forest model.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - `predicted_rentals` (int): Non-negative rounded rental count prediction.
        - `raw_prediction` (float): Unrounded floating-point prediction from the model.
        - `derived_inputs` (dict): Derived `yr`, `month`, `day`, `weekday`, `workingday`.
    """
    active_model = model if model is not None else load_model()
    expected_features = list(active_model.feature_names_in_)

    features_df = build_feature_dataframe(
        date_input=date_input,
        hour=hour,
        holiday=holiday,
        temperature_c=temperature_c,
        humidity_pct=humidity_pct,
        windspeed_kmh=windspeed_kmh,
        season=season,
        weathersit=weathersit,
        expected_features=expected_features,
    )

    raw_prediction = float(active_model.predict(features_df)[0])
    predicted_rentals = max(0, int(round(raw_prediction)))

    parsed_date = _validate_date(date_input)
    uci_weekday = (parsed_date.weekday() + 1) % 7

    return {
        "predicted_rentals": predicted_rentals,
        "raw_prediction": raw_prediction,
        "derived_inputs": {
            "date": parsed_date.isoformat(),
            "yr": int(features_df["yr"].iloc[0]),
            "month": parsed_date.month,
            "day": int(features_df["day"].iloc[0]),
            "weekday": uci_weekday,
            "workingday": int(features_df["workingday"].iloc[0]),
        },
    }


def _expect_value_error(label: str, fn_call) -> None:
    """Helper to verify invalid inputs raise ValueError cleanly during self-tests."""
    try:
        fn_call()
    except ValueError as err:
        print(f"  [PASS] {label}: raised ValueError -> {err}")
        return
    raise AssertionError(f"[FAIL] {label}: expected ValueError, but call succeeded!")


if __name__ == "__main__":
    print("=== Running Bike Rental Prediction Pipeline Tests ===")
    loaded_rf = load_model()
    print(f"Loaded model from: {get_default_model_path()}")
    print(f"Expected features ({len(loaded_rf.feature_names_in_)}): {list(loaded_rf.feature_names_in_)}")

    # 1. Valid working-day prediction (also test automatic model loading with model=None)
    res_workday = predict_bike_rentals(
        date_input="2012-09-12",
        hour=17,
        holiday=0,
        temperature_c=24.6,
        humidity_pct=55.0,
        windspeed_kmh=12.0,
        season=3,
        weathersit=1,
    )
    assert isinstance(res_workday["predicted_rentals"], int) and res_workday["predicted_rentals"] >= 0
    assert res_workday["derived_inputs"]["workingday"] == 1
    print(f"\n[PASS] Valid working day (2012-09-12 17:00): {res_workday}")

    # 2. Weekend date (2012-09-15 is a Saturday -> UCI weekday = 6, workingday = 0)
    res_weekend = predict_bike_rentals(
        date_input=dt.date(2012, 9, 15),
        hour=14,
        holiday=0,
        temperature_c=22.0,
        humidity_pct=60.0,
        windspeed_kmh=10.0,
        season=3,
        weathersit=1,
        model=loaded_rf,
    )
    assert isinstance(res_weekend["predicted_rentals"], int) and res_weekend["predicted_rentals"] >= 0
    assert res_weekend["derived_inputs"]["weekday"] == 6
    assert res_weekend["derived_inputs"]["workingday"] == 0
    print(f"[PASS] Weekend date (2012-09-15 14:00): {res_weekend}")

    # 3. Public holiday on a weekday (2012-07-04 is Wednesday -> workingday must be 0)
    res_holiday = predict_bike_rentals(
        date_input="2012-07-04",
        hour=12,
        holiday=1,
        temperature_c=30.0,
        humidity_pct=50.0,
        windspeed_kmh=15.0,
        season=3,
        weathersit=1,
        model=loaded_rf,
    )
    assert isinstance(res_holiday["predicted_rentals"], int) and res_holiday["predicted_rentals"] >= 0
    assert res_holiday["derived_inputs"]["weekday"] == 3
    assert res_holiday["derived_inputs"]["workingday"] == 0
    print(f"[PASS] Public holiday (2012-07-04 12:00): {res_holiday}")

    # 4-8. Invalid input validation tests
    print("\nTesting invalid input error handling:")
    _expect_value_error(
        "Invalid hour (24)",
        lambda: predict_bike_rentals("2012-09-12", 24, 0, 20.0, 50.0, 10.0, 3, 1, model=loaded_rf),
    )
    _expect_value_error(
        "Invalid hour (-1)",
        lambda: predict_bike_rentals("2012-09-12", -1, 0, 20.0, 50.0, 10.0, 3, 1, model=loaded_rf),
    )
    _expect_value_error(
        "Invalid season (5)",
        lambda: predict_bike_rentals("2012-09-12", 12, 0, 20.0, 50.0, 10.0, 5, 1, model=loaded_rf),
    )
    _expect_value_error(
        "Invalid weathersit (0)",
        lambda: predict_bike_rentals("2012-09-12", 12, 0, 20.0, 50.0, 10.0, 3, 0, model=loaded_rf),
    )
    _expect_value_error(
        "Invalid temperature (45.0 C)",
        lambda: predict_bike_rentals("2012-09-12", 12, 0, 45.0, 50.0, 10.0, 3, 1, model=loaded_rf),
    )
    _expect_value_error(
        "Invalid humidity (105.0%)",
        lambda: predict_bike_rentals("2012-09-12", 12, 0, 20.0, 105.0, 10.0, 3, 1, model=loaded_rf),
    )
    _expect_value_error(
        "Invalid windspeed (-3.0 km/h)",
        lambda: predict_bike_rentals("2012-09-12", 12, 0, 20.0, 50.0, -3.0, 3, 1, model=loaded_rf),
    )
    _expect_value_error(
        "Date outside training period (2013-01-01)",
        lambda: predict_bike_rentals("2013-01-01", 12, 0, 20.0, 50.0, 10.0, 1, 1, model=loaded_rf),
    )
    _expect_value_error(
        "Date before training period (2010-12-31)",
        lambda: predict_bike_rentals("2010-12-31", 12, 0, 20.0, 50.0, 10.0, 1, 1, model=loaded_rf),
    )

    print("\nAll prediction pipeline tests passed successfully.")
