"""
Delay Predictor
===============
XGBoost regressor: predicts delay_arrival_min from weather + time features.
Falls back gracefully if no trained model exists.
"""

import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path


MODEL_DIR  = Path(__file__).parent.parent / "models"
MODEL_PATH = MODEL_DIR / "delay_predictor.joblib"

_model = None


def _load_model():
    global _model
    if MODEL_PATH.exists():
        _model = joblib.load(MODEL_PATH)
        return True
    return False


def predict_delay(
    hour: int,
    day_of_week: int,
    temperature: float = 25.0,
    precipitation: float = 0.0,
    wind_speed: float = 5.0,
    weather_code: int = 0,
    train_type: str = "EXP",
    historical_avg: float = 5.0,
) -> float | None:
    """
    Predict expected delay in minutes for a single train.
    Returns None if no model is trained yet.
    """
    global _model
    if _model is None:
        if not _load_model():
            return None

    # One-hot encode train type
    type_map = {"RAJ": 0, "VB": 0, "SHT": 1, "DUR": 2, "SF": 3, "EXP": 4, "PASS": 5}
    type_code = type_map.get(train_type.upper(), 4)

    features = np.array([[
        hour, day_of_week, temperature, precipitation,
        wind_speed, weather_code, type_code, historical_avg
    ]])

    pred = _model.predict(features)[0]
    return max(0.0, round(pred, 1))


def predict_batch(df: pd.DataFrame) -> pd.Series:
    """Predict delays for a DataFrame with appropriate columns."""
    global _model
    if _model is None:
        if not _load_model():
            return pd.Series([None] * len(df), index=df.index)

    feature_cols = [
        "hour", "day_of_week", "temperature_2m", "precipitation_mm",
        "wind_speed_10m", "weather_code", "train_type_code", "historical_avg"
    ]
    X = df[feature_cols].fillna(0)
    preds = _model.predict(X)
    return pd.Series(np.maximum(0, preds), index=df.index)
