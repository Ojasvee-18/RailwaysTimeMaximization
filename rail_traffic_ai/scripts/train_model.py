"""
Model Training Script
=====================
Joins train_events + weather_logs, trains XGBoost delay predictor,
saves model artifact to models/delay_predictor.joblib.

Run: python scripts/train_model.py
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

try:
    from xgboost import XGBRegressor
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor as XGBRegressor

from src.db import get_db, init_db, engine
from src.models import TrainEvent, WeatherLog, HistoricalDelay

MODEL_DIR = Path(__file__).parent.parent / "models"


def load_training_data() -> pd.DataFrame:
    """Join train events with weather logs on the matching hour."""
    print("[Train] Loading data from database...")

    # Read tables into DataFrames
    train_df = pd.read_sql(
        "SELECT * FROM train_events WHERE delay_arrival_min IS NOT NULL",
        engine
    )
    weather_df = pd.read_sql("SELECT * FROM weather_logs", engine)
    delay_df = pd.read_sql("SELECT * FROM historical_delays", engine)

    if train_df.empty:
        print("  ✗ No train event data found. Run the collector first.")
        sys.exit(1)

    print(f"  Trains: {len(train_df)} | Weather: {len(weather_df)} | Hist delays: {len(delay_df)}")

    # Create join key: round scheduled_arrival to the nearest hour
    train_df["arrival_hour"] = pd.to_datetime(train_df["scheduled_arrival"]).dt.floor("h")
    weather_df["timestamp"] = pd.to_datetime(weather_df["timestamp"])

    # Merge weather
    merged = train_df.merge(
        weather_df[["timestamp", "temperature_2m", "precipitation_mm",
                     "wind_speed_10m", "weather_code"]],
        left_on="arrival_hour",
        right_on="timestamp",
        how="left",
    )

    # Merge historical avg delay
    merged = merged.merge(
        delay_df[["train_number", "station_code", "avg_arrival_delay"]],
        left_on="train_number",
        right_on="train_number",
        how="left",
    )

    # Engineer features
    merged["hour"] = pd.to_datetime(merged["scheduled_arrival"]).dt.hour
    merged["day_of_week"] = pd.to_datetime(merged["journey_date"]).dt.dayofweek

    type_map = {"RAJ": 0, "VB": 0, "SHT": 1, "DUR": 2, "SF": 3, "EXP": 4, "PASS": 5}
    merged["train_type_code"] = merged["train_type"].map(
        lambda x: type_map.get(str(x).upper(), 4)
    )
    merged["historical_avg"] = merged["avg_arrival_delay"].fillna(5.0)

    return merged


def train():
    init_db()
    df = load_training_data()

    feature_cols = [
        "hour", "day_of_week", "temperature_2m", "precipitation_mm",
        "wind_speed_10m", "weather_code", "train_type_code", "historical_avg"
    ]
    target = "delay_arrival_min"

    # Drop rows where target is null
    df = df.dropna(subset=[target])
    df[feature_cols] = df[feature_cols].fillna(0)

    X = df[feature_cols]
    y = df[target]

    print(f"\n[Train] Dataset: {len(X)} samples, {len(feature_cols)} features")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"\n[Results]")
    print(f"  MAE:  {mae:.2f} minutes")
    print(f"  R²:   {r2:.3f}")

    # Feature importance
    if hasattr(model, "feature_importances_"):
        print(f"\n[Feature Importance]")
        for col, imp in sorted(
            zip(feature_cols, model.feature_importances_), key=lambda x: -x[1]
        ):
            print(f"  {col:25s} {imp:.4f}")

    # Save model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "delay_predictor.joblib"
    joblib.dump(model, model_path)
    print(f"\n[Saved] {model_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("  Delay Predictor — Model Training")
    print("=" * 60)
    train()
