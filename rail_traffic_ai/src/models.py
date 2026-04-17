"""
SQLAlchemy ORM models — mapped to RailRadar + Open-Meteo response schemas.
"""

from datetime import datetime, date
from sqlalchemy import (
    Column, Integer, String, Float, DateTime, Date, Boolean,
    UniqueConstraint, Index
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class TrainEvent(Base):
    """
    Each row = one train touching NDLS on a specific date.
    Maps directly to RailRadar LiveStationBoardTrain.
    """
    __tablename__ = "train_events"
    __table_args__ = (
        UniqueConstraint("train_number", "journey_date", "direction",
                         name="uq_train_date_dir"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)

    # --- Train identity (from train object) ---
    train_number = Column(String(10), nullable=False, index=True)
    train_name   = Column(String(200))
    train_type   = Column(String(20))          # RAJ, SHT, EXP, etc.

    # --- Direction we infer from source/destination vs NDLS ---
    direction = Column(String(10))             # INBOUND / OUTBOUND

    # --- Journey context ---
    journey_date = Column(Date, nullable=False, index=True)

    # --- Scheduled times (parsed from schedule.arrival / departure) ---
    scheduled_arrival   = Column(DateTime)
    scheduled_departure = Column(DateTime)

    # --- Live ETA (from live.expectedArrival / expectedDeparture) ---
    expected_arrival    = Column(DateTime)
    expected_departure  = Column(DateTime)

    # --- Delay (parsed from live delay display or computed) ---
    delay_arrival_min   = Column(Integer, default=0)
    delay_departure_min = Column(Integer, default=0)

    # --- Platform: what Indian Railways actually assigned ---
    actual_platform = Column(String(5))
    # --- Platform: what our optimizer suggests ---
    optimized_platform = Column(Integer)

    # --- Status flags (from RailRadar status object) ---
    is_cancelled = Column(Boolean, default=False)
    is_diverted  = Column(Boolean, default=False)
    has_arrived  = Column(Boolean, default=False)
    has_departed = Column(Boolean, default=False)

    # --- Metadata ---
    last_api_update = Column(DateTime, default=datetime.utcnow)
    created_at      = Column(DateTime, default=datetime.utcnow)


class WeatherLog(Base):
    """
    Hourly weather snapshots for the target station.
    Sourced from Open-Meteo Forecast + Historical APIs.
    """
    __tablename__ = "weather_logs"
    __table_args__ = (
        UniqueConstraint("station_code", "timestamp", name="uq_station_ts"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)

    station_code    = Column(String(20), nullable=False, index=True)
    timestamp       = Column(DateTime, nullable=False)

    temperature_2m  = Column(Float)            # °C
    visibility_m    = Column(Float)            # metres (null in archive)
    wind_speed_10m  = Column(Float)            # km/h
    precipitation_mm = Column(Float)           # mm
    weather_code    = Column(Integer)          # WMO code: 0=clear, 45=fog, 61=rain, 95=storm

    created_at = Column(DateTime, default=datetime.utcnow)


class HistoricalDelay(Base):
    """
    Average delay per train per station.
    Sourced from RailRadar /average-delay endpoint for ML training.
    """
    __tablename__ = "historical_delays"
    __table_args__ = (
        UniqueConstraint("train_number", "station_code", name="uq_train_station"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)

    train_number        = Column(String(10), nullable=False, index=True)
    station_code        = Column(String(10), nullable=False, index=True)
    avg_arrival_delay   = Column(Float)        # minutes
    avg_departure_delay = Column(Float)        # minutes

    fetched_at = Column(DateTime, default=datetime.utcnow)
