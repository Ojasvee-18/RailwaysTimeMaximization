"""
Historical Data Backfill
========================
One-time script to populate:
  1. weather_logs — 15 months of hourly weather from Open-Meteo Archive
  2. historical_delays — avg delay per train at NDLS from RailRadar
"""

import os
import sys
import httpx
from datetime import datetime, timedelta
from dotenv import load_dotenv

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.db import get_db, init_db
from src.models import WeatherLog, HistoricalDelay

load_dotenv()

STATION   = os.getenv("TARGET_STATION", "NDLS")
LATITUDE  = float(os.getenv("STATION_LAT", "28.6214"))
LONGITUDE = float(os.getenv("STATION_LON", "77.2148"))
RR_API_KEY = os.getenv("RR_API_KEY", "").strip()

# Well-known trains that stop at NDLS — we pull their avg delay data
NDLS_TRAINS = [
    "12951", "12952",  # Mumbai Rajdhani
    "12423", "12424",  # Dibrugarh Rajdhani
    "12301", "12302",  # Howrah Rajdhani
    "12001", "12002",  # Bhopal Shatabdi
    "12009", "12010",  # Ahmedabad Shatabdi
    "12259", "12260",  # Sealdah Duronto
    "22435", "22436",  # Vande Bharat (Delhi-Varanasi)
    "12621", "12622",  # Tamil Nadu Express
    "12615", "12616",  # Grand Trunk Express
    "12625", "12626",  # Kerala Express
    "12627", "12628",  # Karnataka Express
    "12137", "12138",  # Punjab Mail
    "12311", "12312",  # Kalka Mail
    "12229", "12230",  # Lucknow Mail
    "12557", "12558",  # Sapt Kranti Express
    "12561", "12562",  # Swatantrata Sainani SF
    "12381", "12382",  # Poorva Express
    "12171", "12172",  # LTT Haridwar AC Express
    "22691", "22692",  # Rajdhani (Bangalore)
    "12269", "12270",  # Duronto (Chennai)
]


def backfill_weather():
    """Pull ~15 months of hourly weather from Open-Meteo Archive."""
    end_date = datetime.utcnow().strftime("%Y-%m-%d")
    start_date = (datetime.utcnow() - timedelta(days=450)).strftime("%Y-%m-%d")

    print(f"[Weather] Fetching archive {start_date} → {end_date} ...")

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,precipitation,wind_speed_10m",
    }

    resp = httpx.get(url, params=params, timeout=60.0)
    resp.raise_for_status()
    data = resp.json()

    hourly = data.get("hourly", {})
    times   = hourly.get("time", [])
    temps   = hourly.get("temperature_2m", [])
    precips = hourly.get("precipitation", [])
    winds   = hourly.get("wind_speed_10m", [])

    print(f"[Weather] Got {len(times)} hourly records. Inserting...")

    inserted = 0
    with get_db() as db:
        for i, ts_str in enumerate(times):
            ts = datetime.fromisoformat(ts_str)
            exists = db.query(WeatherLog).filter_by(
                station_code=STATION, timestamp=ts
            ).first()
            if exists:
                continue

            db.add(WeatherLog(
                station_code=STATION,
                timestamp=ts,
                temperature_2m=temps[i] if i < len(temps) else None,
                visibility_m=None,  # archive doesn't provide visibility
                wind_speed_10m=winds[i] if i < len(winds) else None,
                precipitation_mm=precips[i] if i < len(precips) else None,
                weather_code=None,  # archive doesn't provide weather code
            ))
            inserted += 1

            if inserted % 2000 == 0:
                db.flush()
                print(f"  ... {inserted} rows inserted")

    print(f"[Weather] Done — {inserted} new rows inserted.")


def backfill_delays():
    """Pull average delay data for known NDLS trains from RailRadar."""
    print(f"[Delays] Fetching avg delays for {len(NDLS_TRAINS)} trains...")

    headers = {
        "X-API-Key": RR_API_KEY,
        "Authorization": f"Bearer {RR_API_KEY}",
    }

    inserted = 0
    errors = 0

    with get_db() as db:
        for train_num in NDLS_TRAINS:
            url = f"https://api.railradar.org/api/v1/trains/{train_num}/average-delay"
            try:
                resp = httpx.get(url, headers=headers, timeout=15.0)
                if resp.status_code != 200:
                    errors += 1
                    continue

                data = resp.json()
                station_delays = data.get("stationDelays", [])

                for sd in station_delays:
                    station = sd.get("station", {})
                    code = station.get("code", "")
                    if not code:
                        continue

                    avg_arr = sd.get("averageArrivalDelayMinutes")
                    avg_dep = sd.get("averageDepartureDelayMinutes")

                    exists = db.query(HistoricalDelay).filter_by(
                        train_number=train_num, station_code=code
                    ).first()

                    if exists:
                        exists.avg_arrival_delay = avg_arr
                        exists.avg_departure_delay = avg_dep
                        exists.fetched_at = datetime.utcnow()
                    else:
                        db.add(HistoricalDelay(
                            train_number=train_num,
                            station_code=code,
                            avg_arrival_delay=avg_arr,
                            avg_departure_delay=avg_dep,
                        ))
                        inserted += 1

            except Exception as e:
                print(f"  ✗ Train {train_num}: {e}")
                errors += 1

    print(f"[Delays] Done — {inserted} rows inserted, {errors} errors.")


if __name__ == "__main__":
    init_db()
    print("=" * 60)
    print("  Historical Data Backfill")
    print("=" * 60)
    backfill_weather()
    print()
    backfill_delays()
    print("\nAll done!")
