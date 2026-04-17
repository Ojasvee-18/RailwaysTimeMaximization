"""
Collector Service
=================
Async polling loop that feeds live data into PostgreSQL:
  - RailRadar: station board every 2 minutes
  - Open-Meteo: weather every 30 minutes
"""

import os
import re
import asyncio
import httpx
from datetime import datetime, timedelta, date, timezone
from dotenv import load_dotenv

from src.db import get_db, init_db
from src.models import TrainEvent, WeatherLog

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RR_API_KEY = os.getenv("RR_API_KEY", "").strip()
STATION    = os.getenv("TARGET_STATION", "NDLS")
LATITUDE   = float(os.getenv("STATION_LAT", "28.6214"))
LONGITUDE  = float(os.getenv("STATION_LON", "77.2148"))

RR_BASE    = "https://api.railradar.org"
METEO_BASE = "https://api.open-meteo.com/v1/forecast"

TRAIN_POLL_SECONDS   = 120   # 2 minutes
WEATHER_POLL_SECONDS = 1800  # 30 minutes

# IST offset: UTC+5:30
IST = timezone(timedelta(hours=5, minutes=30))

_last_weather_fetch: datetime | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _rr_headers() -> dict:
    return {
        "X-API-Key": RR_API_KEY,
        "Authorization": f"Bearer {RR_API_KEY}",
        "Accept": "application/json",
    }


def _parse_time_str(time_str: str | None, ref_date: date) -> datetime | None:
    """Parse 'HH:MM' string into a datetime on ref_date in IST."""
    if not time_str:
        return None
    try:
        parts = time_str.strip().split(":")
        h, m = int(parts[0]), int(parts[1])
        # IST datetime (naive but represents IST)
        return datetime(ref_date.year, ref_date.month, ref_date.day, h, m)
    except (ValueError, IndexError):
        return None


def _parse_delay_display(display: str | None) -> int:
    """
    Parse delay from RailRadar format.
    Actual formats seen:
      - "On Time" → 0
      - "" → 0
      - "01:34" → 94 minutes (1h 34m late)
      - "00:15" → 15 minutes
    """
    if not display or not display.strip():
        return 0
    display = display.strip()

    if display.lower() in ("on time", "right time"):
        return 0

    # Try HH:MM format (e.g., "01:34" = 1 hour 34 minutes late)
    hhmm = re.match(r"^(\d{1,2}):(\d{2})$", display)
    if hhmm:
        hours = int(hhmm.group(1))
        mins = int(hhmm.group(2))
        return hours * 60 + mins

    # Try "X min late" format (fallback)
    m = re.search(r"(\d+)\s*min", display, re.IGNORECASE)
    if m:
        return int(m.group(1))

    return 0


def _compute_expected_time(scheduled: datetime | None, delay_min: int) -> datetime | None:
    """Compute expected time = scheduled + delay."""
    if scheduled is None:
        return None
    if delay_min <= 0:
        return scheduled
    return scheduled + timedelta(minutes=delay_min)


# ---------------------------------------------------------------------------
# Train Data Collection
# ---------------------------------------------------------------------------
async def fetch_train_data():
    """
    Poll RailRadar Live Station Board for the target station.
    GET /api/v1/stations/{stationCode}/live?hours=4
    """
    url = f"{RR_BASE}/api/v1/stations/{STATION}/live"
    params = {"hours": 4}

    now_ist = datetime.now()
    print(f"[{now_ist:%H:%M:%S}] Fetching trains for {STATION}...")

    async with httpx.AsyncClient(timeout=20.0) as client:
        try:
            resp = await client.get(url, headers=_rr_headers(), params=params)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as e:
            print(f"  ✗ RailRadar HTTP {e.response.status_code}: {e.response.text[:200]}")
            return
        except Exception as e:
            print(f"  ✗ RailRadar error: {e}")
            return

    trains = data.get("data", {}).get("trains", [])
    today = date.today()
    upserted = 0

    with get_db() as db:
        for entry in trains:
            train_info = entry.get("train", {})
            schedule   = entry.get("schedule", {})
            live       = entry.get("live", {})
            status     = entry.get("status", {})

            train_num = train_info.get("number", "")
            if not train_num:
                continue

            journey_dt = entry.get("journeyDate")
            if journey_dt:
                try:
                    jdate = datetime.strptime(journey_dt, "%Y-%m-%d").date()
                except ValueError:
                    jdate = today
            else:
                jdate = today

            # Direction: use sourceStationCode / destinationStationCode
            dst_code = train_info.get("destinationStationCode", "")
            src_code = train_info.get("sourceStationCode", "")

            if dst_code == STATION:
                direction = "INBOUND"
            elif src_code == STATION:
                direction = "OUTBOUND"
            else:
                # Passing through: has both arrival and departure
                if schedule.get("arrival") and schedule.get("departure"):
                    direction = "THROUGH"
                else:
                    direction = "INBOUND"

            # Parse scheduled times (IST)
            sched_arr = _parse_time_str(schedule.get("arrival"), jdate)
            sched_dep = _parse_time_str(schedule.get("departure"), jdate)

            # Parse delay from "HH:MM" or "On Time" format
            delay_arr = _parse_delay_display(live.get("arrivalDelayDisplay"))
            delay_dep = _parse_delay_display(live.get("departureDelayDisplay"))

            # Compute expected = scheduled + delay
            exp_arr = _compute_expected_time(sched_arr, delay_arr)
            exp_dep = _compute_expected_time(sched_dep, delay_dep)

            platform = entry.get("platform") or ""

            # Upsert: update if (train_number, journey_date, direction) exists
            existing = (
                db.query(TrainEvent)
                .filter_by(train_number=train_num, journey_date=jdate, direction=direction)
                .first()
            )

            if existing:
                existing.scheduled_arrival   = sched_arr
                existing.scheduled_departure = sched_dep
                existing.expected_arrival    = exp_arr
                existing.expected_departure  = exp_dep
                existing.delay_arrival_min   = delay_arr
                existing.delay_departure_min = delay_dep
                existing.actual_platform     = platform
                existing.has_arrived  = status.get("hasArrived", False)
                existing.has_departed = status.get("hasDeparted", False)
                existing.is_cancelled = status.get("isCancelled", False)
                existing.is_diverted  = status.get("isDiverted", False)
                existing.last_api_update = datetime.now()
            else:
                new_event = TrainEvent(
                    train_number=train_num,
                    train_name=train_info.get("name", ""),
                    train_type=train_info.get("type", ""),
                    direction=direction,
                    journey_date=jdate,
                    scheduled_arrival=sched_arr,
                    scheduled_departure=sched_dep,
                    expected_arrival=exp_arr,
                    expected_departure=exp_dep,
                    delay_arrival_min=delay_arr,
                    delay_departure_min=delay_dep,
                    actual_platform=platform,
                    has_arrived=status.get("hasArrived", False),
                    has_departed=status.get("hasDeparted", False),
                    is_cancelled=status.get("isCancelled", False),
                    is_diverted=status.get("isDiverted", False),
                    last_api_update=datetime.now(),
                )
                db.add(new_event)
            upserted += 1

    # Log a summary with some delay info
    delayed = [e for e in trains if _parse_delay_display(e.get("live", {}).get("arrivalDelayDisplay")) > 0]
    print(f"  ✓ Upserted {upserted} trains (of {len(trains)} from API), {len(delayed)} delayed")


# ---------------------------------------------------------------------------
# Weather Collection
# ---------------------------------------------------------------------------
async def fetch_weather():
    """
    Poll Open-Meteo Forecast API for current weather at the station.
    """
    global _last_weather_fetch

    url = METEO_BASE
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": "temperature_2m,visibility,precipitation,wind_speed_10m",
        "current_weather": "true",
        "forecast_days": 1,
        "timezone": "Asia/Kolkata",
    }

    print(f"[{datetime.now():%H:%M:%S}] Fetching weather...")

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"  ✗ Weather error: {e}")
            return

    current = data.get("current_weather", {})
    hourly  = data.get("hourly", {})

    # Find the hourly index matching the current IST hour
    now_ist = datetime.now()
    current_hour_str = now_ist.strftime("%Y-%m-%dT%H:00")
    time_list = hourly.get("time", [])

    try:
        idx = time_list.index(current_hour_str)
    except ValueError:
        idx = 0

    temp    = current.get("temperature", hourly.get("temperature_2m", [None])[idx])
    wind    = current.get("windspeed",   hourly.get("wind_speed_10m", [None])[idx])
    wcode   = current.get("weathercode", None)
    vis     = hourly.get("visibility", [None])[idx] if "visibility" in hourly else None
    precip  = hourly.get("precipitation", [0.0])[idx] if "precipitation" in hourly else 0.0

    # Round to the IST hour
    ts = now_ist.replace(minute=0, second=0, microsecond=0)

    with get_db() as db:
        existing = db.query(WeatherLog).filter_by(
            station_code=STATION, timestamp=ts
        ).first()

        if not existing:
            db.add(WeatherLog(
                station_code=STATION,
                timestamp=ts,
                temperature_2m=temp,
                visibility_m=vis,
                wind_speed_10m=wind,
                precipitation_mm=precip,
                weather_code=wcode,
            ))
            print(f"  ✓ Weather: {temp}°C, vis={vis}m, wind={wind}km/h, code={wcode}")
        else:
            print(f"  – Weather already logged for {ts}")

    _last_weather_fetch = datetime.now()


# ---------------------------------------------------------------------------
# Main Polling Loop
# ---------------------------------------------------------------------------
def _should_fetch_weather() -> bool:
    global _last_weather_fetch
    if _last_weather_fetch is None:
        return True
    return (datetime.now() - _last_weather_fetch).total_seconds() >= WEATHER_POLL_SECONDS


async def polling_loop():
    """Main async loop: trains every 2 min, weather every 30 min."""
    print(f"{'='*60}")
    print(f"  Rail Traffic AI — Collector")
    print(f"  Station: {STATION}  |  Lat: {LATITUDE}  |  Lon: {LONGITUDE}")
    print(f"  Train poll: {TRAIN_POLL_SECONDS}s  |  Weather poll: {WEATHER_POLL_SECONDS}s")
    print(f"{'='*60}")

    init_db()

    while True:
        tasks = [fetch_train_data()]
        if _should_fetch_weather():
            tasks.append(fetch_weather())

        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.sleep(TRAIN_POLL_SECONDS)


if __name__ == "__main__":
    asyncio.run(polling_loop())
