"""
Test: RailRadar API connectivity + response parsing.
"""
import os
import sys
import pytest
import httpx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv()

RR_API_KEY = os.getenv("RR_API_KEY", "").strip()
STATION = os.getenv("TARGET_STATION", "NDLS")


@pytest.mark.asyncio
async def test_station_live_board():
    """Verify we can hit the live station board and get trains back."""
    url = f"https://api.railradar.org/api/v1/stations/{STATION}/live"
    headers = {
        "X-API-Key": RR_API_KEY,
        "Authorization": f"Bearer {RR_API_KEY}",
    }
    params = {"hours": 2}

    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(url, headers=headers, params=params)

    assert resp.status_code == 200, f"Got {resp.status_code}: {resp.text[:200]}"
    data = resp.json()

    assert "data" in data, f"Missing 'data' wrapper: {list(data.keys())}"
    real_data = data["data"]
    
    assert "trains" in real_data, f"Missing 'trains' key: {list(real_data.keys())}"
    assert "station" in real_data, "Missing 'station' key"

    print(f"  Station: {real_data['station']}")
    print(f"  Total trains: {real_data.get('totalTrains', len(real_data['trains']))}")

    if real_data["trains"]:
        first = real_data["trains"][0]
        assert "train" in first, f"Missing 'train' in entry: {list(first.keys())}"
        print(f"  First train: {first['train'].get('number')} — {first['train'].get('name')}")


@pytest.mark.asyncio
async def test_weather_api():
    """Verify Open-Meteo returns valid forecast data."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": 28.6214,
        "longitude": 77.2148,
        "current_weather": "true",
        "hourly": "temperature_2m",
        "forecast_days": 1,
    }

    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(url, params=params)

    assert resp.status_code == 200
    data = resp.json()

    assert "current_weather" in data
    assert "temperature" in data["current_weather"]
    print(f"  Current temp: {data['current_weather']['temperature']}°C")
