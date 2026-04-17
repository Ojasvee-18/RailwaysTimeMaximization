"""
Test: FastAPI endpoints with TestClient.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)


def test_health():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "station" in data
    print(f"  ✓ Health: {data}")


def test_stats():
    resp = client.get("/api/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert "total_trains" in data
    assert "on_time_percent" in data
    print(f"  ✓ Stats: {data}")


def test_live_trains():
    resp = client.get("/api/trains/live")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    print(f"  ✓ Live trains: {len(data)} trains")


def test_weather():
    resp = client.get("/api/weather/current")
    assert resp.status_code == 200
    data = resp.json()
    # Might return "No weather data yet" which is fine
    print(f"  ✓ Weather: {data}")


def test_platforms():
    resp = client.get("/api/platforms")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 16
    print(f"  ✓ Platforms: {len(data)} entries")


def test_dashboard_page():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Rail Traffic AI" in resp.text
    print(f"  ✓ Dashboard HTML served")
