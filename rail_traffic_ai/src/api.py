"""
FastAPI Backend
===============
REST endpoints + WebSocket for the live dashboard.
"""

import os
import json
import asyncio
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import List, Dict, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from dotenv import load_dotenv
from sqlalchemy import func

from src.db import get_db, init_db
from src.models import TrainEvent, WeatherLog, HistoricalDelay
from src.optimizer import optimize_platforms, get_pending_trains
from src.predictor import predict_delay

load_dotenv()

STATION = os.getenv("TARGET_STATION", "NDLS")

app = FastAPI(title="Rail Traffic AI", version="1.0.0")

# Serve static files
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def dashboard():
    index_path = static_dir / "index.html"
    if index_path.exists():
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Dashboard not found. Place index.html in src/static/</h1>")


# ---------------------------------------------------------------------------
# REST Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"status": "ok", "station": STATION, "time": datetime.utcnow().isoformat()}


@app.get("/api/trains/live")
def get_live_trains(
    target_date: Optional[str] = Query(None, description="YYYY-MM-DD, defaults to today"),
):
    """All trains for today that haven't fully departed, ordered by arrival."""
    dt = date.today()
    if target_date:
        try:
            dt = datetime.strptime(target_date, "%Y-%m-%d").date()
        except ValueError:
            raise HTTPException(400, "Invalid date format. Use YYYY-MM-DD.")

    with get_db() as db:
        trains = (
            db.query(TrainEvent)
            .filter(TrainEvent.journey_date == dt, TrainEvent.is_cancelled == False)
            .order_by(TrainEvent.scheduled_arrival)
            .all()
        )
        return [_train_to_dict(t) for t in trains]


@app.get("/api/trains/{train_number}")
def get_train_detail(train_number: str):
    """Specific train info for today."""
    with get_db() as db:
        t = (
            db.query(TrainEvent)
            .filter_by(train_number=train_number, journey_date=date.today())
            .first()
        )
        if not t:
            raise HTTPException(404, f"Train {train_number} not found for today.")
        return _train_to_dict(t)


@app.get("/api/weather/current")
def get_current_weather():
    """Latest weather snapshot."""
    with get_db() as db:
        w = (
            db.query(WeatherLog)
            .filter_by(station_code=STATION)
            .order_by(WeatherLog.timestamp.desc())
            .first()
        )
        if not w:
            return {"message": "No weather data yet."}
        return {
            "station": STATION,
            "timestamp": w.timestamp.isoformat() if w.timestamp else None,
            "temperature_c": w.temperature_2m,
            "visibility_m": w.visibility_m,
            "wind_speed_kmh": w.wind_speed_10m,
            "precipitation_mm": w.precipitation_mm,
            "weather_code": w.weather_code,
        }


@app.get("/api/platforms")
def get_platform_status():
    """
    Platform occupancy: which train is on which platform right now.
    Returns a list of 16 platforms with their current occupant (if any).
    """
    with get_db() as db:
        now = datetime.now()
        trains = (
            db.query(TrainEvent)
            .filter(
                TrainEvent.journey_date == date.today(),
                TrainEvent.is_cancelled == False,
                TrainEvent.has_departed == False,
            )
            .all()
        )

        # Build a map: platform_number -> best candidate train
        platform_map = {}
        for t in trains:
            # Use actual_platform from RailRadar
            plat_str = t.actual_platform
            if not plat_str or not plat_str.isdigit():
                continue
            plat = int(plat_str)
            if plat < 1 or plat > 16:
                continue

            arr = t.expected_arrival or t.scheduled_arrival
            dep = t.expected_departure or t.scheduled_departure
            # Use whichever time we have
            ref_time = arr or dep
            if not ref_time:
                continue

            info = {
                "train_number": t.train_number,
                "train_name": t.train_name,
                "actual": t.actual_platform,
                "suggested": t.optimized_platform,
                "delay": t.delay_arrival_min or 0,
            }

            # Determine status
            if t.has_arrived:
                info["status"] = "OCCUPIED"
            elif arr and arr <= now:
                # Should have arrived by now
                info["status"] = "OCCUPIED"
            elif ref_time and (ref_time - now).total_seconds() < 3600:
                # Arriving within 1 hour
                info["status"] = "ARRIVING_SOON"
            else:
                continue

            # Keep the closest train for each platform
            if plat not in platform_map:
                platform_map[plat] = info
            elif info["status"] == "OCCUPIED":
                platform_map[plat] = info

        platforms = []
        for p in range(1, 17):
            occupant = platform_map.get(p)
            platforms.append({
                "platform": p,
                "status": occupant["status"] if occupant else "FREE",
                "train": occupant,
            })

        return platforms


@app.post("/api/optimizer/run")
def run_optimizer():
    """Manually trigger the platform optimizer. Returns before/after comparison."""
    with get_db() as db:
        # Snapshot BEFORE optimization
        today_trains = (
            db.query(TrainEvent)
            .filter(
                TrainEvent.journey_date == date.today(),
                TrainEvent.is_cancelled == False,
                TrainEvent.has_departed == False,
            )
            .all()
        )
        before = {}
        for t in today_trains:
            before[t.id] = {
                "train_number": t.train_number,
                "train_name": t.train_name,
                "original_platform": t.actual_platform,
            }

    # Run optimizer
    assignments = optimize_platforms()

    # Build comparison
    changes = []
    reassigned = 0
    for eid, new_plat in assignments.items():
        info = before.get(eid, {})
        orig = info.get("original_platform", "?")
        orig_int = int(orig) if orig and str(orig).isdigit() else None
        if orig_int != new_plat:
            reassigned += 1
            changes.append({
                "train_number": info.get("train_number", "?"),
                "train_name": info.get("train_name", ""),
                "from_platform": orig,
                "to_platform": new_plat,
            })

    return {
        "status": "ok",
        "trains_total": len(assignments),
        "trains_reassigned": reassigned,
        "trains_unchanged": len(assignments) - reassigned,
        "changes": changes,
    }


@app.get("/api/stats")
def get_stats():
    """Dashboard KPIs."""
    with get_db() as db:
        today = date.today()
        trains = (
            db.query(TrainEvent)
            .filter(TrainEvent.journey_date == today, TrainEvent.is_cancelled == False)
            .all()
        )

        total = len(trains)
        if total == 0:
            return {
                "total_trains": 0,
                "on_time_percent": 0,
                "avg_delay_min": 0,
                "delayed_count": 0,
            }

        on_time = sum(1 for t in trains if (t.delay_arrival_min or 0) <= 5)
        avg_delay = sum(t.delay_arrival_min or 0 for t in trains) / total
        delayed = sum(1 for t in trains if (t.delay_arrival_min or 0) > 5)

        return {
            "total_trains": total,
            "on_time_percent": round((on_time / total) * 100, 1),
            "avg_delay_min": round(avg_delay, 1),
            "delayed_count": delayed,
        }


# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------
class ConnectionManager:
    def __init__(self):
        self.active: List[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        self.active.remove(ws)

    async def broadcast(self, message: dict):
        data = json.dumps(message, default=str)
        for ws in self.active[:]:
            try:
                await ws.send_text(data)
            except Exception:
                self.active.remove(ws)


manager = ConnectionManager()


@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket):
    await manager.connect(ws)
    try:
        while True:
            # Push fresh data every 30 seconds
            stats = get_stats()
            weather = get_current_weather()
            await ws.send_text(json.dumps({
                "type": "update",
                "stats": stats,
                "weather": weather,
                "timestamp": datetime.utcnow().isoformat(),
            }, default=str))
            await asyncio.sleep(30)
    except WebSocketDisconnect:
        manager.disconnect(ws)


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def startup():
    init_db()
    print(f"[API] Rail Traffic AI started — station: {STATION}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _train_to_dict(t: TrainEvent) -> dict:
    return {
        "id": t.id,
        "train_number": t.train_number,
        "train_name": t.train_name,
        "train_type": t.train_type,
        "direction": t.direction,
        "journey_date": t.journey_date.isoformat() if t.journey_date else None,
        "scheduled_arrival": t.scheduled_arrival.strftime("%H:%M") if t.scheduled_arrival else None,
        "scheduled_departure": t.scheduled_departure.strftime("%H:%M") if t.scheduled_departure else None,
        "expected_arrival": t.expected_arrival.strftime("%H:%M") if t.expected_arrival else None,
        "expected_departure": t.expected_departure.strftime("%H:%M") if t.expected_departure else None,
        "delay_arrival_min": t.delay_arrival_min or 0,
        "delay_departure_min": t.delay_departure_min or 0,
        "actual_platform": t.actual_platform,
        "optimized_platform": t.optimized_platform,
        "is_cancelled": t.is_cancelled,
        "has_arrived": t.has_arrived,
        "has_departed": t.has_departed,
        "last_updated": t.last_api_update.isoformat() if t.last_api_update else None,
    }
