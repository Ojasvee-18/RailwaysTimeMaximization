"""
Platform Assignment Optimizer
=============================
PuLP MILP: assigns each incoming train to one of P platforms such that
no two trains overlap on the same platform (with headway) and high-priority
trains are scheduled first.
"""

from datetime import datetime, timedelta, date
from typing import List, Dict, Optional
import pulp

from src.db import get_db
from src.models import TrainEvent


# NDLS has 16 platforms
NUM_PLATFORMS = 16
HEADWAY_MIN  = 5  # minimum gap between consecutive trains on same platform

# Train types with higher priority get lower numbers (= solved first)
PRIORITY = {
    "RAJ": 1, "VB": 1,       # Rajdhani, Vande Bharat — highest
    "SHT": 2, "DUR": 2,      # Shatabdi, Duronto
    "SF": 3, "EXP": 3,       # Superfast, Express
    "PASS": 5, "DMU": 5,     # Passenger, DMU — lowest
}


def _priority_weight(train_type: str) -> float:
    """Higher weight = more important in objective."""
    rank = PRIORITY.get((train_type or "").upper(), 4)
    return 6 - rank  # RAJ=5, SHT=4, ... PASS=1


def get_pending_trains(target_date: date = None) -> List[TrainEvent]:
    """Fetch trains that haven't departed yet for today."""
    if target_date is None:
        target_date = date.today()

    with get_db() as db:
        trains = (
            db.query(TrainEvent)
            .filter(
                TrainEvent.journey_date == target_date,
                TrainEvent.has_departed == False,
                TrainEvent.is_cancelled == False,
            )
            .order_by(TrainEvent.scheduled_arrival)
            .all()
        )
        # Detach from session for safe access outside context
        db.expunge_all()
        return trains


def _effective_arrival(t: TrainEvent) -> datetime:
    """Best estimate of when a train occupies the platform."""
    return t.expected_arrival or t.scheduled_arrival or datetime.now()


def _effective_departure(t: TrainEvent) -> datetime:
    """Best estimate of when a train frees the platform."""
    dep = t.expected_departure or t.scheduled_departure
    if dep:
        return dep
    # If no departure info, assume 10 min dwell
    arr = _effective_arrival(t)
    return arr + timedelta(minutes=10)


def optimize_platforms(trains: List[TrainEvent] = None) -> Dict[int, int]:
    """
    Run the MILP optimizer.

    Returns: dict mapping train_event.id → platform_number (1-indexed)
    """
    if trains is None:
        trains = get_pending_trains()

    if not trains:
        print("[Optimizer] No pending trains to assign.")
        return {}

    N = len(trains)
    P = NUM_PLATFORMS

    print(f"[Optimizer] Solving for {N} trains across {P} platforms...")

    # --- Build the model ---
    model = pulp.LpProblem("PlatformAssignment", pulp.LpMinimize)

    # Decision variables: x[i][p] = 1 if train i goes to platform p
    x = {}
    for i in range(N):
        for p in range(P):
            x[i, p] = pulp.LpVariable(f"x_{i}_{p}", cat="Binary")

    # Objective: minimize total weighted delay
    # + slight preference for keeping RailRadar's original platform assignment
    obj_terms = []
    for i, t in enumerate(trains):
        w = _priority_weight(t.train_type)
        delay = max(t.delay_arrival_min or 0, 0)
        for p in range(P):
            cost = w * delay
            # Small bonus (negative cost) if we match the actual platform
            if t.actual_platform and t.actual_platform.isdigit():
                actual_p = int(t.actual_platform) - 1
                if p == actual_p:
                    cost -= 0.5  # slight preference to keep original
            obj_terms.append(cost * x[i, p])

    model += pulp.lpSum(obj_terms)

    # Constraint 1: each train assigned to exactly one platform
    for i in range(N):
        model += pulp.lpSum(x[i, p] for p in range(P)) == 1

    # Constraint 2: no overlap on same platform
    # For each pair of trains on the same platform, their time windows must not overlap
    big_m = 24 * 60  # minutes in a day
    for p in range(P):
        for i in range(N):
            for j in range(i + 1, N):
                arr_i = _effective_arrival(trains[i])
                dep_i = _effective_departure(trains[i]) + timedelta(minutes=HEADWAY_MIN)
                arr_j = _effective_arrival(trains[j])
                dep_j = _effective_departure(trains[j]) + timedelta(minutes=HEADWAY_MIN)

                # Convert to minutes from midnight for comparison
                def to_min(dt: datetime) -> float:
                    return dt.hour * 60 + dt.minute + dt.second / 60

                a_start, a_end = to_min(arr_i), to_min(dep_i)
                b_start, b_end = to_min(arr_j), to_min(dep_j)

                # Check if windows could possibly overlap
                if a_end <= b_start or b_end <= a_start:
                    continue  # no possible overlap, skip constraint

                # Binary: y=1 means i comes before j
                y = pulp.LpVariable(f"y_{i}_{j}_{p}", cat="Binary")

                # If both on platform p, one must come before the other
                # i before j: dep_i + headway <= arr_j  OR  j before i
                model += (
                    b_start >= a_end - big_m * (1 - y) - big_m * (2 - x[i, p] - x[j, p])
                )
                model += (
                    a_start >= b_end - big_m * y - big_m * (2 - x[i, p] - x[j, p])
                )

    # --- Solve ---
    model.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=30))

    status = pulp.LpStatus[model.status]
    print(f"[Optimizer] Status: {status}")

    if status != "Optimal":
        print(f"[Optimizer] ⚠ Non-optimal solution: {status}")

    # --- Extract results ---
    assignments: Dict[int, int] = {}
    for i, t in enumerate(trains):
        for p in range(P):
            if pulp.value(x[i, p]) and pulp.value(x[i, p]) > 0.5:
                assignments[t.id] = p + 1  # 1-indexed platforms

    # --- Write back to DB ---
    with get_db() as db:
        for event_id, platform in assignments.items():
            event = db.query(TrainEvent).get(event_id)
            if event:
                event.optimized_platform = platform

    print(f"[Optimizer] Assigned {len(assignments)} trains to platforms.")
    return assignments


if __name__ == "__main__":
    result = optimize_platforms()
    for eid, plat in sorted(result.items(), key=lambda x: x[1]):
        print(f"  Event {eid} → Platform {plat}")
