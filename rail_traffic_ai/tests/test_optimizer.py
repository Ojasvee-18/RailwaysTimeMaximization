"""
Test: MILP Platform Optimizer with synthetic data.
"""
import os
import sys
from datetime import datetime, date, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import TrainEvent
from src.optimizer import optimize_platforms, NUM_PLATFORMS


def _make_train(i: int, arr_hour: int, arr_min: int, dur_min: int = 10, train_type: str = "EXP") -> TrainEvent:
    """Create a fake TrainEvent for testing."""
    t = TrainEvent()
    t.id = i
    t.train_number = str(12000 + i)
    t.train_name = f"Test Express {i}"
    t.train_type = train_type
    t.direction = "INBOUND"
    t.journey_date = date.today()
    t.scheduled_arrival = datetime.now().replace(hour=arr_hour, minute=arr_min, second=0)
    t.scheduled_departure = t.scheduled_arrival + timedelta(minutes=dur_min)
    t.expected_arrival = t.scheduled_arrival
    t.expected_departure = t.scheduled_departure
    t.delay_arrival_min = 0
    t.actual_platform = str((i % NUM_PLATFORMS) + 1)
    t.is_cancelled = False
    t.has_departed = False
    t.has_arrived = False
    return t


def test_no_overlaps():
    """10 trains arriving at similar times — all must get unique platform slots."""
    trains = [_make_train(i, 10, i * 5, dur_min=8) for i in range(10)]
    assignments = optimize_platforms(trains)

    assert len(assignments) == 10, f"Expected 10 assignments, got {len(assignments)}"

    # Check: no two trains on the same platform have overlapping times
    platform_trains = {}
    for eid, plat in assignments.items():
        assert 1 <= plat <= NUM_PLATFORMS, f"Platform {plat} out of range"
        t = next(tr for tr in trains if tr.id == eid)
        if plat not in platform_trains:
            platform_trains[plat] = []
        platform_trains[plat].append(t)

    for plat, pt_list in platform_trains.items():
        pt_list.sort(key=lambda x: x.scheduled_arrival)
        for i in range(len(pt_list) - 1):
            dep_i = pt_list[i].scheduled_departure + timedelta(minutes=5)
            arr_j = pt_list[i + 1].scheduled_arrival
            assert dep_i <= arr_j, (
                f"Overlap on platform {plat}: train {pt_list[i].train_number} "
                f"departs {dep_i}, train {pt_list[i+1].train_number} arrives {arr_j}"
            )

    print(f"  ✓ All 10 trains assigned without overlap.")


def test_all_assigned():
    """Even 16 simultaneous trains should all get platforms."""
    trains = [_make_train(i, 12, 0, dur_min=5) for i in range(16)]
    assignments = optimize_platforms(trains)
    assert len(assignments) == 16
    platforms_used = set(assignments.values())
    print(f"  ✓ {len(platforms_used)} platforms used for 16 simultaneous trains.")
