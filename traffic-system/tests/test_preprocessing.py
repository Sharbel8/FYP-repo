"""Tests for feature engineering and signal-state parsing."""

from __future__ import annotations

import pytest

from preprocessing import compute_features, congestion_from
from simulation.collector import classify_states


def test_free_flow_is_low() -> None:
    f = compute_features(vehicle_count=3, window_seconds=60, avg_queue=0.2, avg_waiting_time_s=1.0)
    assert f.congestion_label == "low"
    assert f.flow_rate_per_min == 3.0


def test_long_queue_is_high() -> None:
    f = compute_features(vehicle_count=12, avg_queue=15, avg_waiting_time_s=20, occupancy=0.35)
    assert f.congestion_label == "high"
    assert f.congestion_score == 1.0


def test_medium_band() -> None:
    score, label = congestion_from(avg_queue=4, avg_waiting_time_s=5, occupancy=0.05)
    assert 0.2 <= score < 0.5 and label == "medium"


def test_state_codes_and_time() -> None:
    f = compute_features(vehicle_count=1, current_state="green", hour_of_day=8, minute_of_day=505,
                         day_of_week=5, approach="E")
    assert f.current_state_code == 2.0
    assert f.minute_of_day == 505 and f.day_of_week == 5 and f.approach_code == 2.0


def test_rejects_bad_window() -> None:
    with pytest.raises(ValueError):
        compute_features(vehicle_count=1, window_seconds=0)


def test_classify_states() -> None:
    links = ["N"] * 4 + ["E"] * 4 + ["S"] * 4 + ["W"] * 4
    states = classify_states("GGGgrrrrGGGgrrrr", links, ["N", "S", "E", "W"])
    assert states == {"N": "GREEN", "S": "GREEN", "E": "RED", "W": "RED"}
    states = classify_states("rrrryyyyrrrryyyy", links, ["N", "S", "E", "W"])
    assert states["E"] == "YELLOW" and states["N"] == "RED"


def test_vehicle_class_mapping() -> None:
    from simulation.collector import vehicle_class

    assert vehicle_class("car") == "car"
    assert vehicle_class("truck_rain") == "truck"
    assert vehicle_class("ambulance") == "emergency"
