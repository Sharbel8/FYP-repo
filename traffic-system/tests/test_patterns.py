"""Tests for K-Means traffic pattern discovery."""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta

import pandas as pd
import pytest

from ml.patterns import PatternAnalysisError, _hour_ranges, build_slots, find_patterns, save_patterns


def _frame(days: int = 4) -> pd.DataFrame:
    """Synthetic road-minutes: quiet nights, normal days, jams at 8 AM and 5 PM."""
    rng = random.Random(1)
    rows = []
    start = datetime(2026, 1, 5)
    for minute in range(0, days * 1440, 5):
        t = start + timedelta(minutes=minute)
        night, rush = t.hour < 6 or t.hour >= 22, t.hour in (8, 17)
        for road in "NSEW":
            veh = rng.uniform(0, 2) if night else rng.uniform(10, 13) if rush else rng.uniform(5, 7)
            queue = rng.uniform(0, 0.3) if not rush else rng.uniform(10, 15)
            rows.append({"window_start": t.isoformat(), "approach": road, "vehicle_count": veh,
                         "avg_queue": queue, "avg_waiting_time_s": queue / 2,
                         "congestion_label": "high" if rush else "low"})
    return pd.DataFrame(rows)


def test_slots_are_15_minutes() -> None:
    slots = build_slots(_frame(1))
    assert len(slots) == 96
    assert (slots["slot"].diff().dropna() == pd.Timedelta(minutes=15)).all()


def test_finds_rush_hours_without_being_told_the_time() -> None:
    result, _, _ = find_patterns(build_slots(_frame()))
    assert result.k >= 3
    worst = result.clusters[-1]
    assert worst["congested_share"] > 0.9
    assert "08-09h" in worst["typical_hours"] and "17-18h" in worst["typical_hours"]
    assert result.clusters[0]["name"] == "Quiet"
    assert abs(sum(c["share_of_time"] for c in result.clusters) - 1) < 1e-3


def test_save_outputs(tmp_path) -> None:
    result, scaler, model = find_patterns(build_slots(_frame()))
    save_patterns(result, scaler, model, summary_path=tmp_path / "p.json", slots_path=tmp_path / "p.csv",
                  model_path=tmp_path / "m.joblib")
    summary = json.loads((tmp_path / "p.json").read_text())
    assert summary["chosen_k"] == result.k and len(summary["clusters"]) == result.k
    assert set(pd.read_csv(tmp_path / "p.csv")["pattern"]) == {c["name"] for c in result.clusters}


def test_hour_ranges_and_errors() -> None:
    assert _hour_ranges([7, 8, 16, 17, 18]) == "07-09h, 16-19h"
    assert _hour_ranges([]) == "-"
    with pytest.raises(PatternAnalysisError):
        build_slots(pd.DataFrame())
