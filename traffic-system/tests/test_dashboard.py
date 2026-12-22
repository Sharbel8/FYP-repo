"""Tests for the dashboard's read-only data adapter."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from mongomock import MongoClient as MockMongoClient

from dashboard import DashboardDataService
from dashboard.data import congestion_heatmap, hourly_pattern
from database import (AggregateRepository, PredictionRepository, SimulationRunRepository,
                      SystemHealthRepository)
from preprocessing import compute_features


def test_dashboard_service() -> None:
    db = MockMongoClient()["traffic_test"]
    aggregates, predictions = AggregateRepository(db), PredictionRepository(db)
    runs, health = SimulationRunRepository(db), SystemHealthRepository(db)
    start = datetime(2026, 1, 5, 7, tzinfo=timezone.utc)
    for i in range(3):
        for approach in "NSEW":
            f = compute_features(vehicle_count=i + 1, hour_of_day=7, approach=approach)
            aggregates.insert_aggregate(window_start=start + timedelta(minutes=i),
                                        window_end=start + timedelta(minutes=i + 1), features=f.to_dict(),
                                        lane_id=approach, extra={"run_id": "live_x", "counts": {"car": i + 1}})
    predictions.insert_prediction(label="high", probability=0.7, model_version="t",
                                  extra={"run_id": "live_x", "lane_id": "N", "predicted_vehicle_count": 9})
    runs.upsert_run(run_id="c1", summary={"purpose": "comparison", "controller": "fixed", "scenario": "s"})
    health.upsert_heartbeat(component="sumo_simulation", status="ok", metrics={"run_id": "live_x"})

    # an old record from the hardware version, without a run_id, must be ignored
    aggregates.insert_aggregate(window_start=start, window_end=start, features={}, lane_id="north")
    service = DashboardDataService(aggregates, predictions, runs, health)
    assert service.run_ids() == ["live_x"]
    latest = service.latest_by_approach("live_x")
    assert set(latest.index) == set("NSEW") and latest.loc["N", "vehicle_count"] == 3
    assert service.latest_predictions("live_x")["N"]["label"] == "high"
    assert len(service.comparison()) == 1
    assert service.heartbeat()["metrics"]["run_id"] == "live_x"

    frame = service.run_frame("live_x")
    assert len(frame) == 12 and frame["count_car"].sum() == 4 * (1 + 2 + 3)
    assert set(hourly_pattern(frame)["approach"]) == set("NSEW")
    assert congestion_heatmap(frame).index.tolist() == ["Mon"]
