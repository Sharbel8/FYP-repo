"""Tests for dataset building, model training and live prediction."""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta

import pytest

from ml import FEATURE_COLUMNS, ModelTrainingError, TrafficModelTrainer, TrafficPredictor, records_to_frame
from ml.dataset import build_model_frame
from preprocessing import compute_features


def _rows(days: int = 6) -> list[dict]:
    """Synthetic data: queues build up at 8-9 AM, quiet otherwise."""
    rng = random.Random(0)
    start = datetime(2026, 1, 5)
    rows = []
    for minute in range(0, days * 1440, 10):
        t = start + timedelta(minutes=minute)
        rush = 8 <= t.hour < 10
        for approach in "NSEW":
            veh = rng.randint(8, 14) if rush else rng.randint(0, 5)
            queue = rng.uniform(4, 16) if rush else rng.uniform(0, 2)
            f = compute_features(vehicle_count=veh, avg_queue=queue, avg_waiting_time_s=queue,
                                 hour_of_day=t.hour, minute_of_day=t.hour * 60 + t.minute,
                                 day_of_week=t.weekday(), approach=approach)
            rows.append({"window_end": t.isoformat(), "approach": approach, "run_id": "test", **f.to_dict()})
    return rows


def test_model_frame_has_lags_and_targets() -> None:
    df = build_model_frame(records_to_frame(_rows(1)))
    assert set(FEATURE_COLUMNS) <= set(df.columns)
    assert df["vehicle_count_lag1"].notna().all()
    first = df[df["approach"] == "N"].iloc[0]
    second = df[df["approach"] == "N"].iloc[1]
    assert first["next_vehicle_count"] == second["vehicle_count"]


def test_train_and_predict_live(tmp_path) -> None:
    paths = {"congestion_model_path": tmp_path / "c.joblib", "demand_model_path": tmp_path / "d.joblib",
             "metrics_path": tmp_path / "m.json"}
    result = TrafficModelTrainer().train(records_to_frame(_rows()), **paths)
    metrics = json.loads(paths["metrics_path"].read_text())
    assert result.test_rows > 0 and metrics["test_days"] == ["2026-01-09"]
    assert metrics["congestion"]["accuracy"] > 0.8
    predictor = TrafficPredictor(paths["congestion_model_path"], paths["demand_model_path"])
    out = None
    for row in _rows(1)[:12]:
        if row["approach"] == "N":
            out = predictor.observe("N", row)
    assert out is not None
    label, probability, arrivals = out
    assert label in {"low", "medium", "high"} and 0 <= probability <= 1 and arrivals >= 0
    assert predictor.predicted_label("N") == label
    assert predictor.predicted_arrivals("W") == 0.0


def test_training_rejects_tiny_data(tmp_path) -> None:
    with pytest.raises(ModelTrainingError):
        TrafficModelTrainer().train(records_to_frame(_rows(1)[:40]), congestion_model_path=tmp_path / "c",
                                    demand_model_path=tmp_path / "d")


def test_mongo_documents_are_accepted() -> None:
    docs = [{"window_end": datetime(2026, 1, 5, 0, i), "lane_id": "N", "run_id": "r",
             "features": compute_features(vehicle_count=i).to_dict()} for i in range(5)]
    frame = records_to_frame(docs)
    assert list(frame["approach"].unique()) == ["N"] and len(frame) == 5
