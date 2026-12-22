"""Turn simulation records into model-ready tables.

Two things are learned from the same table:
- congestion model: will THIS approach be low / medium / high congested in the
  NEXT window?   (classification)
- demand model:     how many vehicles will arrive on THIS approach in the NEXT
  window?        (regression, used by the ML traffic-light controller)

"Lag" features give the model a short memory: what happened 1 and 2 windows ago.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any, Iterable

import pandas as pd

BASE_COLUMNS: tuple[str, ...] = (
    "vehicle_count", "throughput", "avg_queue", "max_queue", "avg_waiting_time_s",
    "occupancy", "mean_speed", "green_time_s", "red_time_s", "current_state_code",
    "congestion_score", "approach_code", "day_of_week",
)
LAG_COLUMNS: tuple[str, ...] = ("vehicle_count", "avg_queue", "congestion_score")
FEATURE_COLUMNS: tuple[str, ...] = (
    *BASE_COLUMNS,
    "time_sin", "time_cos", "is_weekend",
    *(f"{c}_lag1" for c in LAG_COLUMNS),
    *(f"{c}_lag2" for c in LAG_COLUMNS),
    "vehicle_count_avg5",
)


def _time_columns(minute_of_day: float, day_of_week: float) -> dict[str, float]:
    angle = 2 * math.pi * (float(minute_of_day) % 1440) / 1440
    return {
        "time_sin": math.sin(angle),
        "time_cos": math.cos(angle),
        "is_weekend": 1.0 if float(day_of_week) >= 5 else 0.0,
    }


def records_to_frame(rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Accept CSV rows or MongoDB aggregate documents and return one flat frame."""
    flat = []
    for row in rows:
        if isinstance(row.get("features"), dict):  # MongoDB aggregate document
            item = {**row["features"], "window_end": row.get("window_end"),
                    "approach": row.get("lane_id"), "run_id": row.get("run_id", "mongo")}
        else:
            item = dict(row)
        flat.append(item)
    frame = pd.DataFrame(flat)
    if frame.empty:
        return frame
    frame["window_end"] = pd.to_datetime(frame["window_end"], utc=True, format="mixed")
    if "run_id" not in frame:
        frame["run_id"] = "run"
    if "minute_of_day" not in frame:
        frame["minute_of_day"] = frame["hour_of_day"] * 60
    return frame


def build_model_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Add time, lag and target columns. One row = one approach-window."""
    df = frame.sort_values(["run_id", "approach", "window_end"], kind="stable").copy()
    times = [_time_columns(m, d) for m, d in zip(df["minute_of_day"], df["day_of_week"])]
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(times)], axis=1)
    group = df.groupby(["run_id", "approach"], sort=False)
    for col in LAG_COLUMNS:
        df[f"{col}_lag1"] = group[col].shift(1)
        df[f"{col}_lag2"] = group[col].shift(2)
    df["vehicle_count_avg5"] = group["vehicle_count"].transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )
    df["next_congestion_label"] = group["congestion_label"].shift(-1)
    df["next_vehicle_count"] = group["vehicle_count"].shift(-1)
    df = df.dropna(subset=[f"{c}_lag2" for c in LAG_COLUMNS])
    return df.reset_index(drop=True)


class LiveFeatureBuffer:
    """Keeps the last few windows per approach so live predictions get lag features."""

    def __init__(self) -> None:
        self._history: dict[str, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=5))

    def push(self, approach: str, features: dict[str, Any]) -> dict[str, float] | None:
        """Add the newest window; return a model row once 3 windows are known."""
        history = self._history[approach]
        history.append(dict(features))
        if len(history) < 3:
            return None
        now, lag1, lag2 = history[-1], history[-2], history[-3]
        row = {c: float(now[c]) for c in BASE_COLUMNS}
        row.update(_time_columns(now.get("minute_of_day", now["hour_of_day"] * 60), now["day_of_week"]))
        for c in LAG_COLUMNS:
            row[f"{c}_lag1"] = float(lag1[c])
            row[f"{c}_lag2"] = float(lag2[c])
        row["vehicle_count_avg5"] = sum(float(h["vehicle_count"]) for h in history) / len(history)
        return row
