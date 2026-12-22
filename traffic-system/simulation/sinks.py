"""Where simulation records go: MongoDB (live dashboard) and/or a CSV dataset."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from simulation.collector import WindowRecord
from utils import get_logger

logger = get_logger("simulation.sinks")


class CsvSink:
    """Appends one row per approach-window to a CSV file (the ML dataset)."""

    def __init__(self, path: str | Path, *, run_id: str, controller: str, append: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id, self.controller = run_id, controller
        self._mode = "a" if append and self.path.exists() else "w"
        self._writer: csv.DictWriter | None = None
        self._handle = None
        self.rows = 0

    def write(self, records: list[WindowRecord], heartbeat: dict[str, Any] | None = None) -> None:  # noqa: ARG002
        for record in records:
            row = record.as_row(run_id=self.run_id, controller=self.controller)
            if self._writer is None:
                self._handle = self.path.open(self._mode, newline="", encoding="utf-8")
                self._writer = csv.DictWriter(self._handle, fieldnames=list(row))
                if self._mode == "w":
                    self._writer.writeheader()
            self._writer.writerow(row)
            self.rows += 1

    def close(self) -> None:
        if self._handle:
            self._handle.close()
        logger.info("CSV dataset %s: %s rows written", self.path, self.rows)


class MongoSink:
    """Writes detections, signal states, aggregates and a heartbeat to MongoDB."""

    def __init__(self, repos: dict[str, Any], *, run_id: str, controller: str) -> None:
        self.repos = repos
        self.run_id, self.controller = run_id, controller
        self.rows = 0

    def write(self, records: list[WindowRecord], heartbeat: dict[str, Any] | None = None) -> None:
        tags = {"run_id": self.run_id, "controller": self.controller}
        for record in records:
            f = record.features
            self.repos["detections"].insert_counts(
                timestamp=record.window_end,
                counts=record.counts,
                lane_id=record.approach,
                source="sumo",
                extra={**tags, "sim_time": record.sim_time},
            )
            self.repos["signal_states"].insert_state(
                state=record.state,
                elapsed_s=f.green_time_s if record.state == "GREEN" else f.red_time_s,
                durations={"GREEN": f.green_time_s, "RED": f.red_time_s},
                timestamp=record.window_end,
                source="sumo",
                lane_id=record.approach,
                extra={**tags, "phase": record.phase},
            )
            self.repos["aggregates"].insert_aggregate(
                window_start=record.window_start,
                window_end=record.window_end,
                features=f.to_dict(),
                lane_id=record.approach,
                extra={**tags, "counts": record.counts, "source": "sumo"},
            )
            self.rows += 1
        if heartbeat is not None:
            self.repos["system_health"].upsert_heartbeat(
                component="sumo_simulation", status="ok", metrics=heartbeat
            )

    def write_predictions(
        self,
        records: list[WindowRecord],
        predictions: dict[str, tuple[str, float, float]],
        model_version: str,
    ) -> None:
        """Store the forecast for the NEXT window of each approach."""
        for record in records:
            if record.approach not in predictions:
                continue
            label, probability, arrivals = predictions[record.approach]
            self.repos["predictions"].insert_prediction(
                label=label,
                probability=probability,
                model_version=model_version,
                features_ref={"window_end": record.window_end, "lane_id": record.approach},
                timestamp=record.window_end,
                extra={"lane_id": record.approach, "predicted_vehicle_count": round(arrivals, 2),
                       "run_id": self.run_id, "controller": self.controller},
            )

    def close(self) -> None:
        logger.info("MongoDB: %s approach-windows stored for run %s", self.rows, self.run_id)
