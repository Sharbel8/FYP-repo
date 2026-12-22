"""Read-only data access for the Streamlit dashboard (MongoDB, with CSV fallback)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from database import AggregateRepository, PredictionRepository, SimulationRunRepository, SystemHealthRepository

APPROACHES = ("N", "S", "E", "W")


class DashboardDataService:
    """Turns MongoDB documents into small pandas tables for charts."""

    def __init__(
        self,
        aggregates: AggregateRepository,
        predictions: PredictionRepository,
        runs: SimulationRunRepository,
        health: SystemHealthRepository,
    ) -> None:
        self.aggregates, self.predictions = aggregates, predictions
        self.runs, self.health = runs, health

    # ----------------------------------------------------------------- runs
    def run_ids(self) -> list[str]:
        """All runs that stored data, newest first."""
        # Older records (before the SUMO version) have no run_id: skip them.
        ids = [r for r in self.aggregates.collection.distinct("run_id") if isinstance(r, str) and r]
        latest = {}
        for run_id in ids:
            doc = self.aggregates.find_many({"run_id": run_id}, limit=1, sort=[("created_at", -1)])
            latest[run_id] = doc[0]["created_at"] if doc else None
        return sorted(ids, key=lambda r: latest[r] or 0, reverse=True)

    def heartbeat(self) -> dict[str, Any] | None:
        return self.health.find_one({"component": "sumo_simulation"})

    # --------------------------------------------------------------- frames
    def run_frame(self, run_id: str, *, limit: int = 0) -> pd.DataFrame:
        """All approach-windows of one run, oldest first, one row each."""
        docs = self.aggregates.find_many({"run_id": run_id}, limit=limit, sort=[("window_end", -1)])
        rows = [{"window_end": d["window_end"], "approach": d.get("lane_id"), **d.get("features", {}),
                 **{f"count_{k}": v for k, v in (d.get("counts") or {}).items()}} for d in docs]
        frame = pd.DataFrame(rows)
        if not frame.empty:
            frame = frame.sort_values("window_end").reset_index(drop=True)
        return frame

    def latest_by_approach(self, run_id: str) -> pd.DataFrame:
        """Newest window for each approach."""
        frame = self.run_frame(run_id, limit=len(APPROACHES) * 2)
        if frame.empty:
            return frame
        return frame.sort_values("window_end").groupby("approach").tail(1).set_index("approach")

    def latest_predictions(self, run_id: str) -> dict[str, dict[str, Any]]:
        """Newest forecast per approach for a run."""
        result: dict[str, dict[str, Any]] = {}
        for doc in self.predictions.find_many({"run_id": run_id}, limit=20, sort=[("timestamp", -1)]):
            result.setdefault(doc.get("lane_id"), doc)
        return result

    def comparison(self) -> pd.DataFrame:
        """Run summaries stored by scripts/compare_controllers.py."""
        docs = self.runs.find_many({"purpose": "comparison"}, limit=200, sort=[("updated_at", -1)])
        frame = pd.DataFrame(docs).drop(columns=["_id"], errors="ignore")
        return frame


# ------------------------------------------------------------------ helpers
def hourly_pattern(frame: pd.DataFrame) -> pd.DataFrame:
    """Average vehicles per minute, by hour and approach."""
    if frame.empty:
        return frame
    return (frame.groupby(["hour_of_day", "approach"])["vehicle_count"].mean()
            .reset_index(name="vehicles_per_min"))


def congestion_heatmap(frame: pd.DataFrame) -> pd.DataFrame:
    """Share of 'high' + 'medium' windows by weekday x hour."""
    if frame.empty:
        return frame
    tmp = frame.assign(congested=frame["congestion_label"].isin(["medium", "high"]).astype(float))
    table = tmp.pivot_table(index="day_of_week", columns="hour_of_day", values="congested", aggfunc="mean")
    table.index = [("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")[int(i)] for i in table.index]
    return table


def load_metrics(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_csv(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()
