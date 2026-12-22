"""Collect exact traffic measurements from SUMO every simulation step.

This module replaces the old camera + YOLO + tracking + Arduino chain:
- vehicle counts per class   (was: YOLO detections + line-crossing counter)
- queue length, waiting time (was: estimated "waiting_time_proxy")
- signal state and green/red time per approach (was: Arduino LDR timings)

Every ``window_seconds`` it emits one :class:`WindowRecord` per approach.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from preprocessing import TrafficFeatures, compute_features

# traci constants (numeric ids are stable across SUMO versions)
try:  # pragma: no cover - import guarded so unit tests run without SUMO
    import traci.constants as tc
except Exception:  # noqa: BLE001
    tc = None


VEHICLE_CLASSES = ("car", "truck", "bus", "motorcycle", "emergency")


def vehicle_class(type_id: str) -> str:
    """SUMO vehicle type id -> counting class (rain types and ambulances mapped)."""
    base = type_id.replace("_rain", "")
    return "emergency" if base == "ambulance" else base


@dataclass
class ApproachLive:
    """What an approach looks like right now (used by the controllers)."""

    vehicles: int = 0
    halting: int = 0
    waiting_total_s: float = 0.0
    state: str = "RED"
    emergency: tuple[str, ...] = ()      # ambulances currently approaching on this road


@dataclass
class _Accumulator:
    arrivals: Counter = field(default_factory=Counter)
    throughput: int = 0
    halting_sum: float = 0.0
    halting_max: int = 0
    waiting_sum: float = 0.0
    vehicle_steps: int = 0
    occupancy_sum: float = 0.0
    speed_weighted: float = 0.0
    green_s: float = 0.0
    red_s: float = 0.0
    steps: int = 0


@dataclass(frozen=True)
class WindowRecord:
    """One approach over one window: raw counts + engineered features."""

    approach: str
    window_start: datetime
    window_end: datetime
    sim_time: float
    counts: dict[str, int]
    state: str
    phase: int
    features: TrafficFeatures

    def as_row(self, **extra: Any) -> dict[str, Any]:
        """Flat dictionary for CSV export."""
        row: dict[str, Any] = {
            "window_start": self.window_start.isoformat(),
            "window_end": self.window_end.isoformat(),
            "sim_time": self.sim_time,
            "approach": self.approach,
            "phase": self.phase,
            "signal_state": self.state,
        }
        for cls in VEHICLE_CLASSES:
            row[f"count_{cls}"] = int(self.counts.get(cls, 0))
        row.update(self.features.to_dict())
        row.update(extra)
        return row


def classify_states(
    tls_state: str, link_approach: list[str | None], approaches: list[str]
) -> dict[str, str]:
    """Turn a SUMO signal string like ``GGGgrrrr...`` into RED/YELLOW/GREEN per approach."""
    result = {a: "RED" for a in approaches}
    for index, char in enumerate(tls_state):
        approach = link_approach[index] if index < len(link_approach) else None
        if approach is None:
            continue
        if char in "Gg":
            result[approach] = "GREEN"
        elif char in "yY" and result[approach] != "GREEN":
            result[approach] = "YELLOW"
    return result


class SumoCollector:
    """Reads SUMO through TraCI subscriptions and builds window records."""

    def __init__(
        self,
        conn: Any,
        *,
        tls_id: str,
        approaches: dict[str, str],
        window_seconds: int = 60,
        start_time: datetime,
        queue_capacity: float = 10.0,
        wait_capacity_seconds: float = 15.0,
    ) -> None:
        self.conn = conn
        self.tls_id = tls_id
        self.approaches = dict(approaches)          # name -> edge id
        self.edge_to_approach = {edge: name for name, edge in approaches.items()}
        self.window_seconds = window_seconds
        self.start_time = start_time
        self.queue_capacity = queue_capacity
        self.wait_capacity_seconds = wait_capacity_seconds

        self.live: dict[str, ApproachLive] = {a: ApproachLive() for a in approaches}
        self._acc: dict[str, _Accumulator] = {a: _Accumulator() for a in approaches}
        self._prev_ids: dict[str, set[str]] = {a: set() for a in approaches}
        self._classes: dict[str, str] = {}   # vehicle id -> class, while on an approach
        self._window_start_sim = 0.0
        self.phase = 0
        self.last_records: dict[str, WindowRecord] = {}
        self._link_approach = self._map_links()
        self._subscribe()

    # ------------------------------------------------------------------ setup
    def _map_links(self) -> list[str | None]:
        mapping: list[str | None] = []
        for link_group in self.conn.trafficlight.getControlledLinks(self.tls_id):
            approach = None
            if link_group:
                in_lane = link_group[0][0]
                edge = in_lane.rsplit("_", 1)[0]
                approach = self.edge_to_approach.get(edge)
            mapping.append(approach)
        return mapping

    def _subscribe(self) -> None:
        variables = [
            tc.LAST_STEP_VEHICLE_ID_LIST,
            tc.LAST_STEP_VEHICLE_HALTING_NUMBER,
            tc.VAR_WAITING_TIME,
            tc.LAST_STEP_OCCUPANCY,
            tc.LAST_STEP_MEAN_SPEED,
        ]
        for edge in self.approaches.values():
            self.conn.edge.subscribe(edge, variables)
        self.conn.trafficlight.subscribe(
            self.tls_id, [tc.TL_RED_YELLOW_GREEN_STATE, tc.TL_CURRENT_PHASE]
        )

    # ------------------------------------------------------------------- step
    def step(self, sim_time: float, step_length: float = 1.0) -> list[WindowRecord]:
        """Read one simulation step. Returns records when a window closes."""
        tl = self.conn.trafficlight.getSubscriptionResults(self.tls_id)
        tls_state = tl[tc.TL_RED_YELLOW_GREEN_STATE]
        self.phase = int(tl[tc.TL_CURRENT_PHASE])
        states = classify_states(tls_state, self._link_approach, list(self.approaches))

        for approach, edge in self.approaches.items():
            data = self.conn.edge.getSubscriptionResults(edge)
            ids = set(data[tc.LAST_STEP_VEHICLE_ID_LIST])
            acc = self._acc[approach]
            new_ids = ids - self._prev_ids[approach]
            for vid in new_ids:
                cls = vehicle_class(self.conn.vehicle.getTypeID(vid))
                self._classes[vid] = cls
                acc.arrivals[cls] += 1
            left = self._prev_ids[approach] - ids
            acc.throughput += len(left)
            for vid in left:
                self._classes.pop(vid, None)
            self._prev_ids[approach] = ids
            emergency = tuple(v for v in ids if self._classes.get(v) == "emergency")

            halting = int(data[tc.LAST_STEP_VEHICLE_HALTING_NUMBER])
            waiting = float(data[tc.VAR_WAITING_TIME])
            acc.halting_sum += halting
            acc.halting_max = max(acc.halting_max, halting)
            acc.waiting_sum += waiting
            acc.vehicle_steps += len(ids)
            acc.occupancy_sum += float(data[tc.LAST_STEP_OCCUPANCY])  # already a 0..1 share
            if ids:
                acc.speed_weighted += float(data[tc.LAST_STEP_MEAN_SPEED]) * len(ids)
            if states[approach] == "GREEN":
                acc.green_s += step_length
            else:
                acc.red_s += step_length
            acc.steps += 1

            self.live[approach] = ApproachLive(
                vehicles=len(ids), halting=halting, waiting_total_s=waiting, state=states[approach],
                emergency=emergency,
            )

        if sim_time + step_length - self._window_start_sim >= self.window_seconds - 1e-9:
            return self._close_window(sim_time + step_length, states)
        return []

    def _close_window(self, window_end_sim: float, states: dict[str, str]) -> list[WindowRecord]:
        start_dt = self.start_time + timedelta(seconds=self._window_start_sim)
        end_dt = self.start_time + timedelta(seconds=window_end_sim)
        records: list[WindowRecord] = []
        for approach in self.approaches:
            acc = self._acc[approach]
            steps = max(1, acc.steps)
            features = compute_features(
                vehicle_count=sum(acc.arrivals.values()),
                throughput=acc.throughput,
                window_seconds=float(self.window_seconds),
                avg_queue=acc.halting_sum / steps,
                max_queue=acc.halting_max,
                avg_waiting_time_s=acc.waiting_sum / max(1, acc.vehicle_steps),
                occupancy=acc.occupancy_sum / steps,
                mean_speed=acc.speed_weighted / max(1, acc.vehicle_steps),
                green_time_s=acc.green_s,
                red_time_s=acc.red_s,
                current_state=states[approach],
                hour_of_day=start_dt.hour,
                minute_of_day=start_dt.hour * 60 + start_dt.minute,
                day_of_week=start_dt.weekday(),
                approach=approach,
                queue_capacity=self.queue_capacity,
                wait_capacity_seconds=self.wait_capacity_seconds,
            )
            record = WindowRecord(
                approach=approach,
                window_start=start_dt,
                window_end=end_dt,
                sim_time=window_end_sim,
                counts=dict(acc.arrivals),
                state=states[approach],
                phase=self.phase,
                features=features,
            )
            records.append(record)
            self.last_records[approach] = record
            self._acc[approach] = _Accumulator()
        self._window_start_sim = window_end_sim
        return records
