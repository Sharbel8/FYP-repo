"""Feature engineering for one approach over one time window.

Every record in the dataset describes ONE road approach (N, S, E or W) during
ONE window (default 60 simulated seconds). All values are exact because they
come from the SUMO simulator (ground truth), not from a camera estimate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

STATE_CODES = {"RED": 0.0, "YELLOW": 1.0, "GREEN": 2.0}
APPROACH_CODES = {"N": 0.0, "S": 1.0, "E": 2.0, "W": 3.0}
CONGESTION_LABELS = ("low", "medium", "high")


@dataclass(frozen=True)
class TrafficFeatures:
    """Numeric features for one approach in one aggregation window."""

    vehicle_count: float          # vehicles that arrived on this approach in the window
    throughput: float             # vehicles that crossed the stop line in the window
    flow_rate_per_min: float      # arrivals scaled to vehicles per minute
    avg_queue: float              # average number of stopped vehicles
    max_queue: float              # largest queue seen in the window
    avg_waiting_time_s: float     # average waiting time of vehicles on the approach
    occupancy: float              # share of road length covered by vehicles (0..1)
    mean_speed: float             # m/s
    green_time_s: float           # seconds of green this approach received
    red_time_s: float             # seconds of red/yellow this approach received
    current_state_code: float     # light at window end: 0 red, 1 yellow, 2 green
    hour_of_day: float
    minute_of_day: float          # 0..1439, finer time of day for the ML models
    day_of_week: float            # 0 = Monday
    approach_code: float
    congestion_score: float       # 0..1
    congestion_label: str         # low / medium / high

    def to_dict(self) -> dict[str, Any]:
        """Convert to a MongoDB-friendly dictionary."""
        return asdict(self)


def congestion_from(
    *,
    avg_queue: float,
    avg_waiting_time_s: float,
    occupancy: float,
    queue_capacity: float = 10.0,
    wait_capacity_seconds: float = 15.0,
    congestion_low: float = 0.20,
    congestion_high: float = 0.50,
) -> tuple[float, str]:
    """
    Score congestion from 0 (free) to 1 (jammed) and give it a label.

    score = 0.4 x queue pressure + 0.4 x waiting pressure + 0.2 x occupancy
    """
    queue_pressure = min(1.0, max(0.0, avg_queue) / queue_capacity)
    wait_pressure = min(1.0, max(0.0, avg_waiting_time_s) / wait_capacity_seconds)
    occ = min(1.0, max(0.0, occupancy) / 0.3)  # 30% of the road covered = jammed
    score = round(min(1.0, 0.4 * queue_pressure + 0.4 * wait_pressure + 0.2 * occ), 3)
    if score < congestion_low:
        label = "low"
    elif score < congestion_high:
        label = "medium"
    else:
        label = "high"
    return score, label


def compute_features(
    *,
    vehicle_count: float,
    throughput: float = 0.0,
    window_seconds: float = 60.0,
    avg_queue: float = 0.0,
    max_queue: float = 0.0,
    avg_waiting_time_s: float = 0.0,
    occupancy: float = 0.0,
    mean_speed: float = 0.0,
    green_time_s: float = 0.0,
    red_time_s: float = 0.0,
    current_state: str = "RED",
    hour_of_day: int = 0,
    minute_of_day: int | None = None,
    day_of_week: int = 0,
    approach: str = "N",
    queue_capacity: float = 10.0,
    wait_capacity_seconds: float = 15.0,
) -> TrafficFeatures:
    """Build the feature record for one approach-window."""
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    vehicles = max(0.0, float(vehicle_count))
    score, label = congestion_from(
        avg_queue=avg_queue,
        avg_waiting_time_s=avg_waiting_time_s,
        occupancy=occupancy,
        queue_capacity=queue_capacity,
        wait_capacity_seconds=wait_capacity_seconds,
    )
    return TrafficFeatures(
        vehicle_count=vehicles,
        throughput=max(0.0, float(throughput)),
        flow_rate_per_min=round(vehicles * 60.0 / window_seconds, 3),
        avg_queue=round(max(0.0, avg_queue), 3),
        max_queue=float(max(0.0, max_queue)),
        avg_waiting_time_s=round(max(0.0, avg_waiting_time_s), 3),
        occupancy=round(min(1.0, max(0.0, occupancy)), 4),
        mean_speed=round(max(0.0, mean_speed), 3),
        green_time_s=float(max(0.0, green_time_s)),
        red_time_s=float(max(0.0, red_time_s)),
        current_state_code=STATE_CODES.get((current_state or "RED").upper(), 0.0),
        hour_of_day=float(hour_of_day),
        minute_of_day=float(hour_of_day * 60 if minute_of_day is None else minute_of_day),
        day_of_week=float(day_of_week),
        approach_code=APPROACH_CODES.get(approach, 0.0),
        congestion_score=score,
        congestion_label=label,
    )
