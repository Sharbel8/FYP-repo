"""MongoDB collection name constants."""

from __future__ import annotations

DETECTIONS = "detections"
SIGNAL_STATES = "signal_states"
AGGREGATES = "aggregates"
PREDICTIONS = "predictions"
SYSTEM_HEALTH = "system_health"
SIMULATION_RUNS = "simulation_runs"

ALL_COLLECTIONS: tuple[str, ...] = (
    DETECTIONS,
    SIGNAL_STATES,
    AGGREGATES,
    PREDICTIONS,
    SYSTEM_HEALTH,
    SIMULATION_RUNS,
)
