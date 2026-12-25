"""Run one SUMO simulation: start SUMO, apply a controller, collect data, summarise."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Callable

from config import Settings
from simulation.collector import SumoCollector, WindowRecord
from simulation.controllers import (
    ActuatedController,
    AdaptiveController,
    EmergencyPriority,
    AdaptiveParams,
    Controller,
    FixedTimeController,
    MLController,
)
from utils import get_logger

logger = get_logger("simulation.runner")


@dataclass
class RunOptions:
    """Everything needed for one run."""

    route_file: Path
    controller: str = "fixed"
    end_seconds: int = 3600
    start_time: datetime = field(default_factory=lambda: datetime(2026, 1, 5))
    run_id: str = "run"
    gui: bool = False
    gui_delay_ms: int = 0
    seed: int = 42
    sinks: list[Any] = field(default_factory=list)
    on_window: Callable[[list[WindowRecord]], None] | None = None
    # ml.inference.TrafficPredictor (needed for the "ml" controller; optional otherwise)
    predictor: Any = None
    # Ambulance priority. None = default: on for smart lights (adaptive, ml), off for fixed/actuated
    emergency_priority: bool | None = None


def sumo_binary(gui: bool) -> str:
    """Find the SUMO executable (uses SUMO_HOME, like the Windows installer sets)."""
    import sumolib

    return sumolib.checkBinary("sumo-gui" if gui else "sumo")


def build_controller(conn: Any, settings: Settings, options: RunOptions) -> Controller:
    base = _build_base_controller(conn, settings, options)
    priority = options.emergency_priority
    if priority is None:
        priority = settings.controller.emergency_priority and options.controller in ("adaptive", "ml")
    return EmergencyPriority(base, settings.simulation.green_phases) if priority else base


def _build_base_controller(conn: Any, settings: Settings, options: RunOptions) -> Controller:
    sim, ctrl = settings.simulation, settings.controller
    params = AdaptiveParams(
        min_green=ctrl.min_green_seconds,
        max_green=ctrl.max_green_seconds,
        queue_margin=ctrl.queue_switch_margin,
        queue_ratio=ctrl.queue_switch_ratio,
    )
    name = options.controller
    if name == "fixed":
        return FixedTimeController(conn, sim.tls_id)
    if name == "actuated":
        return ActuatedController(conn, sim.tls_id)
    if name == "adaptive":
        return AdaptiveController(conn, sim.tls_id, sim.green_phases, params)
    if name == "ml":
        if options.predictor is None:
            raise ValueError("The ml controller needs trained models. Run scripts/train_models.py first.")
        return MLController(
            conn,
            sim.tls_id,
            sim.green_phases,
            predictor=options.predictor,
            window_seconds=settings.aggregation.window_seconds,
            params=params,
        )
    raise ValueError(f"Unknown controller '{name}'")


def _stats(prefix: str, rows: list[tuple[float, float, float]]) -> dict[str, float]:
    if not rows:
        return {f"{prefix}vehicles_completed": 0}
    waits = sorted(r[0] for r in rows)
    return {
        f"{prefix}vehicles_completed": len(rows),
        f"{prefix}avg_waiting_time_s": round(mean(waits), 2),
        f"{prefix}avg_time_loss_s": round(mean(r[1] for r in rows), 2),
        f"{prefix}avg_travel_time_s": round(mean(r[2] for r in rows), 2),
        f"{prefix}p95_waiting_time_s": round(waits[int(0.95 * (len(waits) - 1))], 2),
    }


def summarise_tripinfo(path: Path) -> dict[str, float]:
    """
    Trip statistics for every vehicle that finished its trip.

    Ambulances are reported separately (``emergency_*``); the crashed car of an
    accident scenario is left out (it parks on purpose).
    """
    normal, emergency = [], []
    for _, elem in ET.iterparse(path, events=("end",)):
        if elem.tag == "tripinfo":
            vid = elem.get("id", "")
            row = (float(elem.get("waitingTime", 0)), float(elem.get("timeLoss", 0)),
                   float(elem.get("duration", 0)))
            if vid.startswith("ambulance"):
                emergency.append(row)
            elif not vid.startswith("accident"):
                normal.append(row)
            elem.clear()
    summary = _stats("", normal)
    if emergency:
        e = _stats("emergency_", emergency)
        summary.update({k: v for k, v in e.items() if "p95" not in k})
    return summary


def run_simulation(settings: Settings, options: RunOptions) -> dict[str, Any]:
    """Run SUMO to ``end_seconds`` and return a summary dictionary."""
    import traci

    sim = settings.simulation
    out_dir = sim.path(sim.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tripinfo = out_dir / f"{options.run_id}_tripinfo.xml"

    cmd = [
        sumo_binary(options.gui),
        "-n", str(sim.path(sim.network_file)),
        "-r", str(options.route_file),
        "-a", ",".join(str(sim.path(f)) for f in sim.additional_files),
        "--step-length", str(sim.step_length),
        "--seed", str(options.seed),
        "--end", str(options.end_seconds),
        "--tripinfo-output", str(tripinfo),
        "--time-to-teleport", "300",
        "--no-step-log", "true",
        "--no-warnings", "true",
        "--duration-log.disable", "true",
    ]
    if options.gui:
        cmd += ["--start", "--quit-on-end", "--delay", str(options.gui_delay_ms)]

    label = f"{options.run_id}-{time.time_ns()}"
    traci.start(cmd, label=label)
    conn = traci.getConnection(label)
    records_seen: list[WindowRecord] = []
    started = time.perf_counter()
    try:
        collector = SumoCollector(
            conn,
            tls_id=sim.tls_id,
            approaches=sim.approaches,
            window_seconds=settings.aggregation.window_seconds,
            start_time=options.start_time,
            queue_capacity=settings.aggregation.queue_capacity,
            wait_capacity_seconds=settings.aggregation.wait_capacity_seconds,
        )
        controller = build_controller(conn, settings, options)
        controller.setup()
        logger.info(
            "Run %s: controller=%s, %s simulated seconds, routes=%s",
            options.run_id, controller.name, options.end_seconds, options.route_file.name,
        )

        sim_time = 0.0
        while sim_time < options.end_seconds:
            conn.simulationStep()
            records = collector.step(sim_time, sim.step_length)
            controller.step(sim_time, collector)
            sim_time += sim.step_length
            if records:
                records_seen.extend(records)
                predictions = {}
                if options.predictor is not None:
                    for record in records:
                        result = options.predictor.observe(record.approach, record.features.to_dict())
                        if result is not None:
                            predictions[record.approach] = result
                heartbeat = {
                    "run_id": options.run_id,
                    "controller": controller.name,
                    "sim_time": sim_time,
                    "vehicles_in_network": conn.vehicle.getIDCount(),
                }
                for sink in options.sinks:
                    sink.write(records, heartbeat)
                    if predictions and hasattr(sink, "write_predictions"):
                        sink.write_predictions(records, predictions, options.predictor.model_version)
                if options.on_window:
                    options.on_window(records)
                if int(sim_time) % 3600 == 0:
                    logger.info("  simulated %.0f h  (%s vehicles on the roads)",
                                sim_time / 3600, heartbeat["vehicles_in_network"])
    finally:
        conn.close()
        for sink in options.sinks:
            sink.close()

    summary: dict[str, Any] = {
        "run_id": options.run_id,
        "controller": controller.name,
        "base_controller": options.controller,
        "emergency_priority": isinstance(controller, EmergencyPriority),
        "route_file": options.route_file.name,
        "simulated_seconds": options.end_seconds,
        "wall_clock_s": round(time.perf_counter() - started, 1),
        **summarise_tripinfo(tripinfo),
    }
    if isinstance(controller, EmergencyPriority):
        summary["preemptions"] = controller.preemptions
    if records_seen:
        summary["avg_queue"] = round(mean(r.features.avg_queue for r in records_seen), 3)
        summary["max_queue"] = max(r.features.max_queue for r in records_seen)
        summary["high_congestion_share"] = round(
            sum(r.features.congestion_label == "high" for r in records_seen) / len(records_seen), 4
        )
    logger.info("Run %s finished: %s", options.run_id, summary)
    return summary
