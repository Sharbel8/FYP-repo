"""Integration test: run real SUMO for 15 simulated minutes (skipped if SUMO is missing)."""

from __future__ import annotations

from datetime import datetime

import pytest

pytest.importorskip("traci")
sumolib = pytest.importorskip("sumolib")
try:
    sumolib.checkBinary("sumo")
except Exception:  # noqa: BLE001
    pytest.skip("SUMO binary not found (set SUMO_HOME)", allow_module_level=True)

from config import get_settings  # noqa: E402
from simulation.demand import DemandOptions, write_route_file  # noqa: E402
from simulation.runner import RunOptions, run_simulation  # noqa: E402
from simulation.sinks import CsvSink  # noqa: E402


@pytest.mark.parametrize("controller", ["fixed", "actuated", "adaptive"])
def test_short_run_produces_records(tmp_path, controller) -> None:
    settings = get_settings()
    routes = write_route_file(tmp_path / "r.rou.xml", DemandOptions(start_hour=8, hours=1, seed=3))
    records = []
    sink = CsvSink(tmp_path / "d.csv", run_id="t", controller=controller, append=False)
    summary = run_simulation(settings, RunOptions(
        route_file=routes, controller=controller, end_seconds=900, start_time=datetime(2026, 1, 5, 8),
        run_id=f"pytest_{controller}", sinks=[sink], on_window=records.extend,
    ))
    assert len(records) == 15 * 4                      # 15 windows x 4 approaches
    assert summary["vehicles_completed"] > 50
    assert sum(r.features.vehicle_count for r in records) > 100
    assert {r.window_end.hour for r in records} == {8}
    assert all(r.features.green_time_s + r.features.red_time_s == 60 for r in records)
    assert len((tmp_path / "d.csv").read_text().splitlines()) == 61
