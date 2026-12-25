"""
JURY DEMO - Run the intersection in SUMO-GUI while the dashboard updates live.

Easiest: double-click start_demo.bat (opens the dashboard and SUMO-GUI).

Or by hand:
1. Start MongoDB
2. Terminal 1:  streamlit run dashboard/app.py
3. Terminal 2:  python scripts/run_live_demo.py --controller ml --start-hour 7

The GUI runs slowed down (--delay, in ms per simulated second) so a 60-second
data window arrives on the dashboard every few real seconds.
"""

from __future__ import annotations

import argparse
from datetime import datetime

import _bootstrap  # noqa: F401

from config import get_settings
from simulation.controllers import CONTROLLER_NAMES
from simulation.demand import DemandOptions, write_route_file
from simulation.runner import RunOptions, run_simulation
from simulation.session import connect_mongo, load_predictor, start_datetime
from simulation.sinks import MongoSink
from utils import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controller", default="ml", choices=CONTROLLER_NAMES)
    parser.add_argument("--start-hour", type=int, default=7, help="7 = morning rush hour")
    parser.add_argument("--hours", type=int, default=2)
    parser.add_argument("--delay", type=int, default=50, help="GUI delay in ms per step")
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(level=settings.app.log_level, log_dir=settings.app.log_dir)
    repos = connect_mongo(True)
    if repos is None:
        raise SystemExit("The live demo needs MongoDB running (the dashboard reads from it).")
    start = start_datetime(settings, args.start_hour)
    # unique per demo (real clock), so a second demo never mixes with the first
    run_id = f"live_{args.controller}_{datetime.now():%Y%m%d_%H%M%S}"
    routes = write_route_file(
        settings.simulation.path(settings.simulation.routes_dir) / "live_demo.rou.xml",
        DemandOptions(start_hour=args.start_hour, hours=args.hours, start_weekday=start.weekday(), seed=7),
    )
    predictor = load_predictor(settings, required=(args.controller == "ml"))
    summary = run_simulation(settings, RunOptions(
        route_file=routes, controller=args.controller, end_seconds=args.hours * 3600,
        start_time=start, run_id=run_id, gui=not args.no_gui, gui_delay_ms=args.delay,
        sinks=[MongoSink(repos, run_id=run_id, controller=args.controller)], predictor=predictor,
    ))
    summary["purpose"] = "live_demo"
    repos["simulation_runs"].upsert_run(run_id=run_id, summary=summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
