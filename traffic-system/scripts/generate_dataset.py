"""
STEP 1 - Simulate several days of traffic and record the dataset.

Examples:
    python scripts/generate_dataset.py                 # 14 days, fixed-time light
    python scripts/generate_dataset.py --days 28
    python scripts/generate_dataset.py --days 1 --gui  # watch it in SUMO-GUI

Events mixed in by default: ambulances, accidents, evening event surges, rainy
days, and busy Sundays (use --no-events for plain traffic).

Output:
    data/dataset.csv          one row per approach per minute (the ML dataset)
    MongoDB traffic_system    detections, signal_states, aggregates (if MongoDB runs)
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from config import get_settings
from simulation.demand import DemandOptions, write_route_file
from simulation.runner import RunOptions, run_simulation
from simulation.session import connect_mongo, start_datetime
from simulation.sinks import CsvSink, MongoSink
from utils import get_logger, setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=14, help="simulated days (default 14 = two weeks)")
    parser.add_argument("--controller", default="fixed", choices=["fixed", "actuated", "adaptive"],
                        help="light control used while recording (default: fixed, like today's lights)")
    parser.add_argument("--scale", type=float, default=1.0, help="demand multiplier (1.2 = 20%% busier)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gui", action="store_true", help="open SUMO-GUI")
    parser.add_argument("--no-mongo", action="store_true", help="only write the CSV")
    parser.add_argument("--no-events", action="store_true",
                        help="no ambulances, accidents, surges or rain (plain traffic only)")
    parser.add_argument("--append", action="store_true", help="append to the existing CSV instead of replacing it")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(level=settings.app.log_level, log_dir=settings.app.log_dir)
    logger = get_logger("generate_dataset")
    seed = args.seed if args.seed is not None else settings.simulation.seed
    start = start_datetime(settings)
    run_id = f"dataset_{args.controller}_{args.days}d_seed{seed}"

    routes = write_route_file(
        settings.simulation.path(settings.simulation.routes_dir) / f"{run_id}.rou.xml",
        DemandOptions(
            days=args.days, start_weekday=start.weekday(), scale=args.scale, seed=seed,
            # realistic mix of events so the models learn from them too
            **({} if args.no_events else {
                "emergency_per_hour": 0.5,   # an ambulance about every 2 hours
                "rain_day_prob": 0.15,       # ~1 rainy day per week
                "accident_day_prob": 0.30,   # an accident on ~2 days per week
                "surge_day_prob": 0.20,      # an evening event on ~1-2 days per week
            }),
        ),
    )
    logger.info("Scenario: %s", routes.read_text(encoding="utf-8").splitlines()[1])
    sinks: list = [CsvSink(settings.simulation.path(settings.ml.dataset_path), run_id=run_id,
                           controller=args.controller, append=args.append)]
    repos = connect_mongo(not args.no_mongo)
    if repos:
        sinks.append(MongoSink(repos, run_id=run_id, controller=args.controller))

    summary = run_simulation(settings, RunOptions(
        route_file=routes, controller=args.controller, end_seconds=args.days * 86400,
        start_time=start, run_id=run_id, gui=args.gui, seed=seed, sinks=sinks,
    ))
    summary["purpose"] = "dataset"
    if repos:
        repos["simulation_runs"].upsert_run(run_id=run_id, summary=summary)
    logger.info("Dataset ready: %s", settings.simulation.path(settings.ml.dataset_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
