"""
STEP 3 - The main experiment: same traffic, four different traffic lights.

Every controller gets exactly the same vehicles (same route file and seed), so
any difference in waiting time comes from the light control alone.

Scenarios (see simulation/scenarios.py):
    weekday, rush_hour, sunday, ambulance, accident, event_surge, rain

Examples:
    python scripts/compare_controllers.py                         # ALL scenarios, 3 seeds each
    python scripts/compare_controllers.py --seeds 1               # quicker: 1 seed each
    python scripts/compare_controllers.py --scenario ambulance
    python scripts/compare_controllers.py --scenario rush_hour --scale 1.2   # 20% more traffic

Output:
    data/comparison.csv and MongoDB collection simulation_runs
"""

from __future__ import annotations

import argparse
import csv
from datetime import timedelta

import _bootstrap  # noqa: F401

from config import get_settings
from simulation.controllers import CONTROLLER_NAMES
from simulation.demand import write_route_file
from simulation.runner import RunOptions, run_simulation
from simulation.scenarios import SCENARIOS, TEST_SEED
from simulation.session import connect_mongo, load_predictor, start_datetime
from utils import get_logger, setup_logging

COLUMNS = ("scenario", "title", "controller", "base_controller", "emergency_priority",
           "avg_waiting_time_s", "avg_time_loss_s", "avg_travel_time_s", "p95_waiting_time_s",
           "avg_queue", "max_queue", "high_congestion_share", "vehicles_completed",
           "emergency_vehicles_completed", "emergency_avg_waiting_time_s", "emergency_avg_time_loss_s",
           "preemptions", "seeds", "wait_min_s", "wait_max_s", "waiting_vs_fixed_pct")


def _average(runs: list[dict]) -> dict:
    """Mean of every numeric metric over the seeds; keeps the range of the average wait."""
    out = dict(runs[0])
    for key, value in runs[0].items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values = [r.get(key) for r in runs if isinstance(r.get(key), (int, float))]
            out[key] = round(sum(values) / len(values), 3) if values else value
    waits = [r["avg_waiting_time_s"] for r in runs]
    out.update({"seeds": len(runs), "wait_min_s": round(min(waits), 2), "wait_max_s": round(max(waits), 2)})
    return out


def run_scenario(settings, name: str, *, controllers, seed: int, seeds: int, scale: float, repos, logger) -> list[dict]:
    scenario = SCENARIOS[name]
    start = start_datetime(settings, scenario.start_hour)
    start = start + timedelta(days=(scenario.weekday - start.weekday()) % 7)
    label = name if scale == 1.0 and seed == TEST_SEED else f"{name}_scale{scale}_seed{seed}"
    variants = [(c, p) for c in controllers for p in ((False, True) if scenario.priority_variants else (None,))]
    per_variant: dict[tuple, list[dict]] = {v: [] for v in variants}
    for s in range(seed, seed + seeds):
        routes = write_route_file(
            settings.simulation.path(settings.simulation.routes_dir) / f"scenario_{label}_s{s}.rou.xml",
            scenario.demand_options(seed=s, scale=scale),
        )
        for controller, priority in variants:
            predictor = load_predictor(settings, required=True) if controller == "ml" else None
            suffix = "" if priority is None else ("_prio" if priority else "_noprio")
            per_variant[(controller, priority)].append(run_simulation(settings, RunOptions(
                route_file=routes, controller=controller, end_seconds=scenario.hours * 3600, start_time=start,
                run_id=f"scenario_{label}_{controller}{suffix}_s{s}", seed=s, predictor=predictor,
                emergency_priority=priority,
            )))

    results = []
    for (controller, priority), runs in per_variant.items():
        summary = _average(runs)
        suffix = "" if priority is None else ("_prio" if priority else "_noprio")
        summary.update({"run_id": f"scenario_{label}_{controller}{suffix}", "purpose": "comparison",
                        "scenario": label, "title": scenario.title, "description": scenario.description})
        results.append(summary)

    base = next((r["avg_waiting_time_s"] for r in results if r["controller"] == "fixed"), None)
    for r in results:
        r["waiting_vs_fixed_pct"] = round(100 * (r["avg_waiting_time_s"] - base) / base, 1) if base else 0.0
        if repos:
            repos["simulation_runs"].upsert_run(run_id=r["run_id"], summary=r)

    print(f"\n=== {scenario.title}  [{label}]  average of {seeds} seed(s)")
    print(f"{'controller':<20} {'avg wait (s)':>12} {'range':>11} {'avg queue':>10} {'vs fixed':>9} {'ambulance wait':>15}")
    for r in results:
        amb = r.get("emergency_avg_waiting_time_s")
        rng = f"{r['wait_min_s']:.0f}-{r['wait_max_s']:.0f}"
        print(f"{r['controller']:<20} {r['avg_waiting_time_s']:>12.1f} {rng:>11} "
              f"{r['avg_queue']:>10.2f} {r['waiting_vs_fixed_pct']:>8.1f}% "
              f"{('' if amb is None else f'{amb:.1f} s'):>15}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", default="all", choices=["all", *SCENARIOS])
    parser.add_argument("--scale", type=float, default=1.0, help="demand multiplier")
    parser.add_argument("--seed", type=int, default=TEST_SEED, help="first seed (keep different from the dataset seed)")
    parser.add_argument("--seeds", type=int, default=3,
                        help="how many seeds to average (traffic is random: 3 gives fairer results than 1)")
    parser.add_argument("--controllers", nargs="+", default=list(CONTROLLER_NAMES), choices=CONTROLLER_NAMES)
    parser.add_argument("--no-mongo", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(level=settings.app.log_level, log_dir=settings.app.log_dir)
    logger = get_logger("compare_controllers")
    repos = connect_mongo(not args.no_mongo)
    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]

    all_results = []
    for name in names:
        all_results += run_scenario(settings, name, controllers=args.controllers, seed=args.seed,
                                    seeds=args.seeds, scale=args.scale, repos=repos, logger=logger)

    # Keep other scenarios already in the file; replace rows of the scenarios just run.
    out = settings.simulation.path("data/comparison.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["scenario"] for r in all_results}
    kept = []
    if out.exists():
        with out.open(encoding="utf-8") as handle:
            kept = [row for row in csv.DictReader(handle) if row.get("scenario") not in done]
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(kept + all_results)
    logger.info("Saved %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
