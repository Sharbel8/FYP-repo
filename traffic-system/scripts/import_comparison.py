"""
Load data/comparison.csv into MongoDB (collection simulation_runs), replacing older
comparison results. Use it when you got the CSV from someone else instead of
running scripts/compare_controllers.py yourself (which takes hours).

    python scripts/import_comparison.py
"""

from __future__ import annotations

import csv

import _bootstrap  # noqa: F401

from config import get_settings
from simulation.scenarios import SCENARIOS
from simulation.session import connect_mongo
from utils import setup_logging

TEXT_FIELDS = {"scenario", "title", "description", "controller", "base_controller", "run_id"}


def main() -> int:
    settings = get_settings()
    setup_logging(level=settings.app.log_level, log_dir=settings.app.log_dir)
    repos = connect_mongo(True)
    if repos is None:
        raise SystemExit("MongoDB is not running.")
    path = settings.simulation.path("data/comparison.csv")
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    removed = repos["simulation_runs"].collection.delete_many({"purpose": "comparison"}).deleted_count
    for row in rows:
        doc: dict = {"purpose": "comparison"}
        for key, value in row.items():
            if value in ("", None):
                continue
            if key in TEXT_FIELDS:
                doc[key] = value
            elif value in ("True", "False"):
                doc[key] = value == "True"
            else:
                try:
                    doc[key] = float(value)
                except ValueError:
                    doc[key] = value
        scenario = SCENARIOS.get(doc.get("scenario", ""))
        if scenario and "description" not in doc:
            doc["description"] = scenario.description
        run_id = doc.get("run_id") or f"scenario_{doc['scenario']}_{doc['controller']}"
        repos["simulation_runs"].upsert_run(run_id=run_id, summary=doc)
    print(f"Replaced {removed} old comparison results with {len(rows)} from {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
