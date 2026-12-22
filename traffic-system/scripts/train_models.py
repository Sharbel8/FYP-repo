"""
STEP 2 - Train the congestion model and the demand model.

Examples:
    python scripts/train_models.py                    # from data/dataset.csv
    python scripts/train_models.py --from-mongo       # from MongoDB aggregates
    python scripts/train_models.py --model xgboost

Output:
    models/congestion_model.joblib, models/demand_model.joblib, models/metrics.json
"""

from __future__ import annotations

import argparse
import csv
import json

import _bootstrap  # noqa: F401

from config import get_settings
from ml import TrafficModelTrainer, records_to_frame
from utils import get_logger, setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["random_forest", "xgboost", "lightgbm"], default="random_forest")
    parser.add_argument("--from-mongo", action="store_true", help="read aggregates from MongoDB instead of the CSV")
    parser.add_argument("--test-share", type=float, default=0.2, help="newest share of time kept for testing")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(level=settings.app.log_level, log_dir=settings.app.log_dir)
    logger = get_logger("train_models")

    if args.from_mongo:
        from database import AggregateRepository, get_database

        rows = AggregateRepository(get_database()).find_many({"source": "sumo"}, limit=0)
    else:
        path = settings.simulation.path(settings.ml.dataset_path)
        if not path.exists():
            raise SystemExit(f"{path} not found. Run: python scripts/generate_dataset.py")
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:  # CSV values are text: convert numbers
            for key, value in row.items():
                try:
                    row[key] = float(value)
                except (TypeError, ValueError):
                    pass

    frame = records_to_frame(rows)
    logger.info("Loaded %s approach-windows", len(frame))
    result = TrafficModelTrainer(model_kind=args.model, test_share=args.test_share).train(
        frame,
        congestion_model_path=settings.simulation.path(settings.ml.model_path),
        demand_model_path=settings.simulation.path(settings.ml.demand_model_path),
        metrics_path=settings.simulation.path(settings.ml.metrics_path),
    )
    print(json.dumps(result.metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
