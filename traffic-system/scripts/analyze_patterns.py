"""
STEP 2b - Find traffic patterns with K-Means (unsupervised learning).

Examples:
    python scripts/analyze_patterns.py              # from data/dataset.csv
    python scripts/analyze_patterns.py --from-mongo

Output:
    models/patterns.json   the patterns found (sizes, averages, when they happen, silhouette scores)
    data/patterns.csv      every 15-minute slot with its pattern name
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

import pandas as pd

from config import get_settings
from ml.patterns import FEATURE_LABELS, build_slots, find_patterns, save_patterns
from utils import get_logger, setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-mongo", action="store_true", help="read aggregates from MongoDB instead of the CSV")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(level=settings.app.log_level, log_dir=settings.app.log_dir)
    logger = get_logger("analyze_patterns")

    if args.from_mongo:
        from database import AggregateRepository, get_database
        from ml import records_to_frame

        frame = records_to_frame(AggregateRepository(get_database()).find_many({"source": "sumo"}, limit=0))
        frame["window_start"] = frame["window_end"] - pd.Timedelta(minutes=1)
    else:
        path = settings.simulation.path(settings.ml.dataset_path)
        if not path.exists():
            raise SystemExit(f"{path} not found. Run: python scripts/generate_dataset.py")
        frame = pd.read_csv(path)

    result, scaler, model = find_patterns(build_slots(frame))
    save_patterns(
        result, scaler, model,
        summary_path=settings.simulation.path("models/patterns.json"),
        slots_path=settings.simulation.path("data/patterns.csv"),
        model_path=settings.simulation.path("models/pattern_model.joblib"),
    )

    print(f"\nK-Means found {result.k} traffic patterns in {len(result.slots)} slots of 15 minutes")
    print("Silhouette score by k (higher = clearer groups): "
          + ", ".join(f"k={k}: {v:.3f}" for k, v in result.silhouette_scores.items()))
    print(f"\n{'pattern':<18}{'time':>7}{'veh/min':>9}{'queue':>7}{'wait s':>8}{'congested':>10}  typical hours / day")
    for c in result.clusters:
        print(f"{c['name']:<18}{c['share_of_time']:>7.0%}{c['vehicles_per_min']:>9.1f}{c['avg_queue']:>7.1f}"
              f"{c['avg_waiting_time_s']:>8.1f}{c['congested_share']:>10.0%}  {c['typical_hours']} / {c['most_common_day']}")
    logger.info("Saved models/patterns.json and data/patterns.csv (features: %s)", ", ".join(FEATURE_LABELS.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
