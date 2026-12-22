"""Small helpers shared by the command-line scripts."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from config import Settings
from utils import get_logger

logger = get_logger("simulation.session")


def start_datetime(settings: Settings, start_hour: int = 0) -> datetime:
    """Simulated clock start: settings.simulation.start_date + start_hour."""
    base = datetime.fromisoformat(settings.simulation.start_date)
    return base + timedelta(hours=start_hour)


def connect_mongo(enabled: bool = True) -> dict[str, Any] | None:
    """Return the repositories, or None (with a clear message) if MongoDB is off."""
    if not enabled:
        return None
    try:
        from database import build_repositories, ensure_indexes, get_database, ping

        ping()
        db = get_database()
        ensure_indexes(db)
        return build_repositories(db)
    except Exception as exc:  # noqa: BLE001
        logger.warning("MongoDB not available (%s). Continuing with CSV only.", exc)
        return None


def load_predictor(settings: Settings, *, required: bool = False) -> Any:
    """Load the trained models if they exist."""
    from ml import TrafficPredictor

    paths = (settings.simulation.path(settings.ml.model_path),
             settings.simulation.path(settings.ml.demand_model_path))
    if not all(Path(p).exists() for p in paths):
        if required:
            raise SystemExit("Trained models not found. Run: python scripts/train_models.py")
        return None
    try:
        return TrafficPredictor(*paths)
    except Exception as exc:  # noqa: BLE001 - e.g. saved with another scikit-learn version
        message = (f"Could not load the trained models ({type(exc).__name__}). They were probably "
                   "saved with another scikit-learn version. Retrain them: python scripts/train_models.py")
        if required:
            raise SystemExit(message) from exc
        logger.warning("%s. Continuing without ML predictions.", message)
        return None
