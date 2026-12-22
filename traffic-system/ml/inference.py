"""Load the trained models and make live predictions during a simulation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ml.dataset import LiveFeatureBuffer
from utils import get_logger

logger = get_logger("ml.inference")


def _load(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model file does not exist: {p}. Run scripts/train_models.py first.")
    return joblib.load(p)


class TrafficPredictor:
    """
    Wraps both models. Feed it every finished window with :meth:`observe`;
    it remembers recent windows per approach (for lag features) and returns
    ``(next_label, probability, next_vehicle_count)``.
    """

    def __init__(self, congestion_model_path: str | Path, demand_model_path: str | Path) -> None:
        cong, demand = _load(congestion_model_path), _load(demand_model_path)
        self.classifier, self.labels = cong["model"], list(cong["labels"])
        self.regressor = demand["model"]
        for model in (self.classifier, self.regressor):
            if hasattr(model, "n_jobs"):
                model.n_jobs = 1  # one row at a time: threads only add overhead
        self.feature_columns = tuple(cong["feature_columns"])
        self.model_version = str(cong["model_version"])
        self.buffer = LiveFeatureBuffer()
        self.latest: dict[str, tuple[str, float, float]] = {}

    def observe(self, approach: str, features: dict[str, Any]) -> tuple[str, float, float] | None:
        row = self.buffer.push(approach, features)
        if row is None:
            return None
        frame = pd.DataFrame([[row[c] for c in self.feature_columns]], columns=list(self.feature_columns))
        # (a DataFrame keeps the feature names the models were trained with)
        probabilities = self.classifier.predict_proba(frame)[0]
        best = int(probabilities.argmax())
        label = self.labels[int(self.classifier.classes_[best])]
        arrivals = max(0.0, float(self.regressor.predict(frame)[0]))
        self.latest[approach] = (label, float(probabilities[best]), arrivals)
        return self.latest[approach]

    # Small adapters used by the ML traffic-light controller
    def predicted_arrivals(self, approach: str) -> float:
        return self.latest.get(approach, ("low", 0.0, 0.0))[2]

    def predicted_label(self, approach: str) -> str:
        return self.latest.get(approach, ("low", 0.0, 0.0))[0]
