"""Train the congestion classifier and the demand (arrivals) regressor.

The split is chronological: the model trains on the first days and is tested on
the LAST days it has never seen. Each model is also compared with a simple
"persistence" baseline (assume the next window looks like this one), so the
report can show the ML model actually adds value.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from ml.dataset import FEATURE_COLUMNS, build_model_frame
from preprocessing import CONGESTION_LABELS
from utils import get_logger

logger = get_logger("ml.training")


class ModelTrainingError(RuntimeError):
    """Raised when the data cannot produce a valid model."""


@dataclass(frozen=True)
class TrainingResult:
    """Paths and scores of the saved models."""

    congestion_model_path: Path
    demand_model_path: Path
    model_version: str
    train_rows: int
    test_rows: int
    metrics: dict[str, Any]


def chronological_split(df: pd.DataFrame, test_share: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Hold out WHOLE unseen days for testing.

    With 5+ days of data every 5th day (days 5, 10, ...) is the test set, so the
    test covers different weekdays and the model never saw any minute of them.
    With less data, the newest ``test_share`` of time is used instead.
    """
    days = df["window_end"].dt.floor("D")
    unique_days = sorted(days.unique())
    if len(unique_days) >= 5:
        test_days = {d for i, d in enumerate(unique_days) if i % 5 == 4}
        mask = days.isin(test_days)
        return df[~mask], df[mask]
    cut = df["window_end"].quantile(1 - test_share)
    return df[df["window_end"] <= cut], df[df["window_end"] > cut]


def _build_classifier(kind: str, seed: int) -> Any:
    if kind == "random_forest":
        return RandomForestClassifier(
            n_estimators=150, max_depth=14, min_samples_leaf=5,
            random_state=seed, n_jobs=-1,
        )
    if kind == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=seed)
    if kind == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300, class_weight="balanced", random_state=seed, verbosity=-1)
    raise ValueError("model_kind must be random_forest, xgboost or lightgbm")


class TrafficModelTrainer:
    """Train both models from a frame produced by :func:`ml.dataset.records_to_frame`."""

    def __init__(self, *, model_kind: str = "random_forest", seed: int = 42,
                 min_rows: int = 50, test_share: float = 0.2) -> None:
        self.model_kind, self.seed = model_kind, seed
        self.min_rows, self.test_share = min_rows, test_share

    def train(
        self,
        frame: pd.DataFrame,
        *,
        congestion_model_path: str | Path,
        demand_model_path: str | Path,
        metrics_path: str | Path | None = None,
    ) -> TrainingResult:
        df = build_model_frame(frame).dropna(subset=["next_congestion_label", "next_vehicle_count"])
        if len(df) < self.min_rows:
            raise ModelTrainingError(f"Need at least {self.min_rows} rows; found {len(df)}. Simulate more data.")
        train, test = chronological_split(df, self.test_share)
        if train["next_congestion_label"].nunique() < 2:
            raise ModelTrainingError("Training data needs at least two congestion levels.")

        x_train, x_test = train.loc[:, FEATURE_COLUMNS], test.loc[:, FEATURE_COLUMNS]
        labels = [l for l in CONGESTION_LABELS if l in set(df["next_congestion_label"])]
        label_to_int = {l: i for i, l in enumerate(labels)}

        # ---- congestion classifier
        clf = _build_classifier(self.model_kind, self.seed)
        clf.fit(x_train, train["next_congestion_label"].map(label_to_int))
        pred = [labels[int(i)] for i in clf.predict(x_test)]
        truth = test["next_congestion_label"].tolist()
        persistence = test["congestion_label"].tolist()

        # ---- demand regressor
        reg = RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=10,
                                    random_state=self.seed, n_jobs=-1)
        reg.fit(x_train, train["next_vehicle_count"])
        demand_pred = reg.predict(x_test)
        demand_true = test["next_vehicle_count"].to_numpy()
        demand_persist = test["vehicle_count"].to_numpy()

        importances = sorted(
            zip(FEATURE_COLUMNS, getattr(clf, "feature_importances_", np.zeros(len(FEATURE_COLUMNS)))),
            key=lambda kv: kv[1], reverse=True,
        )
        version = f"{self.model_kind}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
        metrics: dict[str, Any] = {
            "model_version": version,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "test_days": sorted({str(d.date()) for d in test["window_end"]}),
            "congestion": {
                "labels": labels,
                "accuracy": round(accuracy_score(truth, pred), 4),
                "macro_f1": round(f1_score(truth, pred, average="macro", labels=labels, zero_division=0), 4),
                "baseline_accuracy": round(accuracy_score(truth, persistence), 4),
                "baseline_macro_f1": round(
                    f1_score(truth, persistence, average="macro", labels=labels, zero_division=0), 4
                ),
                "confusion_matrix": confusion_matrix(truth, pred, labels=labels).tolist(),
                "class_counts_test": {l: int(truth.count(l)) for l in labels},
                "top_features": [[name, round(float(v), 4)] for name, v in importances[:10]],
            },
            "demand": {
                "mae": round(float(mean_absolute_error(demand_true, demand_pred)), 3),
                "rmse": round(float(np.sqrt(mean_squared_error(demand_true, demand_pred))), 3),
                "r2": round(float(r2_score(demand_true, demand_pred)), 4),
                "baseline_mae": round(float(mean_absolute_error(demand_true, demand_persist)), 3),
            },
        }

        for model, path, extra in (
            (clf, congestion_model_path, {"labels": labels}),
            (reg, demand_model_path, {}),
        ):
            destination = Path(path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model": model, "feature_columns": FEATURE_COLUMNS,
                         "model_version": version, **extra}, destination, compress=3)
        if metrics_path:
            Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
            Path(metrics_path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        logger.info("Congestion model: accuracy %.3f (baseline %.3f), macro-F1 %.3f (baseline %.3f)",
                    metrics["congestion"]["accuracy"], metrics["congestion"]["baseline_accuracy"],
                    metrics["congestion"]["macro_f1"], metrics["congestion"]["baseline_macro_f1"])
        logger.info("Demand model: MAE %.2f vehicles (baseline %.2f), R2 %.3f",
                    metrics["demand"]["mae"], metrics["demand"]["baseline_mae"], metrics["demand"]["r2"])
        return TrainingResult(Path(congestion_model_path), Path(demand_model_path), version,
                              len(train), len(test), metrics)
