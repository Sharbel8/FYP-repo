"""Traffic pattern discovery with K-Means (unsupervised learning).

Plain words:
- The day is cut into 15-minute slots. For each slot we measure how busy the
  whole intersection was: vehicles per minute, average queue, average waiting
  time, and the share of road-minutes that were congested.
- K-Means groups slots that look alike, WITHOUT being told the time of day or
  the day of the week. Afterwards we look at WHEN each group happens: if the
  model found the rush hours and busy Sundays on its own, the patterns are real.
- The number of groups (k) is chosen with the silhouette score (how well each
  slot fits its own group compared with the nearest other group, -1..1).
  k = 2 (just "busy" vs "quiet") is too coarse for pattern analysis, so k is
  searched from 3 upwards.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from utils import get_logger

logger = get_logger("ml.patterns")

SLOT_MINUTES = 15
FEATURES: tuple[str, ...] = ("vehicles_per_min", "avg_queue", "avg_waiting_time_s", "congested_share")
FEATURE_LABELS = {
    "vehicles_per_min": "Vehicles / min",
    "avg_queue": "Avg queue (vehicles)",
    "avg_waiting_time_s": "Avg wait (s)",
    "congested_share": "Congested road-minutes",
}
# Names given to the groups, from least to most congested (by k).
NAMES_BY_K: dict[int, tuple[str, ...]] = {
    3: ("Quiet", "Normal flow", "Congested"),
    4: ("Quiet", "Normal flow", "Busy", "Heavy congestion"),
    5: ("Quiet", "Light", "Normal flow", "Busy", "Heavy congestion"),
    6: ("Quiet", "Light", "Normal flow", "Busy", "Very busy", "Heavy congestion"),
}
DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


class PatternAnalysisError(RuntimeError):
    """Raised when there is not enough data to find patterns."""


@dataclass(frozen=True)
class PatternResult:
    k: int
    silhouette_scores: dict[int, float]
    clusters: list[dict[str, Any]]
    slots: pd.DataFrame          # one row per 15-minute slot, with its pattern name


def build_slots(frame: pd.DataFrame, slot_minutes: int = SLOT_MINUTES) -> pd.DataFrame:
    """Turn one-row-per-road-minute records into one row per intersection slot."""
    if frame.empty:
        raise PatternAnalysisError("The dataset is empty. Run scripts/generate_dataset.py first.")
    df = frame.copy()
    start = pd.to_datetime(df["window_start"], format="mixed") if "window_start" in df else \
        pd.to_datetime(df["window_end"], format="mixed") - pd.Timedelta(minutes=1)
    df["slot"] = start.dt.floor(f"{slot_minutes}min")
    df["congested"] = (df["congestion_label"] != "low").astype(float)
    slots = df.groupby("slot").agg(
        vehicles=("vehicle_count", "sum"),
        avg_queue=("avg_queue", "mean"),
        avg_waiting_time_s=("avg_waiting_time_s", "mean"),
        congested_share=("congested", "mean"),
    ).reset_index()
    slots["vehicles_per_min"] = slots["vehicles"] / slot_minutes
    slots["hour"] = slots["slot"].dt.hour
    slots["day_of_week"] = slots["slot"].dt.dayofweek
    return slots


def _hour_ranges(hours: list[int]) -> str:
    """[7, 8, 9, 16, 17] -> '07-10h, 16-18h'."""
    if not hours:
        return "-"
    hours = sorted(hours)
    ranges, start, prev = [], hours[0], hours[0]
    for h in hours[1:] + [None]:
        if h is not None and h == prev + 1:
            prev = h
            continue
        ranges.append(f"{start:02d}-{prev + 1:02d}h")
        if h is not None:
            start = prev = h
    return ", ".join(ranges)


def find_patterns(
    slots: pd.DataFrame, *, k_range: range = range(3, 7), seed: int = 42
) -> tuple[PatternResult, StandardScaler, KMeans]:
    """Choose k by silhouette score, cluster, then describe each group."""
    if len(slots) < max(k_range) * 10:
        raise PatternAnalysisError(f"Need at least {max(k_range) * 10} slots; found {len(slots)}.")
    scaler = StandardScaler()
    x = scaler.fit_transform(slots[list(FEATURES)])

    scores: dict[int, float] = {}
    models: dict[int, KMeans] = {}
    for k in [2, *k_range]:
        model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
        scores[k] = round(float(silhouette_score(x, model.labels_)), 4)
        models[k] = model
    best_k = max(k_range, key=lambda k: scores[k])
    model = models[best_k]
    out = slots.copy()
    out["cluster"] = model.labels_

    # Order groups from least to most congested and give them names.
    means = out.groupby("cluster")[list(FEATURES)].mean()
    order = means.sort_values(["congested_share", "vehicles_per_min"]).index.tolist()
    names = NAMES_BY_K.get(best_k, tuple(f"Pattern {i + 1}" for i in range(best_k)))
    name_of = {cluster: names[rank] for rank, cluster in enumerate(order)}
    out["pattern"] = out["cluster"].map(name_of)
    out["pattern_rank"] = out["cluster"].map({c: r for r, c in enumerate(order)})

    hour_share = pd.crosstab(out["hour"], out["cluster"], normalize="index")
    day_counts = pd.crosstab(out["day_of_week"], out["cluster"])
    clusters = []
    for rank, cluster in enumerate(order):
        part = out[out["cluster"] == cluster]
        peak_hours = [int(h) for h in hour_share.index if hour_share.loc[h, cluster] >= 0.4]
        days = day_counts[cluster]
        weekend = float(days.loc[days.index >= 5].sum() / max(1, days.sum()))
        clusters.append({
            "rank": rank,
            "name": name_of[cluster],
            "share_of_time": round(len(part) / len(out), 4),
            "slots": int(len(part)),
            **{f: round(float(part[f].mean()), 3) for f in FEATURES},
            "typical_hours": _hour_ranges(peak_hours),
            "most_common_day": DAY_NAMES[int(days.idxmax())],
            "weekend_share": round(weekend, 3),
            "slots_by_day": {DAY_NAMES[int(d)]: int(days.loc[d]) for d in days.index},
        })
    logger.info("K-Means chose k=%s (silhouette %.3f)", best_k, scores[best_k])
    return PatternResult(best_k, scores, clusters, out), scaler, model


def save_patterns(
    result: PatternResult, scaler: StandardScaler, model: KMeans, *,
    summary_path: str | Path, slots_path: str | Path, model_path: str | Path | None = None,
) -> None:
    """Write the summary (JSON), the labelled slots (CSV) and optionally the model."""
    summary = {
        "method": "K-Means on 15-minute intersection slots (features standardised)",
        "features": list(FEATURES),
        "chosen_k": result.k,
        "silhouette_scores": {str(k): v for k, v in result.silhouette_scores.items()},
        "slots": int(len(result.slots)),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "clusters": result.clusters,
    }
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    columns = ["slot", "hour", "day_of_week", *FEATURES, "pattern", "pattern_rank"]
    Path(slots_path).parent.mkdir(parents=True, exist_ok=True)
    result.slots[columns].to_csv(slots_path, index=False)
    if model_path:
        joblib.dump({"scaler": scaler, "model": model, "features": FEATURES,
                     "names": {c["rank"]: c["name"] for c in result.clusters}}, model_path, compress=3)
