"""Application configuration loaded from YAML and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Project root = parent of config/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = Path(__file__).resolve().parent / "settings.yaml"


@dataclass(frozen=True)
class AppSettings:
    """General application metadata and logging defaults."""

    name: str = "Smart Traffic Light System"
    environment: str = "development"
    log_level: str = "INFO"
    log_dir: str = "logs"


@dataclass(frozen=True)
class SimulationSettings:
    """SUMO scenario files and intersection layout."""

    network_file: str = "simulation/network/intersection.net.xml"
    additional_files: tuple[str, ...] = (
        "simulation/network/vtypes.add.xml",
        "simulation/network/tls_programs.add.xml",
    )
    routes_dir: str = "data/routes"
    output_dir: str = "data/output"
    tls_id: str = "C"
    approaches: dict[str, str] = field(
        default_factory=lambda: {"N": "N_in", "S": "S_in", "E": "E_in", "W": "W_in"}
    )
    green_phases: dict[int, tuple[str, ...]] = field(
        default_factory=lambda: {0: ("N", "S"), 2: ("E", "W")}
    )
    yellow_seconds: int = 3
    step_length: float = 1.0
    start_date: str = "2026-01-05"
    seed: int = 42
    gui: bool = False

    def path(self, relative: str) -> Path:
        """Resolve a project-relative path."""
        return PROJECT_ROOT / relative


@dataclass(frozen=True)
class ControllerSettings:
    """Traffic-light control strategy parameters."""

    default: str = "fixed"
    min_green_seconds: int = 8
    max_green_seconds: int = 60
    queue_switch_margin: int = 2
    queue_switch_ratio: float = 2.0
    emergency_priority: bool = True


@dataclass(frozen=True)
class DatabaseSettings:
    """MongoDB connection settings."""

    uri: str = "mongodb://localhost:27017"
    name: str = "traffic_system"


@dataclass(frozen=True)
class AggregationSettings:
    """Time-window aggregation for feature engineering."""

    window_seconds: int = 60
    queue_capacity: float = 10.0
    wait_capacity_seconds: float = 15.0


@dataclass(frozen=True)
class MLSettings:
    """Machine learning file locations."""

    model_path: str = "models/congestion_model.joblib"
    demand_model_path: str = "models/demand_model.joblib"
    metrics_path: str = "models/metrics.json"
    dataset_path: str = "data/dataset.csv"


@dataclass(frozen=True)
class DashboardSettings:
    """Streamlit dashboard refresh behaviour."""

    refresh_seconds: int = 5


@dataclass(frozen=True)
class Settings:
    """Root settings object shared across all modules."""

    app: AppSettings = field(default_factory=AppSettings)
    simulation: SimulationSettings = field(default_factory=SimulationSettings)
    controller: ControllerSettings = field(default_factory=ControllerSettings)
    database: DatabaseSettings = field(default_factory=DatabaseSettings)
    aggregation: AggregationSettings = field(default_factory=AggregationSettings)
    ml: MLSettings = field(default_factory=MLSettings)
    dashboard: DashboardSettings = field(default_factory=DashboardSettings)


def _as_bool(value: str | bool) -> bool:
    """Convert common truthy/falsey string forms to bool."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"Settings file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Settings file must contain a mapping: {path}")
    return data


def _build_settings(raw: dict[str, Any]) -> Settings:
    """Map a raw YAML dictionary into typed Settings dataclasses."""
    app_raw = raw.get("app", {}) or {}
    sim_raw = raw.get("simulation", {}) or {}
    ctrl_raw = raw.get("controller", {}) or {}
    db_raw = raw.get("database", {}) or {}
    agg_raw = raw.get("aggregation", {}) or {}
    ml_raw = raw.get("ml", {}) or {}
    dash_raw = raw.get("dashboard", {}) or {}

    sim_default = SimulationSettings()
    green_raw = sim_raw.get("green_phases") or sim_default.green_phases
    green_phases = {int(k): tuple(v) for k, v in green_raw.items()}

    return Settings(
        app=AppSettings(
            name=str(app_raw.get("name", AppSettings.name)),
            environment=str(app_raw.get("environment", AppSettings.environment)),
            log_level=str(app_raw.get("log_level", AppSettings.log_level)),
            log_dir=str(app_raw.get("log_dir", AppSettings.log_dir)),
        ),
        simulation=SimulationSettings(
            network_file=str(sim_raw.get("network_file", sim_default.network_file)),
            additional_files=tuple(
                sim_raw.get("additional_files", sim_default.additional_files)
            ),
            routes_dir=str(sim_raw.get("routes_dir", sim_default.routes_dir)),
            output_dir=str(sim_raw.get("output_dir", sim_default.output_dir)),
            tls_id=str(sim_raw.get("tls_id", sim_default.tls_id)),
            approaches=dict(sim_raw.get("approaches") or sim_default.approaches),
            green_phases=green_phases,
            yellow_seconds=int(sim_raw.get("yellow_seconds", sim_default.yellow_seconds)),
            step_length=float(sim_raw.get("step_length", sim_default.step_length)),
            start_date=str(sim_raw.get("start_date", sim_default.start_date)),
            seed=int(sim_raw.get("seed", sim_default.seed)),
            gui=_as_bool(sim_raw.get("gui", sim_default.gui)),
        ),
        controller=ControllerSettings(
            default=str(ctrl_raw.get("default", ControllerSettings.default)),
            min_green_seconds=int(
                ctrl_raw.get("min_green_seconds", ControllerSettings.min_green_seconds)
            ),
            max_green_seconds=int(
                ctrl_raw.get("max_green_seconds", ControllerSettings.max_green_seconds)
            ),
            queue_switch_margin=int(
                ctrl_raw.get("queue_switch_margin", ControllerSettings.queue_switch_margin)
            ),
            queue_switch_ratio=float(
                ctrl_raw.get("queue_switch_ratio", ControllerSettings.queue_switch_ratio)
            ),
            emergency_priority=_as_bool(
                ctrl_raw.get("emergency_priority", ControllerSettings.emergency_priority)
            ),
        ),
        database=DatabaseSettings(
            uri=str(db_raw.get("uri", DatabaseSettings.uri)),
            name=str(db_raw.get("name", DatabaseSettings.name)),
        ),
        aggregation=AggregationSettings(
            window_seconds=int(agg_raw.get("window_seconds", AggregationSettings.window_seconds)),
            queue_capacity=float(agg_raw.get("queue_capacity", AggregationSettings.queue_capacity)),
            wait_capacity_seconds=float(
                agg_raw.get("wait_capacity_seconds", AggregationSettings.wait_capacity_seconds)
            ),
        ),
        ml=MLSettings(
            model_path=str(ml_raw.get("model_path", MLSettings.model_path)),
            demand_model_path=str(ml_raw.get("demand_model_path", MLSettings.demand_model_path)),
            metrics_path=str(ml_raw.get("metrics_path", MLSettings.metrics_path)),
            dataset_path=str(ml_raw.get("dataset_path", MLSettings.dataset_path)),
        ),
        dashboard=DashboardSettings(
            refresh_seconds=int(dash_raw.get("refresh_seconds", DashboardSettings.refresh_seconds)),
        ),
    )


def _apply_env_overrides(settings: Settings) -> Settings:
    """Override YAML values with environment variables when present."""
    from dataclasses import replace

    return replace(
        settings,
        app=replace(
            settings.app,
            environment=os.getenv("APP_ENV", settings.app.environment),
            log_level=os.getenv("LOG_LEVEL", settings.app.log_level),
        ),
        simulation=replace(
            settings.simulation,
            gui=_as_bool(os.getenv("SUMO_GUI", str(settings.simulation.gui))),
            seed=int(os.getenv("SIM_SEED", settings.simulation.seed)),
        ),
        controller=replace(
            settings.controller,
            default=os.getenv("TRAFFIC_CONTROLLER", settings.controller.default),
        ),
        database=DatabaseSettings(
            uri=os.getenv("MONGO_URI", settings.database.uri),
            name=os.getenv("MONGO_DB_NAME", settings.database.name),
        ),
    )


def load_settings(
    settings_path: Path | str | None = None,
    *,
    env_file: Path | str | None = None,
) -> Settings:
    """
    Load settings from YAML, then apply `.env` / process environment overrides.

    Args:
        settings_path: Optional path to a YAML settings file.
        env_file: Optional path to a dotenv file. Defaults to project `.env`.
    """
    dotenv_path = Path(env_file) if env_file else PROJECT_ROOT / ".env"
    load_dotenv(dotenv_path, override=False)

    path = Path(settings_path) if settings_path else DEFAULT_SETTINGS_PATH
    raw = _load_yaml(path)
    return _apply_env_overrides(_build_settings(raw))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return a cached Settings singleton for application use.

    Call ``get_settings.cache_clear()`` in tests after changing env vars.
    """
    return load_settings()
