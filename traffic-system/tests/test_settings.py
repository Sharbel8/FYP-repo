"""Tests for configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import get_settings, load_settings

SETTINGS_PATH = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"


def test_load_settings_from_yaml() -> None:
    settings = load_settings(SETTINGS_PATH)
    assert settings.app.name == "Smart Traffic Light System"
    assert settings.simulation.tls_id == "C"
    assert settings.simulation.approaches == {"N": "N_in", "S": "S_in", "E": "E_in", "W": "W_in"}
    assert settings.simulation.green_phases == {0: ("N", "S"), 2: ("E", "W")}
    assert settings.aggregation.window_seconds == 60
    assert settings.controller.default == "fixed"


def test_network_files_exist() -> None:
    settings = load_settings(SETTINGS_PATH)
    assert settings.simulation.path(settings.simulation.network_file).exists()
    for extra in settings.simulation.additional_files:
        assert settings.simulation.path(extra).exists()


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MONGO_URI", "mongodb://localhost:27018")
    monkeypatch.setenv("MONGO_DB_NAME", "traffic_test")
    monkeypatch.setenv("TRAFFIC_CONTROLLER", "adaptive")
    monkeypatch.setenv("SUMO_GUI", "true")
    get_settings.cache_clear()
    settings = load_settings(SETTINGS_PATH)
    assert settings.database.uri == "mongodb://localhost:27018"
    assert settings.database.name == "traffic_test"
    assert settings.controller.default == "adaptive"
    assert settings.simulation.gui is True
    get_settings.cache_clear()


def test_get_settings_is_cached() -> None:
    get_settings.cache_clear()
    assert get_settings() is get_settings()
    get_settings.cache_clear()
