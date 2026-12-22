"""Tests for traffic demand (route file) generation."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from simulation.demand import DemandOptions, build_flows, hourly_rate, write_route_file


def _per_hour(flows, hour):
    return sum(f["probability"] * 3600 for f in flows if f["id"].startswith(f"d0_h{hour:02d}_"))


def test_rush_hour_busier_than_night() -> None:
    flows = build_flows(DemandOptions(seed=1))
    assert _per_hour(flows, 8) > 5 * _per_hour(flows, 3)


def test_main_road_busier_and_weekend_quieter() -> None:
    assert hourly_rate("N", 8, weekday=0) > hourly_rate("E", 8, weekday=0)
    assert hourly_rate("N", 8, weekday=6) < hourly_rate("N", 8, weekday=0)


def test_same_seed_same_traffic() -> None:
    assert build_flows(DemandOptions(seed=5)) == build_flows(DemandOptions(seed=5))
    assert build_flows(DemandOptions(seed=5)) != build_flows(DemandOptions(seed=6))


def test_route_file_is_valid_xml(tmp_path) -> None:
    path = write_route_file(tmp_path / "r.rou.xml", DemandOptions(start_hour=7, hours=2))
    flows = ET.parse(path).getroot().findall("flow")
    assert flows and all(f.get("type") == "mixed" for f in flows)
    assert max(float(f.get("end")) for f in flows) == 7200


def test_sunday_is_busiest_day() -> None:
    sunday = sum(hourly_rate("N", h, weekday=6) for h in range(24))
    monday = sum(hourly_rate("N", h, weekday=0) for h in range(24))
    saturday = sum(hourly_rate("N", h, weekday=5) for h in range(24))
    assert sunday > monday > saturday


def test_events_written_to_route_file(tmp_path) -> None:
    from simulation.demand import Accident, Surge

    options = DemandOptions(start_hour=7, hours=3, emergency_per_hour=6, rain_days=(0,),
                            accidents=(Accident(0, 7, 30, "N", 30),), surges=(Surge(0, 8, 1, "E", 2.0),))
    root = ET.parse(write_route_file(tmp_path / "e.rou.xml", options)).getroot()
    trips = root.findall("trip")
    assert sum(t.get("type") == "ambulance" for t in trips) >= 5
    accident = [t for t in trips if t.get("id").startswith("accident")][0]
    assert accident.get("depart") == str(30 * 60)
    assert accident.find("stop").get("lane") == "N_in_0" and accident.find("stop").get("duration") == "1800"
    assert all(f.get("type") == "mixed_rain" for f in root.findall("flow"))
    assert root.find("vTypeDistribution").get("id") == "mixed_rain"
    departs = [float(e.get("depart") or e.get("begin")) for e in root if e.tag in ("flow", "trip")]
    assert departs == sorted(departs)                    # SUMO needs sorted departures


def test_surge_multiplies_demand() -> None:
    from simulation.demand import Surge, build_plan

    plain = build_plan(DemandOptions(start_hour=18, hours=1, seed=1)).flows
    surge = build_plan(DemandOptions(start_hour=18, hours=1, seed=1, surges=(Surge(0, 18, 1, "E", 2.0),))).flows
    rate = lambda flows, a: sum(f["probability"] for f in flows if f["from"] == f"{a}_in")
    assert abs(rate(surge, "E") / rate(plain, "E") - 2.0) < 1e-6
    assert rate(surge, "N") == rate(plain, "N")


def test_random_events_are_reproducible() -> None:
    from simulation.demand import build_plan

    opts = DemandOptions(days=14, seed=3, rain_day_prob=0.2, accident_day_prob=0.3, emergency_per_hour=0.5)
    a, b = build_plan(opts), build_plan(opts)
    assert a.describe() == b.describe() and a.accidents and a.rain_days
