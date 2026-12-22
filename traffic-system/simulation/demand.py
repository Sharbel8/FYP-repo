"""Generate SUMO route files (traffic demand) with realistic patterns and events.

How it works (in plain words):
- Every hour of the day has a base number of vehicles per hour for each road.
  Weekdays have a morning (7-9 AM) and evening (4-7 PM) rush hour.
  Saturdays are a bit quieter. Sundays are the BUSIEST day: outings from late
  morning, and a big evening peak when everyone drives home.
- The North-South road is the "main road" (busier); East-West is a side road.
- Each day gets a little random variation, and vehicles arrive randomly
  (Poisson process), like real traffic.
- Events can be added on top:
    * ambulances  - emergency vehicles that should get priority at the light
    * accidents   - a crashed car blocks the right lane of one road for a while
    * surges      - a sudden flood of cars on one road (e.g. a match ends)
    * rain        - everybody drives slower and keeps bigger gaps
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import quoteattr

# Vehicles per hour on ONE main-road approach (N or S), hour 0..23.
WEEKDAY_PROFILE: tuple[int, ...] = (
    90, 60, 45, 40, 60, 140,        # 00-05 night
    380, 820, 900, 560, 430, 450,   # 06-11 morning rush at 07-08
    500, 470, 450, 560, 780, 860,   # 12-17 evening build-up
    720, 480, 330, 250, 180, 120,   # 18-23
)
SUNDAY_PROFILE: tuple[int, ...] = (
    170, 120, 80, 60, 50, 60,       # 00-05 late Saturday night
    90, 160, 280, 460, 680, 860,    # 06-11 people head out late morning
    960, 980, 900, 850, 920, 1000,  # 12-17 busy all afternoon
    1040, 960, 800, 580, 380, 240,  # 18-23 everyone drives home
)
SATURDAY_FACTOR = 0.85

# Demand share of each approach compared with the North approach.
APPROACH_SHARE: dict[str, float] = {"N": 1.0, "S": 0.9, "E": 0.6, "W": 0.55}

# Where vehicles go after the junction: (straight, right, left) shares.
TURN_SHARES: tuple[float, float, float] = (0.70, 0.18, 0.12)

MOVEMENTS: dict[str, dict[str, str]] = {
    "N": {"straight": "S_out", "right": "W_out", "left": "E_out"},
    "S": {"straight": "N_out", "right": "E_out", "left": "W_out"},
    "E": {"straight": "W_out", "right": "N_out", "left": "S_out"},
    "W": {"straight": "E_out", "right": "S_out", "left": "N_out"},
}

# Rain versions of the vehicle types (base types live in vtypes.add.xml).
RAIN_VTYPES = """    <vTypeDistribution id="mixed_rain">
        <vType id="car_rain"        vClass="passenger"  length="4.5"  maxSpeed="13.89" accel="2.0" decel="3.5" sigma="0.6" tau="1.6" minGap="3.5" speedFactor="0.8" color="1,1,0"      probability="0.84"/>
        <vType id="motorcycle_rain" vClass="motorcycle" length="2.2"  maxSpeed="13.89" accel="2.8" decel="4.5" sigma="0.6" tau="1.6" minGap="3.5" speedFactor="0.8" color="0,0.8,1"   probability="0.06"/>
        <vType id="truck_rain"      vClass="truck"      length="10.0" maxSpeed="11.11" accel="1.0" decel="3.0" sigma="0.6" tau="1.8" minGap="4.0" speedFactor="0.8" color="0.6,0.3,0" probability="0.06"/>
        <vType id="bus_rain"        vClass="bus"        length="12.0" maxSpeed="11.11" accel="1.0" decel="3.0" sigma="0.6" tau="1.8" minGap="4.0" speedFactor="0.8" color="1,0,0"     probability="0.04"/>
    </vTypeDistribution>"""


@dataclass(frozen=True)
class Accident:
    """A crashed car stops in the right lane of ``approach`` for ``minutes``."""

    day: int
    hour: int
    minute: int
    approach: str
    minutes: int = 30


@dataclass(frozen=True)
class Surge:
    """``factor`` x more cars on ``approach`` during the given hours (e.g. a match ends)."""

    day: int
    start_hour: int
    hours: int
    approach: str
    factor: float = 2.5


@dataclass(frozen=True)
class DemandOptions:
    """Knobs for one generated scenario."""

    days: int = 1
    start_hour: int = 0
    hours: int = 24
    start_weekday: int = 0          # 0 = Monday (2026-01-05 is a Monday)
    scale: float = 1.0              # multiply all demand (1.2 = 20% busier)
    day_variation: float = 0.08     # random +/- size of a whole day
    hour_variation: float = 0.10    # random +/- per hour and approach
    seed: int = 42
    # --- events
    emergency_per_hour: float = 0.0           # ambulances per hour (all roads together)
    rain_days: tuple[int, ...] = ()           # day indexes with rain
    accidents: tuple[Accident, ...] = ()
    surges: tuple[Surge, ...] = ()
    # --- random events (used when building the training dataset)
    rain_day_prob: float = 0.0
    accident_day_prob: float = 0.0
    surge_day_prob: float = 0.0


@dataclass
class DemandPlan:
    """What will happen in the generated file (also useful for reports)."""

    flows: list[dict[str, object]] = field(default_factory=list)
    trips: list[dict[str, object]] = field(default_factory=list)
    rain_days: set[int] = field(default_factory=set)
    accidents: list[Accident] = field(default_factory=list)
    surges: list[Surge] = field(default_factory=list)

    def describe(self) -> str:
        parts = [f"{len(self.flows)} flows", f"{sum(t['kind'] == 'ambulance' for t in self.trips)} ambulances"]
        if self.rain_days:
            parts.append(f"rain on day(s) {sorted(self.rain_days)}")
        parts += [f"accident day{a.day} {a.hour:02d}:{a.minute:02d} {a.approach} {a.minutes}min" for a in self.accidents]
        parts += [f"surge day{s.day} {s.start_hour:02d}h+{s.hours} {s.approach} x{s.factor}" for s in self.surges]
        return "; ".join(parts)


def profile_for(weekday: int) -> tuple[int, ...]:
    return SUNDAY_PROFILE if weekday == 6 else WEEKDAY_PROFILE


def hourly_rate(approach: str, hour: int, *, weekday: int, scale: float = 1.0) -> float:
    """Base vehicles/hour for one approach at one hour (before random noise)."""
    rate = profile_for(weekday)[hour % 24] * APPROACH_SHARE[approach] * scale
    if weekday == 5:
        rate *= SATURDAY_FACTOR
    return rate


def _random_events(options: DemandOptions, rng: random.Random) -> tuple[set[int], list[Accident], list[Surge]]:
    rain, accidents, surges = set(options.rain_days), list(options.accidents), list(options.surges)
    for day in range(options.days):
        if rng.random() < options.rain_day_prob:
            rain.add(day)
        if rng.random() < options.accident_day_prob:
            accidents.append(Accident(day, rng.randint(7, 20), rng.choice((0, 15, 30, 45)),
                                      rng.choice("NSEW"), rng.choice((20, 30, 40))))
        if rng.random() < options.surge_day_prob:
            surges.append(Surge(day, rng.randint(17, 21), 1, rng.choice("NSEW"), round(rng.uniform(1.8, 2.8), 1)))
    return rain, accidents, surges


def build_plan(options: DemandOptions) -> DemandPlan:
    """Decide every flow, ambulance and event (deterministic for a given seed)."""
    rng = random.Random(options.seed)
    event_rng = random.Random(options.seed * 7919 + 1)
    rain, accidents, surges = _random_events(options, event_rng)
    plan = DemandPlan(rain_days=rain, accidents=accidents, surges=surges)

    for day in range(options.days):
        weekday = (options.start_weekday + day) % 7
        day_factor = max(0.5, rng.gauss(1.0, options.day_variation))
        for h in range(options.hours):
            hour = (options.start_hour + h) % 24
            begin = (day * options.hours + h) * 3600
            for approach in MOVEMENTS:
                noise = max(0.5, rng.gauss(1.0, options.hour_variation))
                total = hourly_rate(approach, hour, weekday=weekday, scale=options.scale) * day_factor * noise
                for s in surges:
                    if s.day == day and s.approach == approach and s.start_hour <= hour < s.start_hour + s.hours:
                        total *= s.factor
                for (movement, dest), share in zip(MOVEMENTS[approach].items(), TURN_SHARES):
                    per_hour = total * share
                    if per_hour < 1:
                        continue
                    plan.flows.append({
                        "id": f"d{day}_h{hour:02d}_{approach}_{movement}",
                        "type": "mixed_rain" if day in rain else "mixed",
                        "begin": begin, "end": begin + 3600,
                        "from": f"{approach}_in", "to": dest,
                        "probability": min(1.0, per_hour / 3600.0),
                    })

    total_seconds = options.days * options.hours * 3600
    if options.emergency_per_hour > 0:
        t = 0.0
        amb_rng = random.Random(options.seed * 31 + 7)
        while True:
            t += amb_rng.expovariate(options.emergency_per_hour / 3600.0)
            if t >= total_seconds - 300:
                break
            approach = amb_rng.choice("NSEW")
            movement = amb_rng.choices(("straight", "right", "left"), weights=TURN_SHARES)[0]
            plan.trips.append({"kind": "ambulance", "id": f"ambulance_{len(plan.trips)}", "type": "ambulance",
                               "depart": int(t), "from": f"{approach}_in", "to": MOVEMENTS[approach][movement]})

    for i, acc in enumerate(accidents):
        if acc.day >= options.days:
            continue
        offset_h = (acc.hour - options.start_hour) % 24
        if offset_h >= options.hours:
            continue
        depart = (acc.day * options.hours + offset_h) * 3600 + acc.minute * 60
        plan.trips.append({"kind": "accident", "id": f"accident_{i}", "type": "car", "depart": depart,
                           "from": f"{acc.approach}_in", "to": MOVEMENTS[acc.approach]["straight"],
                           "stop_lane": f"{acc.approach}_in_0", "duration": acc.minutes * 60})
    plan.trips.sort(key=lambda t: t["depart"])
    return plan


def build_flows(options: DemandOptions) -> list[dict[str, object]]:
    """Regular traffic flows only (kept for tests and quick checks)."""
    return build_plan(options).flows


def write_route_file(path: str | Path, options: DemandOptions) -> Path:
    """Write a SUMO ``.rou.xml`` file and return its path."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    plan = build_plan(options)
    entries: list[tuple[float, str]] = []
    for flow in plan.flows:
        entries.append((float(flow["begin"]),
            f'    <flow id={quoteattr(str(flow["id"]))} type="{flow["type"]}" '
            f'begin="{flow["begin"]}" end="{flow["end"]}" from="{flow["from"]}" to="{flow["to"]}" '
            f'probability="{flow["probability"]:.5f}" departLane="best" departSpeed="max"/>'))
    for trip in plan.trips:
        if trip["kind"] == "accident":
            xml = (f'    <trip id="{trip["id"]}" type="car" depart="{trip["depart"]}" from="{trip["from"]}" '
                   f'to="{trip["to"]}" departLane="0" departSpeed="max">\n'
                   f'        <stop lane="{trip["stop_lane"]}" endPos="-25" duration="{trip["duration"]}"/>\n'
                   f'    </trip>')
        else:
            xml = (f'    <trip id="{trip["id"]}" type="ambulance" depart="{trip["depart"]}" '
                   f'from="{trip["from"]}" to="{trip["to"]}" departLane="best" departSpeed="max"/>')
        entries.append((float(trip["depart"]), xml))
    entries.sort(key=lambda e: e[0])

    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             f"<!-- Generated by simulation/demand.py | {plan.describe()} -->",
             "<routes>"]
    if any(f["type"] == "mixed_rain" for f in plan.flows):
        lines.append(RAIN_VTYPES)
    lines += [xml for _, xml in entries]
    lines.append("</routes>")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination
