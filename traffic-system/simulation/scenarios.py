"""Named test scenarios used to compare the traffic-light controllers.

Each scenario uses a seed (2026) that was NOT used to build the training
dataset, so the ML controller is tested on traffic it has never seen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from simulation.demand import Accident, DemandOptions, Surge

TEST_SEED = 2026


@dataclass(frozen=True)
class Scenario:
    name: str
    title: str
    description: str
    start_hour: int
    hours: int
    weekday: int = 0                  # 0 = Monday ... 6 = Sunday
    demand: dict = field(default_factory=dict)   # extra DemandOptions fields
    priority_variants: bool = False   # run every controller with AND without ambulance priority

    def demand_options(self, *, seed: int = TEST_SEED, scale: float = 1.0) -> DemandOptions:
        return DemandOptions(start_hour=self.start_hour, hours=self.hours, start_weekday=self.weekday,
                             seed=seed, scale=scale, **self.demand)


SCENARIOS: dict[str, Scenario] = {s.name: s for s in (
    Scenario("weekday", "Normal weekday (24 h)",
             "A full Monday: quiet night, morning and evening rush hours. About one ambulance per hour.",
             0, 24, 0, {"emergency_per_hour": 1.0}),
    Scenario("rush_hour", "Morning rush hour",
             "Monday 07:00-10:00, the busiest weekday period.",
             7, 3, 0),
    Scenario("sunday", "Busy Sunday (24 h)",
             "Sunday is the busiest day: heavy traffic from late morning until late evening.",
             0, 24, 6, {"emergency_per_hour": 1.0}),
    Scenario("ambulance", "Ambulances in rush hour",
             "Monday 07:00-10:00 with about 8 ambulances per hour. Every light is run with and "
             "without ambulance priority to measure the time saved.",
             7, 3, 0, {"emergency_per_hour": 8.0}, priority_variants=True),
    Scenario("accident", "Accident blocks a lane",
             "Monday 07:00-10:00. At 07:30 a crashed car blocks the right lane of the North road for 30 minutes.",
             7, 3, 0, {"accidents": (Accident(0, 7, 30, "N", 30),)}),
    Scenario("event_surge", "Event ends: traffic surge",
             "Monday 17:00-20:00. At 18:00 an event ends and the East road gets 2.5x its normal traffic for an hour.",
             17, 3, 0, {"surges": (Surge(0, 18, 1, "E", 2.5),)}),
    Scenario("rain", "Rainy rush hour",
             "Monday 07:00-10:00 in rain: drivers are slower and keep bigger gaps, so the junction serves fewer cars.",
             7, 3, 0, {"rain_days": (0,)}),
)}
