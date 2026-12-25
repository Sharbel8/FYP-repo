"""Traffic-light control strategies.

Four controllers are compared in the project:

1. ``fixed``    - classic fixed-time plan (30 s green each way). The baseline.
2. ``actuated`` - SUMO's built-in vehicle-actuated control (extends green while
                  cars keep arriving). A standard industry benchmark.
3. ``adaptive`` - our rule-based smart controller: looks at live queues and
                  gives green to the side that needs it most.
4. ``ml``       - adaptive + machine learning: the demand model predicts how
                  many cars will arrive next, and the congestion model predicts
                  which side is about to become congested.

Any controller can be wrapped in :class:`EmergencyPriority` so ambulances get
green early. By default the "smart" lights (adaptive, ml) have it and the
ordinary lights (fixed, actuated) do not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from simulation.collector import SumoCollector

CONTROLLER_NAMES = ("fixed", "actuated", "adaptive", "ml")
HOLD = 10_000  # "very long" phase duration: we decide when to switch, not SUMO


class Controller:
    """Base class. ``step`` is called once per simulation second."""

    name = "base"
    program_id = "fixed"

    def __init__(self, conn: Any, tls_id: str) -> None:
        self.conn = conn
        self.tls_id = tls_id

    def setup(self) -> None:
        self.conn.trafficlight.setProgram(self.tls_id, self.program_id)

    def step(self, sim_time: float, collector: SumoCollector) -> None:  # noqa: ARG002
        """Default: let SUMO run the program as written."""


class FixedTimeController(Controller):
    name = "fixed"
    program_id = "fixed"


class ActuatedController(Controller):
    name = "actuated"
    program_id = "actuated"


@dataclass
class AdaptiveParams:
    min_green: int = 8
    max_green: int = 60
    queue_margin: int = 2
    queue_ratio: float = 2.0
    lookahead_s: float = 15.0


class AdaptiveController(Controller):
    """
    Queue-based adaptive control (decides every second). It compares STOPPED
    cars with stopped cars, so slow-moving traffic (rain, a jam) does not keep
    a green going for nothing:

    - keep green at least ``min_green`` seconds (safety / pedestrians)
    - switch when the green side's queue has cleared and someone waits on red
    - switch when the red side's queue is at least ``queue_ratio`` x the green
      side's queue + ``queue_margin`` cars
    - always switch after ``max_green`` seconds so nobody waits forever
    """

    name = "adaptive"
    program_id = "fixed"

    def __init__(
        self,
        conn: Any,
        tls_id: str,
        green_phases: dict[int, tuple[str, ...]],
        params: AdaptiveParams | None = None,
    ) -> None:
        super().__init__(conn, tls_id)
        self.green_phases = green_phases
        self.params = params or AdaptiveParams()
        self._last_phase: int | None = None
        self._green_start = 0.0

    # Extra demand hooks (overridden by the ML controller)
    def extra_demand(self, approach: str) -> float:  # noqa: ARG002
        return 0.0

    def green_extra_demand(self, approach: str) -> float:
        return self.extra_demand(approach)

    def max_green_for(self, served: tuple[str, ...], waiting: tuple[str, ...]) -> int:  # noqa: ARG002
        return self.params.max_green

    def step(self, sim_time: float, collector: SumoCollector) -> None:
        phase = collector.phase
        if phase not in self.green_phases:
            self._last_phase = phase
            return  # yellow: SUMO finishes it and moves to the next green
        if phase != self._last_phase:
            self._last_phase = phase
            self._green_start = sim_time
            self.conn.trafficlight.setPhaseDuration(self.tls_id, HOLD)
            return

        elapsed = sim_time - self._green_start
        served = self.green_phases[phase]
        waiting = tuple(a for group in self.green_phases.values() for a in group if a not in served)
        live = collector.live
        green_queue = sum(live[a].halting for a in served)
        green_demand = green_queue + sum(self.green_extra_demand(a) for a in served)
        red_queue = sum(live[a].halting + self.extra_demand(a) for a in waiting)

        if elapsed < self.params.min_green or red_queue < 1:
            return
        switch = (
            elapsed >= self.max_green_for(served, waiting)
            or green_queue == 0                                   # queue cleared
            or red_queue >= self.params.queue_ratio * green_demand + self.params.queue_margin
        )
        if switch:
            # next phase in the program is this green's yellow
            self.conn.trafficlight.setPhase(self.tls_id, phase + 1)


class MLController(AdaptiveController):
    """
    Adaptive control that also uses the two trained ML models.

    The runner feeds every finished window to ``predictor``; this controller
    reads its latest forecasts:
    - predicted arrivals are added to the waiting (red) side's demand (look-ahead)
    - a side predicted to be "high" congestion gets a longer maximum green
    """

    name = "ml"

    def __init__(
        self,
        conn: Any,
        tls_id: str,
        green_phases: dict[int, tuple[str, ...]],
        *,
        predictor: Any,
        window_seconds: int,
        params: AdaptiveParams | None = None,
    ) -> None:
        super().__init__(conn, tls_id, green_phases, params)
        self.predictor = predictor
        self.window_seconds = window_seconds

    def extra_demand(self, approach: str) -> float:
        # vehicles expected to arrive on a RED road during the next few seconds
        per_second = self.predictor.predicted_arrivals(approach) / self.window_seconds
        return per_second * self.params.lookahead_s

    def green_extra_demand(self, approach: str) -> float:  # noqa: ARG002
        # Predicted arrivals are not used to hold a green: in slow traffic (rain)
        # that kept greens too long. They only help the waiting side get its turn.
        return 0.0

    def max_green_for(self, served: tuple[str, ...], waiting: tuple[str, ...]) -> int:
        served_high = any(self.predictor.predicted_label(a) == "high" for a in served)
        waiting_high = any(self.predictor.predicted_label(a) == "high" for a in waiting)
        if served_high and not waiting_high:
            return self.params.max_green + 20   # give the jammed side longer
        if waiting_high and not served_high:
            return max(self.params.min_green + 10, self.params.max_green - 20)
        return self.params.max_green


class EmergencyPriority(Controller):
    """
    Wraps any controller and gives ambulances priority ("signal pre-emption").

    While an ambulance is on an approach road:
    - if its road is already green  -> keep it green until the ambulance has passed
    - if the other road is green    -> end that green now (yellow, then switch)
    - during yellow                 -> let it finish; the next green is held if needed
    When no ambulance is approaching, the wrapped controller runs normally.
    """

    KEEP_S = 5  # green is extended in small steps while the ambulance approaches

    def __init__(self, base: Controller, green_phases: dict[int, tuple[str, ...]]) -> None:
        super().__init__(base.conn, base.tls_id)
        self.base = base
        self.name = f"{base.name}+priority"
        self.green_phases = green_phases
        self.phase_for = {a: phase for phase, group in green_phases.items() for a in group}
        self.preemptions = 0
        self._active = False

    def setup(self) -> None:
        self.base.setup()

    def step(self, sim_time: float, collector: SumoCollector) -> None:
        waiting = [a for a, live in collector.live.items() if live.emergency]
        if not waiting:
            if self._active:
                self._active = False
                if hasattr(self.base, "_last_phase"):
                    self.base._last_phase = None  # adaptive: treat the current green as fresh
            self.base.step(sim_time, collector)
            return
        if not self._active:
            self._active = True
            self.preemptions += 1
        # serve the approach whose ambulance is closest to the junction (most vehicles ahead = queue)
        target_phase = self.phase_for[waiting[0]]
        phase = collector.phase
        if phase == target_phase:
            self.conn.trafficlight.setPhaseDuration(self.tls_id, self.KEEP_S)
        elif phase in self.green_phases:
            self.conn.trafficlight.setPhase(self.tls_id, phase + 1)  # its yellow
        # yellow: nothing to do, SUMO moves on by itself
