"""Unit tests for the adaptive / ML signal logic using a fake SUMO connection."""

from __future__ import annotations

from types import SimpleNamespace

from simulation.collector import ApproachLive
from simulation.controllers import HOLD, AdaptiveController, AdaptiveParams, MLController

GREEN_PHASES = {0: ("N", "S"), 2: ("E", "W")}


class FakeTL:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def setPhaseDuration(self, tls, duration):  # noqa: N802
        self.calls.append(("duration", duration))

    def setPhase(self, tls, phase):  # noqa: N802
        self.calls.append(("phase", phase))

    def setProgram(self, tls, program):  # noqa: N802
        self.calls.append(("program", program))


def _collector(phase, **live):
    lv = {a: ApproachLive() for a in "NSEW"}
    for a, (veh, halt) in live.items():
        lv[a] = ApproachLive(vehicles=veh, halting=halt)
    return SimpleNamespace(phase=phase, live=lv)


def _controller(cls=AdaptiveController, **kw):
    tl = FakeTL()
    conn = SimpleNamespace(trafficlight=tl)
    params = AdaptiveParams(min_green=8, max_green=60, queue_margin=2, queue_ratio=2.0)
    if cls is MLController:
        ctrl = cls(conn, "C", GREEN_PHASES, params=params, window_seconds=60, **kw)
    else:
        ctrl = cls(conn, "C", GREEN_PHASES, params)
    return ctrl, tl


def test_holds_green_then_switches_when_side_road_queues() -> None:
    ctrl, tl = _controller()
    ctrl.step(0, _collector(0, N=(3, 0)))
    assert ("duration", HOLD) in tl.calls
    ctrl.step(5, _collector(0, N=(1, 0), E=(6, 6)))     # before min green: keep
    assert ("phase", 1) not in tl.calls
    ctrl.step(9, _collector(0, N=(1, 0), E=(6, 6)))     # after min green: switch to yellow
    assert ("phase", 1) in tl.calls


def test_keeps_green_while_main_road_busy() -> None:
    ctrl, tl = _controller()
    ctrl.step(0, _collector(0))
    ctrl.step(20, _collector(0, N=(12, 4), S=(8, 2), E=(2, 2)))
    assert ("phase", 1) not in tl.calls


def test_max_green_forces_switch() -> None:
    ctrl, tl = _controller()
    ctrl.step(0, _collector(0))
    ctrl.step(61, _collector(0, N=(20, 5), E=(1, 1)))
    assert ("phase", 1) in tl.calls


def test_no_switch_when_nobody_waits() -> None:
    ctrl, tl = _controller()
    ctrl.step(0, _collector(2))
    ctrl.step(30, _collector(2))
    assert ("phase", 3) not in tl.calls


def test_ml_controller_uses_predictions() -> None:
    predictor = SimpleNamespace(predicted_arrivals=lambda a: 20.0 if a in "NS" else 0.0,
                                predicted_label=lambda a: "high" if a == "N" else "low")
    ctrl, tl = _controller(MLController, predictor=predictor)
    assert ctrl.extra_demand("N") == 20.0 / 60 * ctrl.params.lookahead_s
    assert ctrl.max_green_for(("N", "S"), ("E", "W")) == 80
    assert ctrl.max_green_for(("E", "W"), ("N", "S")) == 40


def _live_with_ambulance(phase, approach):
    col = _collector(phase, N=(4, 2), E=(4, 2))
    col.live[approach] = ApproachLive(vehicles=4, halting=2, emergency=("ambulance_0",))
    return col


def test_ambulance_on_red_road_ends_other_green() -> None:
    from simulation.controllers import EmergencyPriority, FixedTimeController

    tl = FakeTL()
    ctrl = EmergencyPriority(FixedTimeController(SimpleNamespace(trafficlight=tl), "C"), GREEN_PHASES)
    ctrl.step(0, _live_with_ambulance(0, "E"))      # NS green, ambulance on East
    assert ("phase", 1) in tl.calls and ctrl.preemptions == 1
    ctrl.step(5, _live_with_ambulance(2, "E"))      # now EW green: keep it
    assert ("duration", EmergencyPriority.KEEP_S) in tl.calls
    assert ctrl.preemptions == 1 and ctrl.name == "fixed+priority"


def test_priority_hands_back_control() -> None:
    from simulation.controllers import EmergencyPriority

    base, tl = _controller()
    ctrl = EmergencyPriority(base, GREEN_PHASES)
    ctrl.step(0, _live_with_ambulance(0, "N"))
    ctrl.step(1, _collector(0, N=(3, 0)))           # ambulance gone: adaptive takes over
    assert ("duration", HOLD) in tl.calls


def test_slow_moving_traffic_does_not_hold_green() -> None:
    """Rain: many slow cars on the green road but few stopped; a long queue on red -> switch."""
    ctrl, tl = _controller()
    ctrl.step(0, _collector(0))
    ctrl.step(20, _collector(0, N=(25, 2), S=(20, 1), E=(9, 9)))
    assert ("phase", 1) in tl.calls
