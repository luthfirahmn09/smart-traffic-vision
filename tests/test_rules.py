from src.rules.base import FrameContext
from src.rules.engine import RulesEngine
from src.rules.red_light import RedLightRule
from src.rules.restricted_zone import BuswayRule
from src.rules.wrong_way import WrongWayRule
from tests.conftest import FakeTrack

STOP_LINE = {"p1": [0, 500], "p2": [1000, 500]}


def _ctx(tracks, t, light="red", speeds=None):
    return FrameContext(timestamp=t, tracks=tracks,
                        speeds=speeds or {}, traffic_light_state=light)


def test_red_light_violation_on_crossing():
    rule = RedLightRule(STOP_LINE)
    below = FakeTrack(1, "car", (100, 540, 160, 600))   # sebelum garis
    above = FakeTrack(1, "car", (100, 400, 160, 460))   # sesudah garis
    assert rule.check(_ctx([below], 0.0)) == []
    violations = rule.check(_ctx([above], 0.1))
    assert len(violations) == 1
    assert violations[0].rule == "red_light"


def test_no_violation_when_light_green():
    rule = RedLightRule(STOP_LINE)
    rule.check(_ctx([FakeTrack(1, "car", (100, 540, 160, 600))], 0.0, light="green"))
    violations = rule.check(_ctx([FakeTrack(1, "car", (100, 400, 160, 460))], 0.1,
                                 light="green"))
    assert violations == []


def test_wrong_way_detected():
    lanes = [{"name": "utara", "polygon": [[0, 0], [1000, 0], [1000, 1000], [0, 1000]],
              "direction": [0, -1]}]  # arus normal: ke atas (y mengecil)
    rule = WrongWayRule(lanes, min_speed_kmh=5, dot_threshold=-0.5, window_points=5)
    violations = []
    for i in range(6):
        # bergerak ke bawah (y membesar) = melawan arus
        tr = FakeTrack(3, "motorcycle", (100, 100 + i * 20, 140, 140 + i * 20))
        violations += rule.check(_ctx([tr], i * 0.1, speeds={3: 30.0}))
    assert len(violations) == 1
    assert violations[0].rule == "wrong_way"


def test_busway_flags_non_bus_only():
    zones = [{"name": "busway", "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]]}]
    rule = BuswayRule(zones, allowed_classes=["bus"])
    car = FakeTrack(1, "car", (40, 40, 60, 60))
    bus = FakeTrack(2, "bus", (40, 40, 60, 60))
    violations = rule.check(_ctx([car, bus], 0.0))
    assert [v.track_id for v in violations] == [1]


def test_engine_cooldown_suppresses_duplicates():
    zones = [{"name": "busway", "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]]}]
    # dua instance rule agar pelanggaran sama muncul dua kali beruntun
    engine = RulesEngine([BuswayRule(zones, ["bus"]), BuswayRule(zones, ["bus"])],
                         cooldown_seconds=10)
    car = FakeTrack(1, "car", (40, 40, 60, 60))
    emitted = engine.process(_ctx([car], 0.0))
    assert len(emitted) == 1  # duplikat kedua ditekan oleh cooldown
