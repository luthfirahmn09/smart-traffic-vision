"""Pelanggaran melawan arus: arah gerak kendaraan berlawanan dengan arah lajur."""

from __future__ import annotations

from collections import deque

from src.rules.base import FrameContext, Rule, Violation
from src.utils.geometry import dot, normalize, point_in_polygon


class WrongWayRule(Rule):
    name = "wrong_way"

    def __init__(self, lanes: list[dict], min_speed_kmh: float = 5.0,
                 dot_threshold: float = -0.5, window_points: int = 10):
        self.lanes = [
            {"name": l["name"], "polygon": l["polygon"],
             "direction": normalize(tuple(l["direction"]))}
            for l in lanes
        ]
        self.min_speed = min_speed_kmh
        self.dot_threshold = dot_threshold
        self.window = window_points
        self._positions: dict[int, deque] = {}
        self._already_flagged: set[int] = set()

    def check(self, ctx: FrameContext) -> list[Violation]:
        violations = []
        for tr in ctx.tracks:
            pos = self._positions.setdefault(tr.track_id, deque(maxlen=self.window))
            pos.append(tr.anchor)
            if (len(pos) < self.window
                    or tr.track_id in self._already_flagged
                    or ctx.speeds.get(tr.track_id, 0.0) < self.min_speed):
                continue

            lane = self._lane_of(tr.anchor)
            if lane is None:
                continue

            motion = normalize((pos[-1][0] - pos[0][0], pos[-1][1] - pos[0][1]))
            if dot(motion, lane["direction"]) < self.dot_threshold:
                self._already_flagged.add(tr.track_id)
                violations.append(Violation(
                    rule=self.name,
                    track_id=tr.track_id,
                    class_name=tr.class_name,
                    timestamp=ctx.timestamp,
                    detail=f"melawan arus di {lane['name']}",
                    bbox=tr.bbox,
                ))
        return violations

    def _lane_of(self, point):
        for lane in self.lanes:
            if point_in_polygon(point, lane["polygon"]):
                return lane
        return None
