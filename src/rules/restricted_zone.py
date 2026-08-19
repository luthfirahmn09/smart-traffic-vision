"""Dua aturan berbasis zona:
- NoStoppingRule : berhenti/parkir terlalu lama di zona larangan.
- BuswayRule     : kendaraan non-bus masuk jalur khusus busway.
"""

from __future__ import annotations

from src.rules.base import FrameContext, Rule, Violation
from src.utils.geometry import point_in_polygon


class NoStoppingRule(Rule):
    name = "no_stopping"

    def __init__(self, zones: list[dict], max_stop_seconds: float = 10.0,
                 stop_speed_kmh: float = 3.0):
        self.zones = zones
        self.max_stop = max_stop_seconds
        self.stop_speed = stop_speed_kmh
        # (track_id, zone_name) -> waktu mulai berhenti
        self._stopped_since: dict[tuple[int, str], float] = {}
        self._flagged: set[tuple[int, str]] = set()

    def check(self, ctx: FrameContext) -> list[Violation]:
        violations = []
        for tr in ctx.tracks:
            speed = ctx.speeds.get(tr.track_id, 0.0)
            for zone in self.zones:
                key = (tr.track_id, zone["name"])
                inside = point_in_polygon(tr.anchor, zone["polygon"])
                if not inside or speed > self.stop_speed:
                    self._stopped_since.pop(key, None)
                    continue
                start = self._stopped_since.setdefault(key, ctx.timestamp)
                duration = ctx.timestamp - start
                if duration >= self.max_stop and key not in self._flagged:
                    self._flagged.add(key)
                    violations.append(Violation(
                        rule=self.name,
                        track_id=tr.track_id,
                        class_name=tr.class_name,
                        timestamp=ctx.timestamp,
                        detail=f"berhenti {duration:.0f}s di {zone['name']}",
                        bbox=tr.bbox,
                    ))
        return violations


class BuswayRule(Rule):
    name = "busway"

    def __init__(self, zones: list[dict], allowed_classes: list[str]):
        self.zones = zones
        self.allowed = set(allowed_classes)
        self._flagged: set[tuple[int, str]] = set()

    def check(self, ctx: FrameContext) -> list[Violation]:
        violations = []
        for tr in ctx.tracks:
            if tr.class_name in self.allowed:
                continue
            for zone in self.zones:
                key = (tr.track_id, zone["name"])
                if key in self._flagged:
                    continue
                if point_in_polygon(tr.anchor, zone["polygon"]):
                    self._flagged.add(key)
                    violations.append(Violation(
                        rule=self.name,
                        track_id=tr.track_id,
                        class_name=tr.class_name,
                        timestamp=ctx.timestamp,
                        detail=f"{tr.class_name} masuk {zone['name']}",
                        bbox=tr.bbox,
                    ))
        return violations
