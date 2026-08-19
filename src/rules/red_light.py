"""Pelanggaran menerobos lampu merah: kendaraan memotong stop line saat lampu merah."""

from __future__ import annotations

import numpy as np

from src.rules.base import FrameContext, Rule, Violation
from src.utils.geometry import crossed_line


class TrafficLightHSV:
    """Estimasi state lampu dari warna dominan di ROI lampu (x1, y1, x2, y2).

    Baseline sederhana; untuk produksi lebih andal integrasi langsung ke
    kontroler APILL (Alat Pemberi Isyarat Lalu Lintas) jika tersedia.
    """

    def __init__(self, roi: list[int]):
        self.roi = roi

    def state(self, frame_bgr: np.ndarray) -> str:
        import cv2
        x1, y1, x2, y2 = self.roi
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return "unknown"
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # merah ada di dua ujung rentang hue
        red = cv2.inRange(hsv, (0, 100, 100), (10, 255, 255)) | \
              cv2.inRange(hsv, (160, 100, 100), (180, 255, 255))
        green = cv2.inRange(hsv, (40, 80, 80), (90, 255, 255))
        yellow = cv2.inRange(hsv, (15, 100, 100), (35, 255, 255))
        counts = {"red": int(red.sum()), "green": int(green.sum()),
                  "yellow": int(yellow.sum())}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else "unknown"


class RedLightRule(Rule):
    name = "red_light"

    def __init__(self, stop_line: dict):
        self.p1 = tuple(stop_line["p1"])
        self.p2 = tuple(stop_line["p2"])
        self._prev_anchor: dict[int, tuple[float, float]] = {}

    def check(self, ctx: FrameContext) -> list[Violation]:
        violations = []
        for tr in ctx.tracks:
            prev = self._prev_anchor.get(tr.track_id)
            curr = tr.anchor
            if (prev is not None
                    and ctx.traffic_light_state == "red"
                    and crossed_line(prev, curr, self.p1, self.p2)):
                violations.append(Violation(
                    rule=self.name,
                    track_id=tr.track_id,
                    class_name=tr.class_name,
                    timestamp=ctx.timestamp,
                    detail="memotong stop line saat lampu merah",
                    bbox=tr.bbox,
                ))
            self._prev_anchor[tr.track_id] = curr
        return violations
