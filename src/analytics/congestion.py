"""Klasifikasi status lalu lintas: LANCAR / PADAT / MACET
berdasarkan jumlah kendaraan di ROI dan kecepatan rata-rata."""

from __future__ import annotations

from dataclasses import dataclass

from src.utils.geometry import point_in_polygon


@dataclass
class CongestionStatus:
    status: str            # LANCAR | PADAT | MACET
    vehicle_count: int
    mean_speed_kmh: float


class CongestionAnalyzer:
    def __init__(self, roi_polygon: list[list[float]],
                 padat_min_vehicles: int = 8,
                 macet_min_vehicles: int = 15,
                 padat_max_speed_kmh: float = 25.0,
                 macet_max_speed_kmh: float = 10.0):
        self.roi = roi_polygon
        self.padat_n = padat_min_vehicles
        self.macet_n = macet_min_vehicles
        self.padat_v = padat_max_speed_kmh
        self.macet_v = macet_max_speed_kmh

    def update(self, tracks, speeds: dict[int, float]) -> CongestionStatus:
        in_roi = [tr for tr in tracks if point_in_polygon(tr.anchor, self.roi)]
        count = len(in_roi)
        moving = [speeds.get(tr.track_id, 0.0) for tr in in_roi]
        mean_speed = sum(moving) / len(moving) if moving else 0.0

        if count >= self.macet_n and mean_speed <= self.macet_v:
            status = "MACET"
        elif count >= self.padat_n and mean_speed <= self.padat_v:
            status = "PADAT"
        else:
            status = "LANCAR"
        return CongestionStatus(status, count, round(mean_speed, 1))
