"""Rendering overlay ala Ultralytics/YOLO demo: box per kelas + label chip
berlatar warna berisi id, kelas, confidence, dan kecepatan."""

from __future__ import annotations

import cv2
import numpy as np

# BGR per kelas
CLASS_COLORS = {
    "car": (80, 200, 60),
    "motorcycle": (0, 200, 255),
    "bus": (0, 140, 255),
    "truck": (200, 80, 180),
    "bicycle": (255, 150, 60),
    "person": (255, 80, 120),
}
OVERSPEED_COLOR = (0, 0, 255)
STATUS_COLOR = {"LANCAR": (0, 200, 0), "PADAT": (0, 165, 255), "MACET": (0, 0, 255)}


def _label_chip(frame, text: str, x: int, y: int, color, font_scale=0.55):
    """Teks dengan latar penuh (chip) di atas titik (x, y)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
    y_top = max(0, y - th - baseline - 6)
    cv2.rectangle(frame, (x, y_top), (x + tw + 8, y_top + th + baseline + 6),
                  color, -1)
    # warna teks kontras terhadap kecerahan chip
    luma = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    text_color = (0, 0, 0) if luma > 150 else (255, 255, 255)
    cv2.putText(frame, text, (x + 4, y_top + th + 2), font, font_scale,
                text_color, 1, cv2.LINE_AA)


def draw_zones(frame, zones: dict, alpha: float = 0.12):
    """Gambar zona virtual (ROI, lajur, zona larangan) semi-transparan."""
    overlay = frame.copy()
    def poly(points, color):
        pts = np.array(points, dtype=np.int32)
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(frame, [pts], True, color, 2)

    if zones.get("congestion_roi"):
        poly(zones["congestion_roi"], (200, 200, 0))
    for lane in zones.get("lanes", []):
        poly(lane["polygon"], (120, 180, 120))
    for z in zones.get("restricted_zones", []):
        poly(z["polygon"], (0, 0, 200))
    for z in zones.get("busway_zones", []):
        poly(z["polygon"], (200, 100, 0))
    if zones.get("stop_line"):
        p1, p2 = zones["stop_line"]["p1"], zones["stop_line"]["p2"]
        cv2.line(frame, tuple(p1), tuple(p2), (0, 0, 255), 3)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_tracks(frame, tracks, speeds: dict, limit_kmh: float):
    for tr in tracks:
        x1, y1, x2, y2 = (int(v) for v in tr.bbox)
        v = speeds.get(tr.track_id, 0.0)
        over = v > limit_kmh
        color = OVERSPEED_COLOR if over else \
            CLASS_COLORS.get(tr.class_name, (0, 200, 60))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"#{tr.track_id} {tr.class_name} {tr.confidence:.2f}"
        if v >= 1:
            label += f" | {v:.0f}km/h"
        _label_chip(frame, label, x1, y1, color)


def draw_status_panel(frame, status, extra: str = ""):
    """Panel gelap semi-transparan kiri-atas berisi status kemacetan."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (470, 88), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    color = STATUS_COLOR.get(status.status, (255, 255, 255))
    cv2.putText(frame, status.status, (24, 48), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, color, 2, cv2.LINE_AA)
    cv2.putText(frame,
                f"kendaraan: {status.vehicle_count}   "
                f"v-rata: {status.mean_speed_kmh} km/h",
                (24, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (230, 230, 230), 1, cv2.LINE_AA)
    if extra:
        cv2.putText(frame, extra, (250, 48), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (180, 180, 180), 1, cv2.LINE_AA)


def render(frame, tracks, speeds, status, limit_kmh, zones=None,
           show_zones: bool = False, extra: str = ""):
    if show_zones and zones:
        draw_zones(frame, zones)
    draw_tracks(frame, tracks, speeds, limit_kmh)
    draw_status_panel(frame, status, extra)
    return frame
