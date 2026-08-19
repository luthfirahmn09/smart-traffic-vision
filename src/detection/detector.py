"""Deteksi + tracking kendaraan memakai Ultralytics YOLO dengan ByteTrack built-in.

Deteksi dan tracking digabung di satu modul karena ultralytics menyediakan
`model.track()` yang sudah menjalankan ByteTrack secara internal (persist antar frame).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO


@dataclass
class Track:
    track_id: int
    class_name: str
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 (pixel)
    confidence: float

    @property
    def anchor(self) -> tuple[float, float]:
        """Titik kontak kendaraan dengan jalan (bottom-center bbox) —
        titik ini yang diproyeksikan ke ground plane untuk speed estimation."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class VehicleTracker:
    def __init__(self, weights: str, class_map: dict[int, str],
                 confidence: float = 0.35, tracker: str = "bytetrack.yaml",
                 imgsz: int = 640, device: str | None = None):
        self.model = YOLO(weights)
        self.class_map = class_map
        self.confidence = confidence
        self.tracker = tracker
        self.imgsz = imgsz
        self.device = device

    def update(self, frame: np.ndarray) -> list[Track]:
        results = self.model.track(
            frame,
            persist=True,
            tracker=self.tracker,
            conf=self.confidence,
            classes=list(self.class_map.keys()),
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        tracks: list[Track] = []
        boxes = results[0].boxes
        if boxes is None or boxes.id is None:
            return tracks
        for box, tid, cls, conf in zip(
            boxes.xyxy.cpu().numpy(),
            boxes.id.cpu().numpy().astype(int),
            boxes.cls.cpu().numpy().astype(int),
            boxes.conf.cpu().numpy(),
        ):
            tracks.append(Track(
                track_id=int(tid),
                class_name=self.class_map.get(int(cls), str(cls)),
                bbox=tuple(float(v) for v in box),
                confidence=float(conf),
            ))
        return tracks
