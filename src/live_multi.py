"""Live view multi-kamera dengan dropdown pemilih kamera.

Membaca registry config/cameras.yaml, menyajikan satu MJPEG live view yang
bisa diganti-ganti kameranya lewat dropdown di browser. Tiap kamera memakai
config-nya sendiri (model, kelas, kalibrasi). Kamera yang belum dikalibrasi
(mis. CCTV tol luar negeri) tetap jalan untuk deteksi + tracking + hitung
kendaraan; estimasi kecepatan otomatis dinonaktifkan.

Jalankan:
    python -m src.live_multi --serve 8090
    # buka http://localhost:8090, pilih kamera dari dropdown
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.analytics.congestion import CongestionAnalyzer, CongestionStatus
from src.calibration.homography import GroundPlane
from src.analytics.speed import SpeedEstimator
from src.detection.detector import VehicleTracker
from src.utils.enhance import NightEnhancer
from src.utils.video import LiveFrameGrabber
from src.visualization.mjpeg import MJPEGServer
from src.visualization.overlay import render


def message_frame(text: str, w: int = 960, h: int = 540):
    img = np.full((h, w, 3), 25, np.uint8)
    for i, line in enumerate(text.split("\n")):
        cv2.putText(img, line, (40, h // 2 - 20 + i * 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2, cv2.LINE_AA)
    return img


class CameraPipeline:
    """Satu pipeline deteksi untuk satu kamera, dibangun dari config-nya."""

    def __init__(self, cam: dict):
        self.cam = cam
        self.cfg = yaml.safe_load(Path(cam["config"]).read_text())
        m = self.cfg["model"]
        self.tracker = VehicleTracker(
            weights=m["weights"],
            class_map={int(k): v for k, v in m["classes"].items()},
            confidence=m["confidence"], tracker=m["tracker"],
            imgsz=m.get("imgsz", 640), device=m.get("device"),
        )
        self.zones = None
        self.speed = None
        self.congestion = None
        self.calibrated = False
        zf = self.cfg["camera"].get("zones_file")
        if zf and Path(zf).exists():
            self.zones = json.loads(Path(zf).read_text())
            if "homography" in self.zones:
                gp = GroundPlane(self.zones["homography"]["image_points"],
                                 self.zones["homography"]["world_points"])
                self.speed = SpeedEstimator(gp, self.cfg["speed"]["window_seconds"],
                                            self.cfg["speed"]["min_track_points"])
                self.calibrated = True
            if self.zones.get("congestion_roi"):
                c = self.cfg["congestion"]
                self.congestion = CongestionAnalyzer(
                    self.zones["congestion_roi"], c["padat_min_vehicles"],
                    c["macet_min_vehicles"], c["padat_max_speed_kmh"],
                    c["macet_max_speed_kmh"])
        self.enhancer = None
        e = self.cfg.get("enhance", {})
        if e.get("enabled"):
            self.enhancer = NightEnhancer(gamma=e.get("gamma", 0.6),
                                          clahe_clip=e.get("clahe_clip", 3.0))
        self.limit = self.cfg["speed"]["limit_kmh"]

    def process(self, frame, t: float):
        if self.enhancer:
            frame = self.enhancer.apply(frame)
        tracks = self.tracker.update(frame)
        speeds = self.speed.update(tracks, t) if self.speed else {}

        if self.congestion:
            status = self.congestion.update(tracks, speeds)
            extra = ""
        else:
            # belum dikalibrasi: klasifikasi berbasis jumlah saja (seluruh frame)
            c = self.cfg["congestion"]
            n = len(tracks)
            label = ("PADAT" if n >= c["macet_min_vehicles"]
                     else "RAMAI" if n >= c["padat_min_vehicles"] else "LANCAR")
            status = CongestionStatus(label, n, 0.0)
            extra = "tanpa kalibrasi - deteksi & hitung saja"
        return render(frame, tracks, speeds, status, self.limit,
                      zones=self.zones, show_zones=False, extra=extra)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default="config/cameras.yaml")
    parser.add_argument("--serve", type=int, default=8090)
    args = parser.parse_args()

    cameras = yaml.safe_load(Path(args.registry).read_text())["cameras"]
    by_id = {c["id"]: c for c in cameras}
    state = {"switch_to": None}
    lock = threading.Lock()

    def on_switch(cam_id):
        with lock:
            state["switch_to"] = cam_id

    server = MJPEGServer(
        port=args.serve,
        cameras=[{"id": c["id"], "name": c["name"]} for c in cameras],
        on_switch=on_switch, current_id=cameras[0]["id"],
    )
    server.start()
    print(f"[multi] buka http://localhost:{args.serve}/ lalu pilih kamera")

    def run_camera(cam) -> str | None:
        """Jalankan satu kamera sampai user pindah; return id kamera tujuan."""
        server.current_id = cam["id"]
        server.update(message_frame(f"Memuat model & stream:\n{cam['name']}"))
        try:
            pipe = CameraPipeline(cam)
        except Exception as exc:
            server.update(message_frame(f"Gagal memuat pipeline:\n{exc}"))
            return _wait_for_switch(cam["id"])

        grab = LiveFrameGrabber(cam["source"])
        start = time.time()
        try:
            while True:
                with lock:
                    nxt = state["switch_to"]
                    if nxt and nxt != cam["id"]:
                        state["switch_to"] = None
                        return nxt
                if not grab.is_ready():
                    server.update(message_frame(f"Menghubungkan...\n{cam['name']}"))
                    grab.wait_until_ready(1.0)
                    continue
                item = grab.next_frame(timeout=5.0)
                if item is None:
                    server.update(message_frame(f"Stream tidak merespons...\n{cam['name']}"))
                    continue
                frame, _ = item
                try:
                    out = pipe.process(frame, time.time() - start)
                except Exception as exc:
                    cv2.putText(frame, f"err: {exc}"[:60], (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    out = frame
                server.update(out)
        finally:
            grab.stop()

    def _wait_for_switch(current_id) -> str | None:
        while True:
            with lock:
                nxt = state["switch_to"]
                if nxt and nxt != current_id:
                    state["switch_to"] = None
                    return nxt
            time.sleep(0.3)

    current = cameras[0]
    try:
        while current is not None:
            nxt = run_camera(current)
            current = by_id.get(nxt) if nxt else None
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        print("[multi] berhenti.")


if __name__ == "__main__":
    main()
