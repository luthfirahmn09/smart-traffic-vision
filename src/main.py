"""Pipeline utama: video -> deteksi+tracking -> speed -> congestion/accident/rules -> alert.

Cara pakai:
    python -m src.main --source data/videos/cam01.mp4
    # live stream (RTSP/HLS): pakai --live (timestamp wall-clock) dan --stride
    # agar pemrosesan tidak tertinggal dari stream
    python -m src.main --live --stride 3 --config config/config_ct01.yaml \
        --source "https://its.binamarga.pu.go.id:8989/play/hls/CT-01/index.m3u8"
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.alerting.alerts import AlertSink
from src.analytics.accident import AccidentDetector
from src.analytics.congestion import CongestionAnalyzer
from src.analytics.speed import SpeedEstimator
from src.analytics.stabilize import TrackStabilizer
from src.utils.geometry import point_in_polygon
from src.calibration.homography import GroundPlane
from src.detection.detector import VehicleTracker
from src.rules.base import FrameContext
from src.rules.engine import RulesEngine
from src.rules.red_light import RedLightRule, TrafficLightHSV
from src.rules.restricted_zone import BuswayRule, NoStoppingRule
from src.rules.wrong_way import WrongWayRule
from src.utils.enhance import NightEnhancer
from src.utils.video import LiveFrameGrabber
from src.visualization.mjpeg import MJPEGServer
from src.visualization.overlay import render


def build_pipeline(cfg: dict, zones: dict):
    gp = GroundPlane(zones["homography"]["image_points"],
                     zones["homography"]["world_points"])
    tracker = VehicleTracker(
        weights=cfg["model"]["weights"],
        class_map={int(k): v for k, v in cfg["model"]["classes"].items()},
        confidence=cfg["model"]["confidence"],
        tracker=cfg["model"]["tracker"],
        imgsz=cfg["model"].get("imgsz", 640),
        device=cfg["model"].get("device"),
    )
    speed = SpeedEstimator(gp, cfg["speed"]["window_seconds"],
                           cfg["speed"]["min_track_points"])
    congestion = CongestionAnalyzer(
        zones["congestion_roi"],
        cfg["congestion"]["padat_min_vehicles"],
        cfg["congestion"]["macet_min_vehicles"],
        cfg["congestion"]["padat_max_speed_kmh"],
        cfg["congestion"]["macet_max_speed_kmh"],
    )
    accident = AccidentDetector(**cfg["accident"])

    rules = []
    r = cfg["rules"]
    if r["red_light"]["enabled"] and "stop_line" in zones:
        rules.append(RedLightRule(zones["stop_line"]))
    if r["wrong_way"]["enabled"] and zones.get("lanes"):
        rules.append(WrongWayRule(zones["lanes"],
                                  r["wrong_way"]["min_speed_kmh"],
                                  r["wrong_way"]["dot_threshold"]))
    if r["restricted_zone"]["enabled"] and zones.get("restricted_zones"):
        rules.append(NoStoppingRule(zones["restricted_zones"],
                                    r["restricted_zone"]["max_stop_seconds"],
                                    r["restricted_zone"]["stop_speed_kmh"]))
    if r["busway"]["enabled"] and zones.get("busway_zones"):
        rules.append(BuswayRule(zones["busway_zones"], r["busway"]["allowed_classes"]))
    engine = RulesEngine(rules, cfg["alerting"]["cooldown_seconds"])

    light = None
    if r["red_light"]["enabled"] and r["red_light"]["light_mode"] == "hsv" \
            and "traffic_light_roi" in zones:
        light = TrafficLightHSV(zones["traffic_light_roi"])

    return tracker, speed, congestion, accident, engine, light


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True,
                        help="Path video / index webcam / URL RTSP/HLS")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--live", action="store_true",
                        help="Sumber live stream: pakai wall-clock sebagai timestamp")
    parser.add_argument("--stride", type=int, default=1,
                        help="Proses 1 dari N frame (mode file; di mode --live "
                             "frame di-skip otomatis mengikuti laju inferensi)")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Berhenti setelah N frame diproses (0 = tanpa batas)")
    parser.add_argument("--serve", type=int, default=0, metavar="PORT",
                        help="Live view MJPEG di browser (http://localhost:PORT)")
    parser.add_argument("--show-zones", action="store_true",
                        help="Gambar zona virtual (ROI/lajur) di overlay")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    zones = json.loads(Path(cfg["camera"]["zones_file"]).read_text())

    live_view = None
    if args.serve:
        live_view = MJPEGServer(port=args.serve)
        live_view.start()

    tracker, speed, congestion, accident, engine, light = build_pipeline(cfg, zones)
    sink = AlertSink(cfg["alerting"]["events_dir"], cfg["alerting"]["snapshots_dir"],
                     cfg["camera"]["id"], cfg["alerting"]["webhook_url"])

    source = int(args.source) if args.source.isdigit() else args.source
    grabber = None
    cap = None
    if args.live:
        # thread pembaca terpisah: download segmen HLS tidak memblokir inferensi,
        # dan kita selalu memproses frame TERBARU (tidak pernah tertinggal)
        grabber = LiveFrameGrabber(source)
        if not grabber.wait_until_ready(30):
            raise SystemExit(f"Tidak bisa membuka source: {args.source}")
        fps = cfg["camera"]["fps_override"] or grabber.fps or 25.0
        width, height = grabber.width, grabber.height
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise SystemExit(f"Tidak bisa membuka source: {args.source}")
        fps = cfg["camera"]["fps_override"] or cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    enhancer = None
    enh_cfg = cfg.get("enhance", {})
    if enh_cfg.get("enabled"):
        enhancer = NightEnhancer(gamma=enh_cfg.get("gamma", 0.6),
                                 clahe_clip=enh_cfg.get("clahe_clip", 3.0))

    writer = None
    if cfg["output"]["save_video"]:
        out_dir = Path(cfg["output"]["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        # live: frame ditulis sesuai laju inferensi (~10 fps); file: fps/stride
        writer_fps = 10.0 if args.live else max(1.0, fps / args.stride)
        out_path = out_dir / f"{cfg['camera']['id']}_annotated.mp4"
        # avc1 = H.264, bisa diputar langsung di browser; mp4v hanya fallback
        for fourcc in ("avc1", "mp4v"):
            writer = cv2.VideoWriter(str(out_path),
                                     cv2.VideoWriter_fourcc(*fourcc),
                                     writer_fps, (width, height))
            if writer.isOpened():
                break

    frame_idx = 0
    processed = 0
    start_wall = time.time()
    manual_state = cfg["rules"]["red_light"]["manual_state"]
    last_status = None
    # area deteksi (opsional): hanya kendaraan di dalam poligon ini yg dihitung/digambar
    detection_roi = zones.get("detection_roi")
    # peredam kedip untuk tampilan (analitik tetap pakai track asli)
    stabilizer = TrackStabilizer(min_hits=2, coast_frames=6)
    try:
        while True:
            if grabber:
                item = grabber.next_frame(timeout=20.0)
                if item is None:
                    print("[grabber] tidak ada frame baru 20s, berhenti.")
                    break
                frame, frame_idx = item
                t = time.time() - start_wall
            else:
                ok = cap.grab()
                if not ok:
                    break
                frame_idx += 1
                if (frame_idx - 1) % args.stride != 0:
                    continue  # frame di-skip: grab() saja tanpa decode penuh
                ok, frame = cap.retrieve()
                if not ok:
                    break
                t = frame_idx / fps
            processed += 1
            if enhancer:
                frame = enhancer.apply(frame)

            tracks = tracker.update(frame)
            if detection_roi:
                tracks = [tr for tr in tracks
                          if point_in_polygon(tr.anchor, detection_roi)]
            speeds = speed.update(tracks, t)
            status = congestion.update(tracks, speeds)
            light_state = light.state(frame) if light else manual_state

            # transisi status kemacetan -> event
            if last_status is not None and status.status != last_status:
                sink.emit("congestion", {"from": last_status, "to": status.status,
                                         "count": status.vehicle_count,
                                         "mean_speed_kmh": status.mean_speed_kmh,
                                         "video_time_s": round(t, 2)})
            last_status = status.status

            for ev in accident.update(tracks, speeds, t):
                sink.emit("accident", ev, frame=frame)
                print(f"[{t:7.2f}s] KECELAKAAN ({ev.kind}) track={ev.track_ids} {ev.detail}")

            ctx = FrameContext(timestamp=t, tracks=tracks, speeds=speeds,
                               traffic_light_state=light_state)
            for v in engine.process(ctx):
                sink.emit("violation", v, frame=frame, bbox=v.bbox)
                print(f"[{t:7.2f}s] PELANGGARAN {v.rule} #{v.track_id} "
                      f"({v.class_name}) {v.detail}")

            limit = cfg["speed"]["limit_kmh"]
            for tr in tracks:
                if speeds.get(tr.track_id, 0.0) > limit:
                    ctx_v = {"rule": "overspeed", "track_id": tr.track_id,
                             "class_name": tr.class_name, "timestamp": t,
                             "speed_kmh": round(speeds[tr.track_id], 1),
                             "limit_kmh": limit}
                    if engine._last_emit.get(("overspeed", tr.track_id), -1e9) \
                            + engine.cooldown <= t:
                        engine._last_emit[("overspeed", tr.track_id)] = t
                        sink.emit("violation", ctx_v, frame=frame, bbox=tr.bbox)

            fps_now = processed / max(time.time() - start_wall, 1e-6)
            # tampilkan track yang sudah stabil (redam kedip); analitik di atas
            # tetap memakai `tracks` asli
            display_tracks = stabilizer.update(tracks)
            annotated = render(frame, display_tracks, speeds, status, limit,
                               zones=zones, show_zones=args.show_zones,
                               extra=f"{fps_now:.1f} fps")
            if live_view:
                live_view.update(annotated)
            if writer:
                writer.write(annotated)
            if cfg["output"]["show_window"]:
                cv2.imshow("traffic", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.max_frames and processed >= args.max_frames:
                break
    finally:
        if cap:
            cap.release()
        if grabber:
            grabber.stop()
        if writer:
            writer.release()
        if live_view:
            live_view.stop()
        cv2.destroyAllWindows()
    elapsed = time.time() - start_wall
    print(f"Selesai. {processed} frame diproses ({frame_idx} dibaca) "
          f"dalam {elapsed:.0f}s ({processed / max(elapsed, 1e-6):.1f} FPS efektif). "
          f"Event: {cfg['alerting']['events_dir']}/{cfg['camera']['id']}.jsonl")


if __name__ == "__main__":
    main()
