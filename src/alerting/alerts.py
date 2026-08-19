"""Pencatatan event ke JSONL + snapshot bukti + (opsional) push webhook.

Format JSONL dipilih agar mudah di-tail oleh API/dashboard tanpa database;
migrasi ke PostgreSQL/TimescaleDB tinggal mengganti kelas ini.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


class AlertSink:
    def __init__(self, events_dir: str, snapshots_dir: str,
                 camera_id: str, webhook_url: str | None = None):
        self.events_dir = Path(events_dir)
        self.snapshots_dir = Path(snapshots_dir)
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.camera_id = camera_id
        self.webhook_url = webhook_url
        self._file = self.events_dir / f"{camera_id}.jsonl"

    def emit(self, event_type: str, payload, frame: np.ndarray | None = None,
             bbox: tuple | None = None):
        record = {
            "camera_id": self.camera_id,
            "type": event_type,
            "wall_time": datetime.now(timezone.utc).isoformat(),
            "data": asdict(payload) if is_dataclass(payload) else payload,
        }

        if frame is not None:
            snap_name = f"{self.camera_id}_{event_type}_" \
                        f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}.jpg"
            snap_path = self.snapshots_dir / snap_name
            img = frame
            if bbox is not None:
                x1, y1, x2, y2 = (int(v) for v in bbox)
                img = frame.copy()
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.imwrite(str(snap_path), img)
            record["snapshot"] = str(snap_path)

        with self._file.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

        if self.webhook_url:
            self._post_webhook(record)
        return record

    def _post_webhook(self, record: dict):
        try:
            body = {k: v for k, v in record.items() if k != "snapshot"}
            req = urllib.request.Request(
                self.webhook_url,
                data=json.dumps(body, default=str).encode(),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=3)
        except Exception as exc:  # alert gagal kirim tidak boleh menghentikan pipeline
            print(f"[alert] webhook gagal: {exc}")
