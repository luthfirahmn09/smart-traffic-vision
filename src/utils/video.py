"""Pembaca live stream di thread terpisah.

Masalah yang diselesaikan: pada HLS/RTSP, cap.read() bisa nge-block ~1 detik
tiap kali segmen baru di-download. Kalau pembacaan satu thread dengan inferensi,
seluruh pipeline ikut berhenti (video terlihat patah-patah), dan kalau proses
lebih lambat dari stream, buffer menumpuk lalu frame loncat.

LiveFrameGrabber terus membaca stream secepat stream itu berjalan dan hanya
menyimpan frame TERBARU. Loop inferensi mengambil frame terakhir dengan
kecepatannya sendiri — tidak pernah tertinggal, tidak ada penumpukan buffer.
Termasuk auto-reconnect jika stream terputus.
"""

from __future__ import annotations

import threading
import time

import cv2


class LiveFrameGrabber:
    def __init__(self, source, reconnect_delay: float = 2.0,
                 max_consecutive_fails: int = 25):
        self.source = source
        self.reconnect_delay = reconnect_delay
        self.max_fails = max_consecutive_fails
        self.fps: float | None = None
        self.width = 0
        self.height = 0

        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0           # nomor frame terakhir yang diterima
        self._consumed = 0      # nomor frame terakhir yang diambil pemroses
        self._stopped = False
        self._opened_once = threading.Event()

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # ---------- thread pembaca ----------
    def _open(self):
        cap = cv2.VideoCapture(self.source)
        if cap.isOpened():
            self.fps = cap.get(cv2.CAP_PROP_FPS) or None
            self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self._opened_once.set()
        return cap

    def _loop(self):
        cap = self._open()
        fails = 0
        while not self._stopped:
            if not cap.isOpened():
                cap.release()
                time.sleep(self.reconnect_delay)
                cap = self._open()
                continue
            ok, frame = cap.read()
            if not ok:
                fails += 1
                if fails >= self.max_fails:
                    print("[grabber] stream terputus, mencoba reconnect...")
                    cap.release()
                    time.sleep(self.reconnect_delay)
                    cap = self._open()
                    fails = 0
                continue
            fails = 0
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()
        cap.release()

    # ---------- dipakai loop inferensi ----------
    def wait_until_ready(self, timeout: float = 30.0) -> bool:
        return self._opened_once.wait(timeout)

    def is_ready(self) -> bool:
        return self._opened_once.is_set()

    def next_frame(self, timeout: float = 10.0):
        """Blok sampai ada frame yang LEBIH BARU dari yang terakhir diambil.
        Return (frame, total_frame_dibaca) atau None jika timeout."""
        deadline = time.time() + timeout
        with self._cond:
            while self._seq <= self._consumed:
                remaining = deadline - time.time()
                if remaining <= 0 or self._stopped:
                    return None
                self._cond.wait(remaining)
            self._consumed = self._seq
            return self._frame, self._seq

    def stop(self):
        self._stopped = True
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=5)
