"""Estimasi kecepatan per kendaraan: proyeksi anchor bbox ke ground plane,
lalu speed = jarak dunia / selisih waktu pada jendela geser."""

from __future__ import annotations

from collections import deque


class SpeedEstimator:
    def __init__(self, ground_plane, window_seconds: float = 0.8,
                 min_track_points: int = 5, history_seconds: float = 5.0):
        self.gp = ground_plane
        self.window = window_seconds
        self.min_points = min_track_points
        self.history_seconds = history_seconds
        # track_id -> deque of (timestamp, world_x, world_y)
        self._history: dict[int, deque] = {}
        # track_id -> kecepatan terakhir (km/h)
        self.speeds: dict[int, float] = {}

    def update(self, tracks, timestamp: float) -> dict[int, float]:
        active_ids = set()
        for tr in tracks:
            active_ids.add(tr.track_id)
            wx, wy = self.gp.to_world(tr.anchor)
            hist = self._history.setdefault(tr.track_id, deque())
            hist.append((timestamp, wx, wy))
            while hist and timestamp - hist[0][0] > self.history_seconds:
                hist.popleft()
            self.speeds[tr.track_id] = self._compute(hist, timestamp)

        # buang track yang sudah hilang agar memori tidak bocor
        for tid in list(self._history.keys()):
            if tid not in active_ids and \
               timestamp - self._history[tid][-1][0] > self.history_seconds:
                del self._history[tid]
                self.speeds.pop(tid, None)
        return self.speeds

    def _compute(self, hist: deque, now: float) -> float:
        if len(hist) < self.min_points:
            return 0.0
        # titik tertua yang masih di dalam jendela
        oldest = None
        for t, x, y in hist:
            if now - t <= self.window:
                oldest = (t, x, y)
                break
        if oldest is None:
            return 0.0
        t0, x0, y0 = oldest
        t1, x1, y1 = hist[-1]
        dt = t1 - t0
        if dt <= 1e-3:
            return 0.0
        dist_m = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        return dist_m / dt * 3.6  # m/s -> km/h

    def speed_history(self, track_id: int) -> list[tuple[float, float]]:
        """Riwayat posisi dunia (dipakai modul accident untuk deteksi sudden stop)."""
        return list(self._history.get(track_id, []))
