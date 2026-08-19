"""Peredam kedip + penghalus gerak box (khusus tampilan).

Tiga mekanisme:
- min_hits : track yang baru terlihat < N frame belum digambar (buang deteksi
             sekejap yang muncul-hilang / false positive singkat).
- coast    : setelah track hilang, box terakhirnya tetap digambar sampai K
             frame berikutnya (mengisi celah deteksi yang bikin kedip).
- smooth   : koordinat box dirata-rata bergerak (EMA) supaya box tidak
             bergetar/melompat tiap frame walau kendaraan sudah stabil.

Analitik (kecepatan, kemacetan, pelanggaran) TETAP memakai track asli —
stabilizer ini hanya menghaluskan kotak yang ditampilkan.
"""

from __future__ import annotations

from dataclasses import replace


class TrackStabilizer:
    def __init__(self, min_hits: int = 2, coast_frames: int = 5,
                 smooth: float = 0.5):
        self.min_hits = min_hits
        self.coast_frames = coast_frames
        self.smooth = smooth  # bobot deteksi baru pada EMA (kecil = lebih halus)
        self._state: dict[int, dict] = {}

    def update(self, tracks) -> list:
        seen = set()
        for t in tracks:
            seen.add(t.track_id)
            s = self._state.get(t.track_id)
            if s is None:
                self._state[t.track_id] = {"track": t, "bbox": tuple(t.bbox),
                                           "hits": 1, "missed": 0}
            else:
                # EMA pada 4 koordinat bbox -> gerak box halus, tidak bergetar
                a = self.smooth
                pb, nb = s["bbox"], t.bbox
                s["bbox"] = tuple(a * nb[i] + (1 - a) * pb[i] for i in range(4))
                s["track"] = t
                s["hits"] += 1
                s["missed"] = 0

        display = []
        for tid in list(self._state):
            s = self._state[tid]
            if tid not in seen:
                s["missed"] += 1
                if s["missed"] > self.coast_frames:
                    del self._state[tid]
                    continue
            if s["hits"] >= self.min_hits:
                display.append(replace(s["track"], bbox=s["bbox"]))
        return display
