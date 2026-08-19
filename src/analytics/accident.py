"""Deteksi kecelakaan berbasis heuristik anomali (baseline MVP).

Dua sinyal:
1. sudden_stop  — kendaraan yang tadinya melaju kencang berhenti mendadak.
2. collision    — dua kendaraan yang sedang bergerak saling overlap tinggi
                  lalu keduanya berhenti.

Untuk produksi, sinyal ini sebaiknya jadi *kandidat* yang diverifikasi model
temporal (3D-CNN / VideoMAE) pada klip pendek di sekitar kejadian.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.utils.geometry import iou


@dataclass
class AccidentEvent:
    kind: str                    # sudden_stop | collision
    track_ids: list[int]
    timestamp: float
    detail: str = ""


@dataclass
class _TrackState:
    peak_speed: float = 0.0
    peak_time: float = 0.0
    stopped_since: float | None = None
    flagged: set = field(default_factory=set)


class AccidentDetector:
    def __init__(self, sudden_stop_from_kmh: float = 40.0,
                 sudden_stop_to_kmh: float = 3.0,
                 sudden_stop_window_s: float = 2.0,
                 collision_iou: float = 0.35):
        self.from_kmh = sudden_stop_from_kmh
        self.to_kmh = sudden_stop_to_kmh
        self.window = sudden_stop_window_s
        self.collision_iou = collision_iou
        self._states: dict[int, _TrackState] = {}

    def update(self, tracks, speeds: dict[int, float], timestamp: float) -> list[AccidentEvent]:
        events: list[AccidentEvent] = []

        for tr in tracks:
            st = self._states.setdefault(tr.track_id, _TrackState())
            v = speeds.get(tr.track_id, 0.0)
            if v > st.peak_speed:
                st.peak_speed = v
                st.peak_time = timestamp
            if v <= self.to_kmh:
                if st.stopped_since is None:
                    st.stopped_since = timestamp
            else:
                st.stopped_since = None

            # sudden stop: dari kencang -> berhenti dalam < window detik
            if ("sudden_stop" not in st.flagged
                    and st.stopped_since is not None
                    and st.peak_speed >= self.from_kmh
                    and st.stopped_since - st.peak_time <= self.window):
                st.flagged.add("sudden_stop")
                events.append(AccidentEvent(
                    kind="sudden_stop",
                    track_ids=[tr.track_id],
                    timestamp=timestamp,
                    detail=f"turun dari {st.peak_speed:.0f} km/h ke berhenti "
                           f"dalam {st.stopped_since - st.peak_time:.1f}s",
                ))

        # collision: pasangan track overlap tinggi & keduanya sempat melaju lalu berhenti
        for i in range(len(tracks)):
            for j in range(i + 1, len(tracks)):
                a, b = tracks[i], tracks[j]
                pair_key = f"collision:{min(a.track_id, b.track_id)}-{max(a.track_id, b.track_id)}"
                st_a = self._states.get(a.track_id)
                st_b = self._states.get(b.track_id)
                if st_a is None or st_b is None or pair_key in st_a.flagged:
                    continue
                overlap = iou(a.bbox, b.bbox)
                both_were_moving = st_a.peak_speed > 10 and st_b.peak_speed > 10
                both_stopped = (st_a.stopped_since is not None
                                and st_b.stopped_since is not None)
                if overlap >= self.collision_iou and both_were_moving and both_stopped:
                    st_a.flagged.add(pair_key)
                    st_b.flagged.add(pair_key)
                    events.append(AccidentEvent(
                        kind="collision",
                        track_ids=[a.track_id, b.track_id],
                        timestamp=timestamp,
                        detail=f"IoU={overlap:.2f}, kedua kendaraan berhenti",
                    ))
        return events
