"""Peningkatan citra malam hari sebelum inferensi.

Scene CCTV malam: kendaraan gelap + silau lampu. CLAHE pada kanal luminance
menaikkan kontras area gelap tanpa memperparah area silau, gamma < 1
mengangkat mid-tone. Murah (~2-3 ms per frame 1080p), efeknya nyata pada
recall model COCO pre-trained di kondisi gelap.
"""

from __future__ import annotations

import cv2
import numpy as np


class NightEnhancer:
    def __init__(self, gamma: float = 0.6, clahe_clip: float = 3.0,
                 clahe_grid: int = 8):
        self._clahe = cv2.createCLAHE(clipLimit=clahe_clip,
                                      tileGridSize=(clahe_grid, clahe_grid))
        # lookup table gamma sekali hitung
        inv = 1.0 / max(gamma, 1e-6)
        self._lut = np.array([((i / 255.0) ** gamma) * 255
                              for i in range(256)]).astype("uint8")
        _ = inv  # gamma dipakai langsung pada LUT di atas

    def apply(self, frame_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self._clahe.apply(l)
        out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
        return cv2.LUT(out, self._lut)
