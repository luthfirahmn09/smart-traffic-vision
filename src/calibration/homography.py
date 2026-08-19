"""Transformasi pixel -> koordinat dunia (meter) via homografi bidang jalan."""

from __future__ import annotations

import cv2
import numpy as np


class GroundPlane:
    """Memetakan titik pixel di frame ke koordinat meter di bidang jalan.

    Kalibrasi butuh >= 4 pasangan titik: pilih titik yang jaraknya di dunia
    nyata diketahui (marka jalan, lebar lajur ~3.5 m, panjang garis putus-putus).
    """

    def __init__(self, image_points: list[list[float]], world_points: list[list[float]]):
        if len(image_points) < 4 or len(image_points) != len(world_points):
            raise ValueError("Butuh minimal 4 pasangan titik image->world")
        src = np.array(image_points, dtype=np.float32)
        dst = np.array(world_points, dtype=np.float32)
        self.matrix, _ = cv2.findHomography(src, dst)
        if self.matrix is None:
            raise ValueError("Homografi gagal dihitung — periksa titik kalibrasi")

    def to_world(self, point: tuple[float, float]) -> tuple[float, float]:
        px = np.array([[[point[0], point[1]]]], dtype=np.float32)
        wx = cv2.perspectiveTransform(px, self.matrix)
        return (float(wx[0, 0, 0]), float(wx[0, 0, 1]))

    def distance_m(self, p1: tuple[float, float], p2: tuple[float, float]) -> float:
        """Jarak dua titik pixel dalam meter (setelah proyeksi ke ground plane)."""
        w1 = self.to_world(p1)
        w2 = self.to_world(p2)
        return float(np.hypot(w2[0] - w1[0], w2[1] - w1[1]))
