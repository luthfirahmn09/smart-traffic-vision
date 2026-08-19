"""Utilitas geometri murni (tanpa dependensi) agar mudah di-unit-test."""

from __future__ import annotations


def point_in_polygon(point: tuple[float, float], polygon: list[list[float]]) -> bool:
    """Ray-casting: True jika titik berada di dalam polygon."""
    x, y = point
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def side_of_line(point: tuple[float, float],
                 p1: tuple[float, float],
                 p2: tuple[float, float]) -> float:
    """Cross product 2D: > 0 di satu sisi garis p1->p2, < 0 di sisi lain, 0 tepat di garis."""
    return (p2[0] - p1[0]) * (point[1] - p1[1]) - (p2[1] - p1[1]) * (point[0] - p1[0])


def crossed_line(prev_point: tuple[float, float],
                 curr_point: tuple[float, float],
                 p1: tuple[float, float],
                 p2: tuple[float, float]) -> bool:
    """True jika lintasan prev->curr memotong garis p1->p2 (perubahan tanda sisi)."""
    s1 = side_of_line(prev_point, p1, p2)
    s2 = side_of_line(curr_point, p1, p2)
    if s1 == 0 and s2 == 0:
        return False
    return (s1 > 0) != (s2 > 0)


def iou(box_a: tuple[float, float, float, float],
        box_b: tuple[float, float, float, float]) -> float:
    """Intersection-over-Union dua bbox format (x1, y1, x2, y2)."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / (area_a + area_b - inter)


def normalize(vec: tuple[float, float]) -> tuple[float, float]:
    mag = (vec[0] ** 2 + vec[1] ** 2) ** 0.5
    if mag == 0:
        return (0.0, 0.0)
    return (vec[0] / mag, vec[1] / mag)


def dot(a: tuple[float, float], b: tuple[float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1]
