from src.utils.geometry import (crossed_line, dot, iou, normalize,
                                point_in_polygon, side_of_line)

SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10]]


def test_point_inside_polygon():
    assert point_in_polygon((5, 5), SQUARE)


def test_point_outside_polygon():
    assert not point_in_polygon((15, 5), SQUARE)


def test_crossed_line_detects_crossing():
    # garis horizontal y=5; lintasan dari bawah (y=8) ke atas (y=2)
    assert crossed_line((5, 8), (5, 2), (0, 5), (10, 5))


def test_crossed_line_no_crossing():
    assert not crossed_line((5, 8), (5, 6), (0, 5), (10, 5))


def test_side_of_line_signs_differ():
    s_below = side_of_line((5, 8), (0, 5), (10, 5))
    s_above = side_of_line((5, 2), (0, 5), (10, 5))
    assert (s_below > 0) != (s_above > 0)


def test_iou_identical_boxes():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_iou_disjoint_boxes():
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_normalize_and_dot():
    n = normalize((0, -5))
    assert abs(n[1] + 1.0) < 1e-9
    assert dot((1, 0), (0, 1)) == 0
