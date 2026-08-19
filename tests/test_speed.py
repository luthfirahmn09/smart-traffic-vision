from src.analytics.speed import SpeedEstimator
from tests.conftest import FakeTrack, IdentityGroundPlane


def test_constant_speed_10_ms():
    """Kendaraan bergerak 10 m/s (36 km/h) di dunia identitas."""
    est = SpeedEstimator(IdentityGroundPlane(), window_seconds=1.0, min_track_points=3)
    fps = 10
    for i in range(20):
        t = i / fps
        # anchor.y = y2 bbox; geser 1 m per frame -> 10 m/s
        y = 100.0 + i * 1.0
        tr = FakeTrack(track_id=1, class_name="car", bbox=(0, y - 10, 4, y))
        speeds = est.update([tr], t)
    assert abs(speeds[1] - 36.0) < 2.0


def test_stationary_vehicle_zero_speed():
    est = SpeedEstimator(IdentityGroundPlane(), window_seconds=1.0, min_track_points=3)
    for i in range(20):
        tr = FakeTrack(track_id=7, class_name="car", bbox=(0, 90, 4, 100))
        speeds = est.update([tr], i / 10)
    assert speeds[7] < 0.5


def test_lost_track_is_cleaned_up():
    est = SpeedEstimator(IdentityGroundPlane(), window_seconds=1.0,
                         min_track_points=3, history_seconds=2.0)
    est.update([FakeTrack(1, "car", (0, 90, 4, 100))], 0.0)
    est.update([], 10.0)  # track 1 menghilang lama
    est.update([FakeTrack(2, "car", (0, 90, 4, 100))], 10.1)
    assert 1 not in est.speeds
