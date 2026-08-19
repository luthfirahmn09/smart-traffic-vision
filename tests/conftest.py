"""Fixture bersama: track palsu tanpa dependensi ultralytics."""

from dataclasses import dataclass


@dataclass
class FakeTrack:
    track_id: int
    class_name: str
    bbox: tuple

    @property
    def anchor(self):
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)


class IdentityGroundPlane:
    """Ground plane palsu: pixel == meter, untuk menguji logika kecepatan."""

    def to_world(self, point):
        return point
