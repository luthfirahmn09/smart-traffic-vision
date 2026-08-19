"""Kontrak dasar untuk semua aturan pelanggaran."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class FrameContext:
    """Semua informasi satu frame yang dibutuhkan rule untuk mengambil keputusan."""
    timestamp: float
    tracks: list                          # list[Track]
    speeds: dict[int, float]              # track_id -> km/h
    traffic_light_state: str = "unknown"  # red | yellow | green | unknown
    extras: dict = field(default_factory=dict)


@dataclass
class Violation:
    rule: str
    track_id: int
    class_name: str
    timestamp: float
    detail: str = ""
    bbox: tuple | None = None


class Rule(ABC):
    name: str = "base"

    @abstractmethod
    def check(self, ctx: FrameContext) -> list[Violation]:
        ...
