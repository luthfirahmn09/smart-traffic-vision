"""Menjalankan semua rule aktif per frame dan menekan alert duplikat."""

from __future__ import annotations

from src.rules.base import FrameContext, Rule, Violation


class RulesEngine:
    def __init__(self, rules: list[Rule], cooldown_seconds: float = 10.0):
        self.rules = rules
        self.cooldown = cooldown_seconds
        self._last_emit: dict[tuple[str, int], float] = {}

    def process(self, ctx: FrameContext) -> list[Violation]:
        emitted = []
        for rule in self.rules:
            for v in rule.check(ctx):
                key = (v.rule, v.track_id)
                last = self._last_emit.get(key)
                if last is not None and ctx.timestamp - last < self.cooldown:
                    continue
                self._last_emit[key] = ctx.timestamp
                emitted.append(v)
        return emitted
