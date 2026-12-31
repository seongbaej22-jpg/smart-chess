"""테스트가 함께 쓰는 도구."""

from __future__ import annotations

from experiments.search_lab.harness.resources import Engine
from experiments.search_lab.harness.schema import EngineLine


class Counting:
    """호출을 세는 자원. 심판이 넘기는 것과 같은 창구만 갖는다."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        self.calls = 0
        self.lookups = 0

    def analyse(self, fen: str, *, depth: int = 12, multipv: int = 1) -> list[EngineLine]:
        self.calls += 1
        return self._engine.lines(fen, depth=min(depth, 8), multipv=multipv)

    def count_lut(self, calls: int = 1) -> None:
        self.lookups += calls
