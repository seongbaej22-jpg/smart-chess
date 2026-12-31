"""문항 하나를 푸는 데 쓴 비용을 한곳에서 센다.

Stockfish는 심판이 넘겨준 도구로만 부른다. 엔진을 기다린 시간은 python_ms에서 뺀다.
"""

from __future__ import annotations

import time

import chess

from experiments.search_lab.harness.schema import BudgetUsage, EngineLine, Resources


class ResourceBudgetTracker:
    """네 자원이 쓰는 python_ms, sf_calls, lut_calls. 같은 물음은 한 번만 엔진에 보낸다."""

    def __init__(self, resources: Resources) -> None:
        self._resources = resources
        self._started = time.perf_counter()
        self._waited = 0.0
        self._asked: dict[tuple[str, int, int], list[EngineLine]] = {}
        self.sf_calls = 0
        self.lut_calls = 0

    def analyse(self, fen: str, depth: int, multipv: int = 1) -> list[EngineLine]:
        key = (fen, depth, multipv)
        if key not in self._asked:
            self.sf_calls += 1
            began = time.perf_counter()
            try:
                self._asked[key] = self._resources.analyse(fen, depth=depth, multipv=multipv)
            finally:
                self._waited += time.perf_counter() - began
        return self._asked[key]

    def count_lut(self, calls: int = 1) -> None:
        self.lut_calls += calls
        self._resources.count_lut(calls)

    @property
    def python_ms(self) -> float:
        return max(0.0, (time.perf_counter() - self._started - self._waited) * 1000)

    def usage(self) -> BudgetUsage:
        return BudgetUsage(
            python_ms=self.python_ms, sf_calls=self.sf_calls, lut_calls=self.lut_calls
        )


def after_null(board: chess.Board) -> chess.Board | None:
    """둘 차례를 상대에게 넘긴 판. 체크 중이면 쉴 수 없으므로 None."""
    if board.is_check():
        return None
    view = board.copy(stack=False)
    view.push(chess.Move.null())
    return view
