"""내부 기준: 판을 읽는 함수 value(board)가 정말 판을 이해하는가. 값은 백이 볼 때의 폰 단위 점수다.

1. 판(level): 처음 보는 판에서 누가 좋은지, 얼마나 좋은지를 맞히나. 기물이 같거나 뒤진 판은 따로 본다
2. 변화(change): 판에서 하나를 바꿨을 때 누구에게 얼마나 좋아지는지를 맞히나. 기물 수가 그대로인 변화만 본다
3. 고르기(pick): 한 판의 두 수 가운데 나은 쪽을 고르나

1만 보면 엉뚱한 까닭으로 맞히거나 답을 외운 함수를 거르지 못한다. 그래서 종합은 셋 가운데 가장 낮은 것이다.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from statistics import mean

import chess
from pydantic import BaseModel, ConfigDict

from evals_cause.edits import VALUE
from evals_cause.measure import winning

Value = Callable[[chess.Board], float]
CLEAR, MOVED = 0.13, 0.08  # 이길 가망(절반을 뺀 값)의 차이. 대략 1.5폰과 0.9폰


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Level(Record):
    fen: str
    cp: int


class Change(Record):
    """before에서 하나만 바꾼 after. cp는 백이 볼 때의 깊은 평가."""

    before: str
    after: str
    kind: str
    cp_before: int
    cp_after: int


class Pick(Record):
    fen: str
    better: str
    worse: str


class Inner(Record):
    level: float  # 뚜렷한 판에서 누가 좋은지 맞힌 비율
    level_even: float  # 그중 기물이 같거나 뒤진 쪽이 좋은 판
    level_fit: float  # 얼마나 좋은지까지의 상관
    change: float  # 뚜렷한 변화에서 누구에게 좋아졌는지 맞힌 비율
    change_fit: float
    pick: float
    counts: tuple[int, int, int, int]

    @property
    def total(self) -> float:
        """찍으면 0, 모두 맞히면 100. 가장 약한 것으로 정한다."""
        return round(max(0.0, 200 * (min(self.level_even, self.change, self.pick) - 0.5)), 1)


def points(board: chess.Board) -> int:
    worth = {**VALUE, chess.KING: 0}
    return sum(worth[p.piece_type] * (1 if p.color else -1) for p in board.piece_map().values())


def grade(value: Value, levels: Sequence[Level], changes: Sequence[Change], picks: Sequence[Pick]) -> Inner:
    seen: dict[str, float] = {}

    def read(board: chess.Board) -> float:
        key = board.fen()
        if key not in seen:
            seen[key] = winning(100 * value(board))
        return seen[key]

    truth = [winning(x.cp) for x in levels]
    guess = [read(chess.Board(x.fen)) for x in levels]
    clear = [i for i, t in enumerate(truth) if abs(t) >= CLEAR]
    even = [i for i in clear if points(chess.Board(levels[i].fen)) * truth[i] <= 0]
    same = [c for c in changes if points(chess.Board(c.before)) == points(chess.Board(c.after))]
    moved = [(winning(c.cp_after) - winning(c.cp_before), read(chess.Board(c.after)) - read(chess.Board(c.before))) for c in same]
    big = [(t, g) for t, g in moved if abs(t) >= MOVED]
    chosen = []
    for pick in picks:
        board = chess.Board(pick.fen)
        side = 1 if board.turn else -1
        after = []
        for uci in (pick.better, pick.worse):
            view = board.copy(stack=False)
            view.push_uci(uci)
            after.append(side * read(view))
        chosen.append(_side(after[0] - after[1]))
    return Inner(
        level=_mean([_side(guess[i] * truth[i]) for i in clear]),
        level_even=_mean([_side(guess[i] * truth[i]) for i in even]),
        level_fit=_fit(truth, guess),
        change=_mean([_side(t * g) for t, g in big]),
        change_fit=_fit([t for t, _ in moved], [g for _, g in moved]),
        pick=_mean(chosen),
        counts=(len(clear), len(even), len(big), len(chosen)),
    )


def _side(x: float) -> float:
    return 0.5 if abs(x) < 1e-9 else float(x > 0)


def _mean(xs: Sequence[float]) -> float:
    return round(mean(xs), 3) if xs else 0.5


def _fit(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 3:
        return 0.0
    mx, my = mean(xs), mean(ys)
    up = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    down = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return round(up / down, 3) if down else 0.0
