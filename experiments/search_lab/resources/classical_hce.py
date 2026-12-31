"""사람이 이름 붙인 항목으로 나눈 정적 평가.

엔진을 부르지 않고 python-chess로만 계산한다. Stockfish 16의 `eval` 표(classical 항목)를 읽는 길은
sf_nnue.UciEval에 있고, 엔진을 따로 띄우므로 검산에만 쓴다. 값은 백이 볼 때의 센티폰이다.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import chess

from experiments.search_lab.resources.symbolic_physics import (
    forward_rank,
    king_escape_map,
    lead,
    shield_mask,
    squares,
    weaknesses,
    zone_mask,
)

TERMS = (
    "material",
    "king_shield",
    "king_fire",
    "mobility",
    "pawns",
    "passed",
    "space",
    "open_files",
    "development",
)
_ATTACK_UNIT = (0, 0, 2, 2, 3, 5, 0)  # 종류 번호별 킹 둘레를 누르는 힘
_CROWD = (0, 20, 50, 75, 88, 94, 97, 99)  # 공격자가 늘수록 커지는 배수(%)
_MOBILITY_BASE = (0, 0, 4, 6, 7, 13, 0)
_MOBILITY_CP = (0, 0, 5, 5, 3, 2, 0)
_WEAK_CP = {"isolated": 14, "backward": 12, "doubled": 11}
_PASSED_CP = (0, 5, 10, 20, 40, 75, 130, 0)
_CENTER = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5


@dataclass(frozen=True)
class Term:
    value: float
    where: tuple[chess.Square, ...] = ()  # 이 항목을 만든 기물이나 칸


@dataclass(frozen=True)
class HceEval:
    white: Mapping[str, Term]
    black: Mapping[str, Term]

    def balance(self, term: str) -> float:
        return self.white[term].value - self.black[term].value

    @property
    def total(self) -> float:
        return sum(self.balance(t) for t in TERMS)

    def positional(self, color: chess.Color) -> float:
        """기물 점수를 뺀, color가 볼 때의 우세."""
        value = self.total - self.balance("material")
        return value if color else -value

    def leading_terms(self, color: chess.Color) -> list[tuple[str, float]]:
        """color에게 유리한 항목을 큰 것부터."""
        sign = 1 if color else -1
        gaps = [(t, sign * self.balance(t)) for t in TERMS if t != "material"]
        return sorted((g for g in gaps if g[1] > 0), key=lambda g: -g[1])


def evaluate(board: chess.Board) -> HceEval:
    return HceEval(_side(board, chess.WHITE), _side(board, chess.BLACK))


def _side(board: chess.Board, color: chess.Color) -> dict[str, Term]:
    own, enemy_king = board.occupied_co[color], board.king(not color)
    pieces = squares(own & ~board.pawns & ~board.kings)
    shield = king_escape_map(board, color).shield
    king = board.king(color)
    assert king is not None and enemy_king is not None
    ahead = chess.popcount(shield_mask(king, color) & chess.BB_RANKS[chess.square_rank(king) + (1 if color else -1)]) \
        if forward_rank(king, color) <= 5 else 3
    fire, hunters = _king_fire(board, pieces, zone_mask(enemy_king, not color))
    weak = [w for w in weaknesses(board, color) if w.kind in _WEAK_CP]
    theirs = weaknesses(board, not color)
    runners = [w for w in theirs if w.kind == "passed"]
    lanes = [w for w in theirs if w.kind in ("open_file", "seventh")]
    space = _space(board, color)
    home = [s for s in pieces if forward_rank(s, color) == 0 and board.piece_type_at(s) in (chess.KNIGHT, chess.BISHOP)]
    mobility = 0.0
    taken = board.occupied_co[color] | _pawn_cover(board, not color)
    for s in pieces:
        kind = board.piece_type_at(s) or 0
        reach = chess.popcount(board.attacks_mask(s) & ~taken)
        mobility += _MOBILITY_CP[kind] * (reach - _MOBILITY_BASE[kind])
    return {
        "material": Term(100.0 * (lead(board, color) if color else 0) if color else 0.0),
        "king_shield": Term(-18.0 * max(0, min(3, ahead) - len(shield)), shield),
        "king_fire": Term(fire, hunters),
        "mobility": Term(mobility, pieces),
        "pawns": Term(-float(sum(_WEAK_CP[w.kind] for w in weak)), tuple(w.square for w in weak)),
        "passed": Term(
            float(sum(_PASSED_CP[forward_rank(w.square, color)] for w in runners)),
            tuple(w.square for w in runners),
        ),
        "space": Term(3.0 * chess.popcount(space), squares(space & _CENTER)),
        "open_files": Term(
            float(sum(35 if w.kind == "seventh" else 25 for w in lanes)), tuple(w.square for w in lanes)
        ),
        "development": Term(-12.0 * len(home), tuple(home)),
    }


def _king_fire(board: chess.Board, pieces: tuple[chess.Square, ...], zone: int) -> tuple[float, tuple[chess.Square, ...]]:
    """킹 둘레를 누르는 힘의 합에, 공격자 수에 따라 가파르게 커지는 배수를 곱한다."""
    units, hunters = 0, []
    for s in pieces:
        if hits := chess.popcount(board.attacks_mask(s) & zone):
            units += _ATTACK_UNIT[board.piece_type_at(s) or 0] * hits
            hunters.append(s)
    return units * _CROWD[min(len(hunters), 7)] / 10, tuple(hunters)


def _space(board: chess.Board, color: chess.Color) -> int:
    """앞 네 줄 가운데 자기 폰과 나이트·비숍이 지키고 상대 폰이 못 닿는 칸."""
    half = sum(chess.BB_RANKS[r] for r in (range(3, 6) if color else range(2, 5)))
    held = _pawn_cover(board, color)
    for s in chess.scan_forward((board.knights | board.bishops) & board.occupied_co[color]):
        held |= board.attacks_mask(s)
    return held & half & ~_pawn_cover(board, not color)


def _pawn_cover(board: chess.Board, color: chess.Color) -> int:
    pawns = board.pawns & board.occupied_co[color]
    if color:
        return ((pawns << 7) & ~chess.BB_FILE_H | (pawns << 9) & ~chess.BB_FILE_A) & chess.BB_ALL
    return (pawns >> 7) & ~chess.BB_FILE_A | (pawns >> 9) & ~chess.BB_FILE_H
