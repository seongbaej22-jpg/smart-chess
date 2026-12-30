"""기물이 실제로 얼마나 일하는지 잰다(유효 활동성).

갈 수 있는 칸을 그냥 세면 뒤로 물러나는 칸이 많은 기물이 가장 활발해 보인다. 그래서 잡히는 칸을 빼고,
앞으로 나가 상대를 누르는 칸에 큰 값을 준 뒤, 기물 종류마다 다른 평균에 견준다.

1. 안전한 칸만 센다. 상대 폰이나 더 싼 기물에 잡히는 칸은 0점이다.
2. 칸의 자리와 상대 기물·킹 존을 겨누는지에 따라 무게를 준다.
3. 룩, 나이트, 비숍마다 맡은 일을 하는지에 따라 더하고 뺀다.
4. 같은 종류 기물의 평균과 흩어진 정도로 나눠, 다른 종류끼리도 견줄 수 있게 한다.
"""

from __future__ import annotations

import chess

from app.analyzer.fact_extractor import PIECE_VALUES
from app.analyzer.pressure import is_hole
from app.core.schemas import Schema, Square

FORWARD_WEIGHT = 1.0  # 이 이상이면 앞에서 상대를 누르는 칸이다. 초록 LED는 이 칸만 켠다
_RETREAT, _GUARD, _OWN_SIDE, _CENTER, _INVADE, _PRESS = 0.15, 0.5, 0.5, 1.2, 1.5, 1.5
_EXPANDED_CENTER = chess.SquareSet(
    chess.square(file, rank) for file in range(2, 6) for rank in (3, 4)
)
# 엔진끼리 둔 대국의 국면에서 잰 종류별 평균과 표준편차(tests/measure_activity.py)
_TYPICAL: dict[chess.PieceType, tuple[float, float]] = {
    chess.KNIGHT: (2.9, 2.5),
    chess.BISHOP: (2.6, 3.0),
    chess.ROOK: (2.9, 3.5),
    chess.QUEEN: (4.1, 3.6),
}


class PieceActivity(Schema):
    square: Square
    score: float  # 무게를 준 칸과 역할 점수의 합
    excess: float  # 같은 종류 기물의 평균보다 표준편차의 몇 배만큼 높은가
    forward: tuple[Square, ...]  # 앞에서 상대를 누르는 안전한 칸
    retreats: tuple[Square, ...]  # 갈 수는 있지만 물러나거나 제자리를 도는 칸


def activity_of(board: chess.Board, square: chess.Square) -> PieceActivity:
    piece = board.piece_at(square)
    if piece is None or piece.piece_type not in _TYPICAL:
        raise ValueError(f"{chess.square_name(square)}에는 활동성을 잴 기물이 없습니다")
    weights = {s: _weight(board, square, s) for s in escape_squares(board, square)}
    score = sum(weights.values()) + _role(board, square, len(weights))
    mean, spread = _TYPICAL[piece.piece_type]
    ranked = sorted(weights, key=lambda s: (-weights[s], chess.square_file(s), _rank(s, piece.color)))
    return PieceActivity(
        square=chess.square_name(square),
        score=round(score, 2),
        excess=round((score - mean) / spread, 2),
        forward=tuple(chess.square_name(s) for s in ranked if weights[s] >= FORWARD_WEIGHT),
        retreats=tuple(chess.square_name(s) for s in ranked if weights[s] < FORWARD_WEIGHT),
    )


def forward_squares(board: chess.Board, color: chess.Color) -> frozenset[Square]:
    """color의 기물들이 앞에서 안전하게 누를 수 있는 칸."""
    return frozenset(
        name
        for kind in _TYPICAL
        for s in board.pieces(kind, color)
        for name in activity_of(board, s).forward
    )


def army_activity(board: chess.Board, color: chess.Color) -> float:
    """color의 기물들이 평균보다 얼마나 더 일하는지 모두 더한 값."""
    return sum(activity_of(board, s).excess for kind in _TYPICAL for s in board.pieces(kind, color))


def _weight(board: chess.Board, origin: chess.Square, target: chess.Square) -> float:
    color = board.color_at(origin)
    assert color is not None
    rank = _rank(target, color)
    if rank >= 4:
        weight = _INVADE
    elif target in _EXPANDED_CENTER:
        weight = _CENTER
    elif rank >= 2:
        weight = _OWN_SIDE
    else:
        weight = _GUARD if _rescues(board, origin, target) else _RETREAT
    king = board.king(not color)
    near_king = king is not None and chess.square_distance(king, target) <= 1
    return weight + (_PRESS if near_king or board.color_at(target) == (not color) else 0.0)


def _rescues(board: chess.Board, origin: chess.Square, target: chess.Square) -> bool:
    """물러나는 칸이라도 거기서 공격받는 자기편 기물을 지켜 주면 할 일이 있는 칸이다."""
    piece = board.piece_at(origin)
    assert piece is not None
    after = board.copy(stack=False)
    after.remove_piece_at(origin)
    after.set_piece_at(target, piece)
    return any(
        after.is_attacked_by(not piece.color, s) and s not in board.attacks(origin)
        for s in after.attacks(target) & after.occupied_co[piece.color] & ~after.kings
    )


def _role(board: chess.Board, square: chess.Square, room: int) -> float:
    piece = board.piece_at(square)
    assert piece is not None
    color, rank, file = piece.color, _rank(square, piece.color), chess.square_file(square)
    own_pawns = board.pieces(chess.PAWN, color)
    match piece.piece_type:
        case chess.ROOK:
            lane = chess.BB_FILES[file]
            opened = 1.5 if not board.pawns & lane else 0.8 if not own_pawns & lane else 0.0
            return opened + (2.5 if rank in (5, 6) else 0.0)
        case chess.KNIGHT:
            rim = -0.8 if file in (0, 7) or rank in (0, 7) else 0.0
            return rim + (2.0 if is_hole(board, square, color) else 0.0)
        case chess.BISHOP:
            ahead = [s for s in board.attacks(square) if _rank(s, color) > rank]
            walls = [s for s in ahead if s in own_pawns]
            longest = max(
                (
                    sum(_side(s, square) == side and board.piece_at(s) is None for s in ahead)
                    for side in (-1, 1)
                ),
                default=0,
            )
            # 앞쪽 두 대각선이 모두 자기 폰에 막히거나 갈 곳이 거의 없으면 제 일을 못 한다.
            return 0.2 * longest - 0.5 * len(walls) - (1.0 if room <= 2 else 0.0)
    return 0.0


def _side(target: chess.Square, origin: chess.Square) -> int:
    return 1 if chess.square_file(target) > chess.square_file(origin) else -1


# --- 갈 수 있는 칸 ----------------------------------------------------------------


def piece_moves(board: chess.Board, square: chess.Square) -> chess.SquareSet:
    """square의 기물이 갈 수 있는 칸. 자기 차례라고 보고, 핀에 묶였으면 그 줄만 센다."""
    color = board.color_at(square)
    if color is None:
        return chess.SquareSet()
    return board.attacks(square) & ~board.occupied_co[color] & board.pin(color, square)


def escape_squares(board: chess.Board, square: chess.Square) -> chess.SquareSet:
    """square의 기물이 옮겨 가도 손해 보지 않는 칸."""
    piece = board.piece_at(square)
    if piece is None:
        return chess.SquareSet()
    value, safe = PIECE_VALUES[piece.piece_type], chess.SquareSet()
    for target in piece_moves(board, square):
        victim = board.piece_type_at(target)
        if victim is not None and PIECE_VALUES[victim] >= value:
            safe.add(target)
            continue
        after = board.copy(stack=False)
        after.remove_piece_at(square)
        after.set_piece_at(target, piece)
        hunters = after.attackers(not piece.color, target)
        cheap = any(
            PIECE_VALUES[kind] < value
            for s in hunters
            if (kind := after.piece_type_at(s)) is not None and kind != chess.KING
        )
        if not hunters or (not cheap and after.attackers(piece.color, target)):
            safe.add(target)
    return safe


def turns_to_reach(
    board: chess.Board, square: chess.Square, goal: chess.Square, limit: int = 4
) -> int | None:
    """다른 기물이 그대로라면 square의 기물이 goal을 겨누기까지 몇 수가 걸리는지 센다."""
    piece = board.piece_at(square)
    if piece is None:
        return None
    empty = board.copy(stack=False)
    empty.remove_piece_at(square)
    spots, seen = {square}, {square}
    for turns in range(limit + 1):
        reached = set()
        for spot in spots:
            view = empty.copy(stack=False)
            view.set_piece_at(spot, piece)
            if goal in view.attacks(spot):
                return turns
            reached |= set(escape_squares(view, spot))
        spots = reached - seen
        seen |= spots
    return None


def _rank(square: chess.Square, color: chess.Color) -> int:
    rank = chess.square_rank(square)
    return rank if color == chess.WHITE else 7 - rank
