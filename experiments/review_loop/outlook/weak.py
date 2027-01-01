"""오래가는 약점을 정의대로 찾고, 그 약점만 고친 판을 만든다.

고친 판에서 우세가 사라져야 그 약점이 이 판의 까닭이다. 이름은 정의에 맞을 때만 붙인다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import chess

from experiments.review_loop.outlook.measure import tidy


class Kind(Enum):
    ISOLATED = "고립된 폰"
    BACKWARD = "뒤처진 폰"
    LOOSE = "지켜 줄 폰이 없는 폰"  # 옆 폰이 모두 앞서 나가 있다
    CENTER = "가운데 남은 킹"
    OPEN = "앞이 열린 킹"


PAWNS = (Kind.ISOLATED, Kind.BACKWARD, Kind.LOOSE)


@dataclass(frozen=True)
class Weakness:
    kind: Kind
    side: chess.Color  # 약점을 가진 쪽
    square: chess.Square  # 폰이나 킹
    hole: chess.Square | None = None  # 뒤처진 폰의 앞칸. 폰으로 지킬 수 없다
    doubled: bool = False
    files: tuple[int, ...] = ()  # 킹 앞에 폰이 없는 파일


def rank_of(square: chess.Square, side: chess.Color) -> int:
    """side가 보는 줄. 자기 첫 줄이 0이다."""
    return chess.square_rank(square) if side == chess.WHITE else 7 - chess.square_rank(square)


def _near(square: chess.Square) -> list[int]:
    return [f for f in (chess.square_file(square) - 1, chess.square_file(square) + 1) if 0 <= f < 8]


def pawn_weakness(board: chess.Board, square: chess.Square) -> Weakness | None:
    side = board.color_at(square)
    assert side is not None
    mine, file, rank = board.pieces(chess.PAWN, side), chess.square_file(square), rank_of(square, side)
    beside = [p for p in mine if chess.square_file(p) in _near(square)]
    same = [p for p in mine if chess.square_file(p) == file and p != square]
    if any(rank_of(p, side) <= rank for p in beside) or rank > 4:
        return None  # 옆 폰이 나란하거나 뒤에 있으면 지켜 줄 수 있다. 깊이 나아간 폰은 약점보다 무기에 가깝다
    doubled = bool(same)
    if not beside:
        return Weakness(Kind.ISOLATED, side, square, doubled=doubled)
    front = square + (8 if side == chess.WHITE else -8)
    blocked = any(chess.square_file(p) == file and rank_of(p, side) > rank for p in board.pieces(chess.PAWN, not side))
    if not blocked and not doubled and board.attackers(not side, front) & board.pieces(chess.PAWN, not side):
        return Weakness(Kind.BACKWARD, side, square, hole=front)
    return Weakness(Kind.LOOSE, side, square, doubled=doubled) if rank >= 2 else None


def king_weakness(board: chess.Board, side: chess.Color) -> Weakness | None:
    """가운데 남은 킹과 앞이 열린 킹. 공격할 큰 기물이 없으면 약점이 아니다."""
    home = board.king(side)
    if home is None or not board.pieces(chess.QUEEN, not side) | board.pieces(chess.ROOK, not side) or rank_of(home, side) > 1:
        return None
    file, mine = chess.square_file(home), board.pieces(chess.PAWN, side)
    if file in (3, 4):
        return Weakness(Kind.CENTER, side, home) if board.pieces(chess.QUEEN, not side) else None
    bare = tuple(f for f in (file - 1, file, file + 1) if 0 <= f < 8 and not any(chess.square_file(p) == f and 1 <= rank_of(p, side) <= 3 for p in mine))
    return Weakness(Kind.OPEN, side, home, files=bare) if bare else None


def weaknesses(board: chess.Board, side: chess.Color) -> list[Weakness]:
    found = [pawn_weakness(board, s) for s in board.pieces(chess.PAWN, side)] + [king_weakness(board, side)]
    return [w for w in found if w is not None]


def _shift(board: chess.Board, moves: dict[chess.Square, chess.Square]) -> chess.Board | None:
    then = board.copy(stack=False)
    taken = {a: then.remove_piece_at(a) for a in moves}
    if any(p is None or then.piece_at(moves[a]) is not None for a, p in taken.items()):
        return None
    for a, p in taken.items():
        then.set_piece_at(moves[a], p)
    return tidy(then)


def repaired(board: chess.Board, weak: Weakness) -> list[chess.Board]:
    """약점 하나만 고친 판들. 폰은 가까운 제 폰을 지켜 줄 칸에 놓고, 가운데 킹은 캐슬링을 마친 자리에 놓는다.

    앞이 열린 킹은 폰을 더하지 않고는 고칠 수 없어서 빈 목록이다. 큰 기물을 모두 바꿔 본 판으로 따로 잰다."""
    side, back = weak.side, -8 if weak.side == chess.WHITE else 8
    if weak.kind is Kind.CENTER:
        row = 0 if side == chess.WHITE else 56
        if weak.square != row + 4:
            return []
        found = []
        for rook, king_to, rook_to, right in (
            (row + 7, row + 6, row + 5, board.has_kingside_castling_rights(side)),
            (row, row + 2, row + 3, board.has_queenside_castling_rights(side)),
        ):
            if right and (then := _shift(board, {weak.square: king_to, rook: rook_to})) is not None:
                found.append(then)
        return found
    if weak.kind is Kind.OPEN:
        return []
    found = []
    for file in _near(weak.square):
        spot = chess.square(file, chess.square_rank(weak.square + back))
        if not 1 <= rank_of(spot, side) <= 6:
            continue
        for pawn in board.pieces(chess.PAWN, side):
            if pawn == weak.square or abs(chess.square_file(pawn) - file) > 2 or pawn == spot:
                continue
            if (then := _shift(board, {pawn: spot})) is not None:
                found.append(then)
    return found
