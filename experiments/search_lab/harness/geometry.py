"""칸 하나를 누가 공격하고 지키는지 python-chess만으로 센다. 심판의 모든 판정이 이 정의를 쓴다."""

from __future__ import annotations

from dataclasses import dataclass

import chess

VALUE = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}
SLIDERS = (chess.BISHOP, chess.ROOK, chess.QUEEN)


@dataclass(frozen=True)
class Guards:
    """square를 노리는 한쪽의 기물. must는 정말 갈 수 있는 기물, may는 갈 수 없는 기물까지 더한 것."""

    must: frozenset[int]
    may: frozenset[int]


def guards(board: chess.Board, square: chess.Square, color: chess.Color) -> Guards:
    may = frozenset(board.attackers(color, square))
    must = frozenset(s for s in may if _can_go(board, s, square, color))
    return Guards(must, may)


def _can_go(
    board: chess.Board, origin: chess.Square, target: chess.Square, color: chess.Color
) -> bool:
    if board.piece_type_at(origin) == chess.KING:
        view = board.copy(stack=False)
        view.remove_piece_at(origin)  # 킹 뒤로 이어지는 줄도 공격받는 칸이다
        return not view.is_attacked_by(not color, target)
    return target in board.pin(color, origin)


def xray(board: chess.Board, square: chess.Square, color: chess.Color) -> frozenset[int]:
    """같은 줄로 움직이지만 사이가 막힌 color의 기물. 막은 것이 하나거나 모두 자기편 배터리인 경우만."""
    found = set()
    for kind in SLIDERS:
        for origin in board.pieces(kind, color):
            between = chess.SquareSet.between(origin, square) & board.occupied
            if not between or not moves_along(kind, origin, square):
                continue
            battery = all(
                board.color_at(s) == color and moves_along(board.piece_type_at(s), s, square)
                for s in between
            )
            if len(between) == 1 or battery:
                found.add(origin)
    return frozenset(found)


def moves_along(kind: chess.PieceType | None, origin: chess.Square, target: chess.Square) -> bool:
    """빈 판이라면 그 종류의 기물이 origin에서 target까지 한 번에 갈 수 있는지(긴 기물만)."""
    files = abs(chess.square_file(origin) - chess.square_file(target))
    ranks = abs(chess.square_rank(origin) - chess.square_rank(target))
    straight, diagonal = (files == 0) != (ranks == 0), files == ranks and files > 0
    return (
        (kind == chess.ROOK and straight)
        or (kind == chess.BISHOP and diagonal)
        or (kind == chess.QUEEN and (straight or diagonal))
    )


def can_join(board: chess.Board, origin: chess.Square, square: chess.Square) -> bool:
    """origin의 기물이 한 수를 두면 square를 공격하게 되는지."""
    color = board.color_at(origin)
    if color is None or square in board.attacks(origin):
        return False
    view = turned(board, color)
    for move in list(view.legal_moves):
        if move.from_square == origin and move.to_square != square:
            view.push(move)
            joined = square in view.attacks(move.to_square)
            view.pop()
            if joined:
                return True
    return False


def turned(board: chess.Board, color: chess.Color) -> chess.Board:
    """color가 둘 차례라고 본 판."""
    view = board.copy(stack=False)
    if view.turn != color:
        view.turn = color
        view.ep_square = None
    return view


def exchange(board: chess.Board, square: chess.Square) -> int:
    """둘 차례인 쪽이 square에서 서로 최선으로 잡고 되잡을 때 버는 기물 가치. 손해면 0."""
    captures = [m for m in board.legal_moves if m.to_square == square and board.is_capture(m)]
    if not captures:
        return 0
    move = min(captures, key=lambda m: VALUE[board.piece_type_at(m.from_square) or chess.PAWN])
    victim = board.piece_type_at(square) or chess.PAWN
    board.push(move)
    gain = VALUE[victim] - exchange(board, square)
    board.pop()
    return max(0, gain)


def points(board: chess.Board, color: chess.Color) -> int:
    return sum(
        VALUE[kind] * len(board.pieces(kind, color)) for kind in VALUE if kind != chess.KING
    )


def names(squares: frozenset[int] | set[int]) -> list[str]:
    return [chess.square_name(s) for s in sorted(squares)]
