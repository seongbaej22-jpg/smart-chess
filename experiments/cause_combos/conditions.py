"""열린 줄의 값을 바꿀 만한 조건을 판에서 예·아니오로 읽는다. 엔진은 쓰지 않는다."""

from __future__ import annotations

from collections.abc import Iterator

import chess

FILE = "rook_file"  # app의 FactorKind와 같은 이름을 쓴다


def holders(board: chess.Board) -> Iterator[tuple[int, chess.Color]]:
    """폰이 없는 줄과, 룩이나 퀸으로 그 줄에 선 쪽."""
    for file, lane in enumerate(chess.BB_FILES):
        if board.pawns & lane:
            continue
        for side in chess.COLORS:
            if (board.rooks | board.queens) & lane & board.occupied_co[side]:
                yield file, side


def conditions(board: chess.Board, file: int, side: chess.Color) -> dict[str, bool]:
    """side가 선 열린 줄 file의 조건들. 상대는 not side다."""
    enemy = not side
    lane = chess.BB_FILES[file]
    heavy = list(chess.SquareSet((board.rooks | board.queens) & lane & board.occupied_co[side]))
    king = board.king(enemy)
    assert king is not None
    home = chess.E1 if enemy else chess.E8
    centre = 2 <= chess.square_file(king) <= 5 and _rank(king, enemy) <= 1
    seen = chess.SquareSet(chess.BB_EMPTY)
    for square in heavy:
        seen |= board.attacks(square) & lane
    prey = [s for s in seen & board.occupied_co[enemy] if board.piece_type_at(s) != chess.KING]
    return {
        "king_on_file": chess.square_file(king) == file,
        "king_near_file": abs(chess.square_file(king) - file) == 1,
        "king_can_castle": bool(board.has_castling_rights(enemy)),
        "king_stuck_in_centre": centre and not board.has_castling_rights(enemy),
        "king_at_home": king == home,
        "doubled": len(heavy) >= 2,
        "contested": bool((board.rooks | board.queens) & lane & board.occupied_co[enemy]),
        "can_be_contested": _can_contest(board, file, enemy),
        "entry": any(_rank(s, side) >= 6 and not board.is_attacked_by(enemy, s) for s in seen - board.occupied_co[side]),
        "loose_prey": any(not board.attackers(enemy, s) for s in prey),
        "pinned_prey": any(board.is_pinned(enemy, s) for s in prey),
        "queens_on": bool(board.queens & board.occupied_co[side]),
        "enemy_queen_on": bool(board.queens & board.occupied_co[enemy]),
        "another_open_file": any(other != file for other, _ in holders(board)),
        "enemy_rooks_asleep": _asleep(board, enemy),
        "to_move": board.turn == side,
        "few_pieces": chess.popcount(board.occupied & ~board.pawns & ~board.kings) <= 10,
    }


def _rank(square: chess.Square, color: chess.Color) -> int:
    rank = chess.square_rank(square)
    return rank if color else 7 - rank


def _can_contest(board: chess.Board, file: int, side: chess.Color) -> bool:
    """룩을 한 수에, 잡히지 않고 그 줄에 놓을 수 있다."""
    lane = chess.BB_FILES[file]
    for rook in board.pieces(chess.ROOK, side):
        if chess.square_file(rook) == file:
            continue
        for to in board.attacks(rook) & lane & ~board.occupied:
            hunters = chess.popcount(board.attackers_mask(not side, to))
            guards = chess.popcount(board.attackers_mask(side, to)) - 1
            if hunters <= guards or not hunters:
                return True
    return False


def _asleep(board: chess.Board, side: chess.Color) -> bool:
    """룩 가운데 하나라도 움직일 칸이 둘 이하다."""
    own = board.occupied_co[side]
    return any(len(board.attacks(rook) & ~own) <= 2 for rook in board.pieces(chess.ROOK, side))
