"""세 개념이 판에 있는지 폰의 자리만으로 가린다. 헷갈리는 판은 쓰지 않으려고, 뚜렷이 맞거나 뚜렷이 틀린 것만 답한다."""

from __future__ import annotations

import chess

from evals_cause.dialogue.contract import Idea


def _ahead(square: chess.Square, side: chess.Color) -> int:
    """side가 볼 때 몇 번째 줄인가(0~7)."""
    rank = chess.square_rank(square)
    return rank if side else 7 - rank


def chasers(board: chess.Board, spot: chess.Square, side: chess.Color) -> list[chess.Square]:
    """spot에 선 side의 기물을 언젠가 쫓을 수 있는 상대 폰."""
    return [
        p
        for p in board.pieces(chess.PAWN, not side)
        if abs(chess.square_file(p) - chess.square_file(spot)) == 1 and _ahead(p, side) > _ahead(spot, side)
    ]


def is_hole(board: chess.Board, spot: chess.Square, side: chess.Color) -> bool | None:
    """spot이 side가 쓸 수 있는 약한 칸인가. 쫓을 폰이 바로 있으면 아니다. 멀리 있으면 모른다고 한다."""
    if _ahead(spot, side) not in (3, 4, 5) or board.piece_type_at(spot) == chess.PAWN or board.color_at(spot) == (not side):
        return None  # 상대 기물이 선 칸에 눌러앉겠다고 하지는 않는다
    far = chasers(board, spot, side)
    if not far:
        return True
    return False if any(_kicks(board, p, spot) for p in far) else None


def _kicks(board: chess.Board, pawn: chess.Square, spot: chess.Square) -> bool:
    """폰이 지금 그 칸을 지키거나, 막히지 않고 한 수에 밀어 쫓을 수 있다."""
    side = board.color_at(pawn)
    if spot in board.attacks(pawn):
        return True
    step = 8 if side else -8
    one = pawn + step
    if board.piece_at(one) is None:
        if spot in chess.SquareSet(chess.BB_PAWN_ATTACKS[bool(side)][one]):
            return True
        home = _ahead(pawn, bool(side)) == 1
        return home and board.piece_at(one + step) is None and spot in chess.SquareSet(chess.BB_PAWN_ATTACKS[bool(side)][one + step])
    return False


def is_backward(board: chess.Board, pawn: chess.Square, side: chess.Color) -> bool | None:
    """pawn이 side가 노릴 만한 상대의 뒤처진 폰인가.

    옆 줄의 제 폰이 모두 앞서 나가 지켜 줄 수 없고, 바로 앞 칸을 side의 폰이 지켜서 나갈 수 없고, 겹친 폰이 아니면 맞다. 지금 제 폰이 지키고 있으면 아니다.
    """
    foe = not side
    if board.piece_at(pawn) != chess.Piece(chess.PAWN, foe):
        return None
    if any(board.piece_type_at(s) == chess.PAWN for s in board.attackers(foe, pawn)):
        return False
    beside = [p for p in board.pieces(chess.PAWN, foe) if abs(chess.square_file(p) - chess.square_file(pawn)) == 1]
    front = pawn + (8 if foe else -8)
    held = any(board.piece_type_at(s) == chess.PAWN for s in board.attackers(side, front))
    alone = len(board.pieces(chess.PAWN, foe) & chess.SquareSet(chess.BB_FILES[chess.square_file(pawn)])) == 1
    passed = all(_ahead(p, foe) > _ahead(pawn, foe) for p in beside)
    clear = board.piece_type_at(front) != chess.PAWN  # 폰끼리 맞부딪쳐 막힌 것은 뒤처졌다고 하기 어렵다
    return True if beside and alone and passed and held and clear and _ahead(pawn, foe) <= 3 else None


def denied(board: chess.Board, move: chess.Move) -> list[chess.Square]:
    """폰을 민 뒤 새로 지키게 되는 칸 가운데, 상대의 가벼운 기물이 지금 한 수에 갈 수 있는 칸."""
    side = board.turn
    then = board.copy(stack=False)
    then.push(move)
    new = then.attacks(move.to_square) - board.attacks(move.from_square)
    minors = board.pieces(chess.KNIGHT, not side) | board.pieces(chess.BISHOP, not side)
    return [s for s in new if any(s in board.attacks(m) and board.color_at(s) is not (not side) for m in minors)]


def holds(idea: Idea, board: chess.Board, spot: chess.Square, side: chess.Color) -> bool | None:
    if idea is Idea.HOLE:
        return is_hole(board, spot, side)
    return is_backward(board, spot, side) if idea is Idea.BACKWARD else None
