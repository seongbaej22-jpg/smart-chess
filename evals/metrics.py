"""코치가 근거와 함께 댄 수치(metrics)를 python-chess로 다시 센다.

수치의 뜻은 제품이 문서에 적어 둔 정의를 따르되, 계산은 제품 코드를 부르지 않고 여기서 따로 한다.
"""

from __future__ import annotations

from collections.abc import Callable

import chess

from evals import truth
from evals.answer import Evidence

WIDE_CENTER = tuple(chess.square(f, r) for r in range(2, 6) for f in range(2, 6))  # c3~f6
KINDS = {name: kind for kind, name in enumerate(chess.PIECE_NAMES) if name}
OFFICERS = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


def recompute(
    key: str, board: chess.Board, item: Evidence, *, mate: int | None = None
) -> float | None:
    """key의 실제 값. 뜻을 모르거나 판만 보고 셀 수 없는 수치는 None이며 채점하지 않는다."""
    if key == "mate_in":
        return None if mate is None else abs(mate)
    side, _, name = key.partition("_")
    if side in truth.SIDES:
        color = truth.color_of(side)
        if name in _BY_SIDE:
            return _BY_SIDE[name](board, color)
        if name == "heavy_on_file":
            return _heavy_on_file(board, item, color)
        if name.endswith("_moves") and (kind := KINDS.get(name.removesuffix("_moves"))):
            return _piece_room(board, item, color, kind)
        return None
    rule = _BY_ITEM.get(key)
    return rule(board, item) if rule is not None else None


# --- 양쪽을 견주는 수치 -------------------------------------------------------------


def _center_control(board: chess.Board, color: chess.Color) -> int:
    """넓은 중앙 16칸 가운데 상대보다 많은 기물로 노리는 칸."""
    return sum(
        len(board.attackers(color, s)) > len(board.attackers(not color, s)) for s in WIDE_CENTER
    )


def _legal_moves(board: chess.Board, color: chess.Color) -> int:
    enemy_king = board.king(not color)
    return sum(m.to_square != enemy_king for m in truth.seen_from(board, color).legal_moves)


def _extra_doubled(board: chess.Board, color: chess.Color) -> int:
    """겹친 파일마다 하나를 뺀 나머지 폰의 수."""
    return len(truth.doubled_pawns(board, color)) - len(truth.doubled_files(board, color))


def _near_king(board: chess.Board, color: chess.Color) -> chess.SquareSet:
    return chess.SquareSet(chess.BB_KING_ATTACKS[truth.king_square(board, color)])


def _king_attackers(board: chess.Board, color: chess.Color) -> int:
    zone = _near_king(board, color)
    return sum(
        bool(board.attacks(s) & zone) for kind in OFFICERS for s in board.pieces(kind, not color)
    )


_BY_SIDE: dict[str, Callable[[chess.Board, chess.Color], int]] = {
    "center_ctrl": _center_control,
    "legal_moves": _legal_moves,
    "isolated_pawns": lambda b, c: len(truth.isolated_pawns(b, c)),
    "doubled_pawns": _extra_doubled,
    "passed_pawns": lambda b, c: len(truth.passed_pawns(b, c)),
    "bishops": lambda b, c: len(b.pieces(chess.BISHOP, c)),
    "undeveloped": lambda b, c: len(truth.undeveloped(b, c)),
    "material": truth.material,
    "king_attackers": _king_attackers,
}


def _room(board: chess.Board, square: chess.Square) -> int:
    return len(truth.free_squares(board, square))


def _piece_room(
    board: chess.Board, item: Evidence, color: chess.Color, kind: chess.PieceType
) -> int | None:
    """근거의 주인공이면 그 기물이, 아니면 같은 종류에서 가장 활발한 기물이 갈 수 있는 칸."""
    pieces = board.pieces(kind, color)
    subject = _subject(board, item)
    if subject is not None and subject in pieces:
        return _room(board, subject)
    return max((_room(board, s) for s in pieces), default=None)


# --- 근거 하나에 딸린 수치 -----------------------------------------------------------


def _first(board: chess.Board, item: Evidence, color: chess.Color) -> chess.Square | None:
    """근거의 LED(막는 기물과 길 제외)에서 color의 첫 기물."""
    for group in item.leds:
        if group.role in ("advantage", "weakness"):
            for square in map(chess.parse_square, group.squares):
                if board.color_at(square) == color:
                    return square
    return None


def _subject(board: chess.Board, item: Evidence) -> chess.Square | None:
    return _first(board, item, truth.color_of(item.side))


def _other(board: chess.Board, item: Evidence) -> chess.Square | None:
    return _first(board, item, not truth.color_of(item.side))


def _file(board: chess.Board, item: Evidence) -> chess.SquareSet | None:
    """근거에 나온 룩이나 퀸이 선 파일."""
    for square in (_subject(board, item), _other(board, item)):
        if square is not None and board.piece_type_at(square) in (chess.ROOK, chess.QUEEN):
            return chess.SquareSet(chess.BB_FILES[chess.square_file(square)])
    return None


def _pawns_on_file(board: chess.Board, item: Evidence) -> int | None:
    file = _file(board, item)
    return None if file is None else len(file & board.pawns)


def _heavy_on_file(board: chess.Board, item: Evidence, color: chess.Color) -> int | None:
    file = _file(board, item)
    if file is None:
        return None
    return len(file & (board.rooks | board.queens) & board.occupied_co[color])


def _blockers(board: chess.Board, item: Evidence) -> int | None:
    attacker = _other(board, item)
    if attacker is None:
        return None
    for line in truth.king_files(board, truth.color_of(item.side)):
        if line.attacker == chess.square_name(attacker):
            return len(line.blockers)
    return None


def _aimed(board: chess.Board, square: chess.Square | None, *, friends: bool) -> int | None:
    color = board.color_at(square) if square is not None else None
    if square is None or color is None:
        return None
    return len(board.attackers(color if friends else not color, square))


def _blocker(item: Evidence) -> chess.Square | None:
    return chess.parse_square(item.blockers[0]) if item.blockers else None


def _with_subject(count: Callable[[chess.Board, chess.Square, chess.Color], int]) -> _ItemRule:
    def rule(board: chess.Board, item: Evidence) -> int | None:
        square = _subject(board, item)
        return None if square is None else count(board, square, truth.color_of(item.side))

    return rule


_ItemRule = Callable[[chess.Board, Evidence], "int | None"]


def _attacked_near_king(board: chess.Board, item: Evidence) -> int:
    owner = truth.color_of(item.side)
    return sum(board.is_attacked_by(not owner, s) for s in _near_king(board, owner))


def _king_exits(board: chess.Board, item: Evidence) -> int:
    """킹이 맨 뒷줄을 벗어나 안전하게 나갈 수 있는 칸."""
    owner = truth.color_of(item.side)
    home = chess.square_rank(truth.king_square(board, owner))
    return sum(
        chess.square_rank(s) != home
        and board.color_at(s) != owner
        and not board.is_attacked_by(not owner, s)
        for s in _near_king(board, owner)
    )


def _pawn_guards(board: chess.Board, square: chess.Square, by: chess.Color) -> int:
    return len(board.attackers(by, square) & board.pieces(chess.PAWN, by))


def _front_guards(board: chess.Board, square: chess.Square, color: chess.Color) -> int:
    return _pawn_guards(board, square + (8 if color == chess.WHITE else -8), not color)


def _chasers(board: chess.Board, square: chess.Square, color: chess.Color) -> int:
    """앞으로 나아가 이 칸을 공격할 수 있는, 옆 파일의 상대 폰."""
    return sum(
        abs(chess.square_file(p) - chess.square_file(square)) == 1
        and truth.advance(p, color) > truth.advance(square, color)
        for p in board.pieces(chess.PAWN, not color)
    )


def _central_same_color(board: chess.Board, square: chess.Square, color: chess.Color) -> int:
    """비숍과 같은 색 칸에 있고 두 번째 줄을 벗어난 자기편 c~f파일 폰."""
    pawns = map(chess.parse_square, truth.same_color_pawns(board, square))
    return sum(2 <= chess.square_file(p) <= 5 and truth.advance(p, color) >= 3 for p in pawns)


def _safe_exits(board: chess.Board, square: chess.Square, color: chess.Color) -> int:
    """옮긴 뒤 서로 최선으로 주고받아도 손해 보지 않는 칸."""
    view = truth.seen_from(board, color)
    safe = 0
    for move in list(view.legal_moves):
        if move.from_square != square:
            continue
        victim = view.piece_type_at(move.to_square)
        view.push(move)
        lost = truth.exchange(view, move.to_square)
        view.pop()
        safe += (truth.VALUE[victim] if victim is not None else 0) >= lost
    return safe


def _enemy_pawns_on_rank(board: chess.Board, square: chess.Square, color: chess.Color) -> int:
    rank = chess.SquareSet(chess.BB_RANKS[chess.square_rank(square)])
    return len(rank & board.pieces(chess.PAWN, not color))


def _pinned(board: chess.Board, item: Evidence) -> chess.Square | None:
    """LED로 짚은 칸 가운데 실제로 묶인 기물."""
    for victim in chess.COLORS:
        for pin in truth.pins(board, victim):
            if pin.pinner in item.squares and pin.pinned in item.squares:
                return chess.parse_square(pin.pinned)
    return None


def _pinned_room(board: chess.Board, item: Evidence) -> int | None:
    square = _pinned(board, item)
    return None if square is None else _room(board, square)


def _absolute(board: chess.Board, item: Evidence) -> int | None:
    square = _pinned(board, item)
    color = board.color_at(square) if square is not None else None
    if square is None or color is None:
        return None
    return int(board.is_pinned(color, square))


_BY_ITEM: dict[str, _ItemRule] = {
    "pawns_on_file": _pawns_on_file,
    "blockers": _blockers,
    "blocker_attackers": lambda b, i: _aimed(b, _blocker(i), friends=False),
    "blocker_defenders": lambda b, i: _aimed(b, _blocker(i), friends=True),
    "pawn_attackers": lambda b, i: _aimed(b, _subject(b, i), friends=False),
    "piece_attackers": lambda b, i: _aimed(b, _subject(b, i), friends=False),
    "piece_defenders": lambda b, i: _aimed(b, _subject(b, i), friends=True),
    # 고립 폰은 모든 자기편 기물이 지키는 수, 뒤처진 폰은 폰이 지키는 수다
    "pawn_defenders": lambda b, i: (
        _with_subject(lambda bb, s, c: _pawn_guards(bb, s, c))(b, i)
        if i.concept == "backward_pawn"
        else _aimed(b, _subject(b, i), friends=True)
    ),
    "attacked_squares_near_king": _attacked_near_king,
    "castling_rights": lambda b, i: int(b.has_castling_rights(truth.color_of(i.side))),
    "open_center_files": lambda b, _: len(truth.open_files(b) & {"d", "e"}),
    "king_escape_squares": _king_exits,
    "squares_to_promotion": _with_subject(lambda _, s, c: 8 - truth.advance(s, c)),
    "front_square_guards": _with_subject(_front_guards),
    "pawn_supporters": _with_subject(lambda b, s, c: _pawn_guards(b, s, c)),
    "pawn_chasers": _with_subject(_chasers),
    "same_color_pawns": _with_subject(_central_same_color),
    "escape_squares": _with_subject(_safe_exits),
    "pawns_on_rank": _with_subject(_enemy_pawns_on_rank),
    "pinned_piece_moves": _pinned_room,
    "absolute_pin": _absolute,
}
