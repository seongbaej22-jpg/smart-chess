"""코치가 근거와 함께 댄 수치(metrics)를 python-chess로 다시 센다.

수치의 뜻은 제품이 문서에 적어 둔 정의를 따르되, 계산은 제품 코드를 부르지 않고 여기서 따로 한다.
"""

from __future__ import annotations

from collections.abc import Callable

import chess

from evals import truth
from evals.answer import Evidence
from evals.claims import positions
from evals.truth import OFFICERS, WIDE_CENTER

KINDS = {name: kind for kind, name in enumerate(chess.PIECE_NAMES) if name}
HEAVY = (chess.ROOK, chess.QUEEN)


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
        for unit, count in _BY_PIECE.items():
            if name.endswith(unit) and (kind := KINDS.get(name.removesuffix(unit))):
                return _piece_pair(board, item, color, kind, count)
        return None
    rule = _BY_ITEM.get(key)
    return rule(board, item) if rule is not None else None


# --- 양쪽을 견주는 수치 -------------------------------------------------------------


def _center_control(board: chess.Board, color: chess.Color) -> int:
    """넓은 중앙 16칸 가운데 상대보다 많은 기물로 노리는 칸."""
    return sum(
        len(board.attackers(color, s)) > len(board.attackers(not color, s)) for s in WIDE_CENTER
    )


def _entries(board: chess.Board, color: chess.Color) -> int:
    """그렇게 지배하는 중앙 칸 가운데 상대 진영에 있는 칸."""
    return sum(
        truth.advance(s, color) >= 5
        and len(board.attackers(color, s)) > len(board.attackers(not color, s))
        for s in WIDE_CENTER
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
    "entry_squares": _entries,
    "forward_squares": lambda b, c: len(truth.army_forward(b, c)),
}


def _room(board: chess.Board, square: chess.Square) -> int:
    return len(truth.free_squares(board, square))


_BY_PIECE: dict[str, Callable[[chess.Board, chess.Square], int]] = {
    "_moves": _room,
    "_forward_squares": lambda b, s: len(truth.forward_squares(b, s)),
}


def _piece_pair(
    board: chess.Board,
    item: Evidence,
    color: chess.Color,
    kind: chess.PieceType,
    count: Callable[[chess.Board, chess.Square], int],
) -> int | None:
    """근거의 주인공이면 그 기물에서, 아니면 같은 종류에서 가장 활발한 기물에서 센 칸."""
    pieces = board.pieces(kind, color)
    subject = _subject(board, item)
    if subject is not None and subject in pieces:
        return count(board, subject)
    return max((count(board, s) for s in pieces), default=None)


# --- 근거 하나에 딸린 수치 -----------------------------------------------------------


def _first(board: chess.Board, item: Evidence, color: chess.Color) -> chess.Square | None:
    """코치가 이 근거에서 든 color의 첫 기물."""
    named = (item.subject, *item.others)
    return next(
        (s for s in map(chess.parse_square, filter(None, named)) if board.color_at(s) == color), None
    )


def _subject(board: chess.Board, item: Evidence) -> chess.Square | None:
    return _first(board, item, truth.color_of(item.side))


def _other(board: chess.Board, item: Evidence) -> chess.Square | None:
    return _first(board, item, not truth.color_of(item.side))


def _file(board: chess.Board, item: Evidence) -> chess.SquareSet | None:
    """근거에 나온 룩이나 퀸이 선 파일."""
    for square in (_subject(board, item), _other(board, item)):
        if square is not None and board.piece_type_at(square) in HEAVY:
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
    """룩이나 퀸에서 킹 앞까지 가는 길에 선 기물. 킹 옆 파일이면 킹과 같은 줄의 칸까지 길로 센다."""
    attacker = _other(board, item)
    if attacker is None:
        return None
    king = truth.king_square(board, truth.color_of(item.side))
    for line in truth.king_files(board, truth.color_of(item.side)):
        if line.attacker == chess.square_name(attacker):
            door = chess.square(chess.square_file(attacker), chess.square_rank(king))
            return len(line.blockers) + (door != king and board.piece_at(door) is not None)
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


# --- 타깃 하나에 겹친 화력 ----------------------------------------------------------------


def _on_target(count: Callable[[chess.Board, chess.Square, chess.Color], int]) -> _ItemRule:
    """화력이 꽂힌다고 한 첫 칸에서, 이득을 보는 쪽을 공격하는 쪽으로 보고 센다."""

    def rule(board: chess.Board, item: Evidence) -> int | None:
        if not item.aimed or item.favors not in truth.SIDES:
            return None
        return count(board, chess.parse_square(item.aimed[0]), truth.color_of(item.favors))

    return rule


def _hole(board: chess.Board, square: chess.Square, by: chess.Color) -> int:
    """상대 폰이 앞으로도 공격할 수 없는 4~6랭크 칸."""
    return int(
        4 <= truth.advance(square, by) <= 6
        and bool(board.pieces(chess.PAWN, not by))
        and not truth.pawn_chasers(board, square, by)
    )


def _tied_defenders(board: chess.Board, item: Evidence) -> int | None:
    """자리를 비우면 타깃을 잃는 수비 기물의 수. 코치가 든 타깃을 모두 본다."""
    if not item.aimed or item.favors not in truth.SIDES:
        return None
    by, tied = truth.color_of(item.favors), set()
    for target in map(chess.parse_square, item.aimed):
        guards = truth.free_attackers(board, target, not by)
        if board.color_at(target) != (not by):
            hits = len(truth.free_attackers(board, target, by))
            if hits and hits == len(guards):
                tied |= {s for s in guards if board.piece_type_at(s) in OFFICERS}
        elif not _loses(board, target, by):
            tied |= {s for s in guards if _loses(_without(board, s), target, by)}
    return len(tied)


def _loses(board: chess.Board, target: chess.Square, by: chess.Color) -> bool:
    return truth.exchange(truth.seen_from(board, by), target) > 0


def _without(board: chess.Board, square: chess.Square) -> chess.Board:
    view = board.copy(stack=False)
    view.remove_piece_at(square)
    return view


def _king_ring(board: chess.Board, item: Evidence) -> dict[chess.Square, set[chess.Square]]:
    """불리한 쪽 킹과 옆 칸마다, 그 칸을 노리는 상대 기물(폰과 킹 제외)."""
    by = truth.color_of(item.favors)
    king = truth.king_square(board, not by)
    return {
        s: {a for a in truth.free_attackers(board, s, by) if board.piece_type_at(a) in OFFICERS}
        for s in (king, *chess.SquareSet(chess.BB_KING_ATTACKS[king]))
    }


def _ring_attackers(board: chess.Board, item: Evidence) -> int:
    return len(set().union(*_king_ring(board, item).values()))


def _ring_overlaps(board: chess.Board, item: Evidence) -> int:
    ring = _king_ring(board, item)
    return sum(len(hunters) >= 2 and board.piece_type_at(s) != chess.KING for s, hunters in ring.items())


def _stops_castling(*, long: bool) -> _ItemRule:
    """주인공 룩이나 퀸이 상대의 캐슬링 길을 공격하는지. 양쪽 다 막으면 긴 쪽만 센다."""

    def rule(board: chess.Board, item: Evidence) -> int | None:
        square = _subject(board, item)
        if square is None:
            return None
        enemy = not truth.color_of(item.side)
        mine = truth.names(board.attacks(square) & board.pin(not enemy, square))
        stopped = {way: bool(mine & truth.castling_stoppers(board, enemy, long=way)) for way in (True, False)}
        return int(stopped[True] if long else stopped[False] and not stopped[True])

    return rule


def _battery_partners(board: chess.Board, square: chess.Square, color: chess.Color) -> int:
    """한 수 만에 빈칸으로 옮겨 주인공과 같은 파일에서 이어질 수 있는 룩과 퀸."""
    file = chess.SquareSet(chess.BB_FILES[chess.square_file(square)])
    return sum(
        any(
            board.piece_at(t) is None and not chess.SquareSet.between(square, t) & board.occupied
            for t in map(chess.parse_square, truth.free_squares(board, s))
            if t in file
        )
        for kind in HEAVY
        for s in board.pieces(kind, color)
        if s not in file
    )


def _forked(board: chess.Board, item: Evidence) -> int | None:
    """시연 수순의 어느 국면에서, 코치가 든 기물을 모두 함께 노리는 기물이 노리는 수."""
    for view in positions(board, item):
        for square in chess.SquareSet(view.occupied_co[truth.color_of(item.favors)]):
            hit = truth.fork_squares(view, square)
            if hit and set(item.others) <= hit:
                return len(item.others)
    return None if item.concept != "fork" else 0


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
    "pawn_chasers": _with_subject(lambda b, s, c: len(truth.pawn_chasers(b, s, c))),
    "same_color_pawns": _with_subject(_central_same_color),
    "escape_squares": _with_subject(_safe_exits),
    "pawns_on_rank": _with_subject(_enemy_pawns_on_rank),
    "attacker_count": _on_target(lambda b, s, by: len(truth.free_attackers(b, s, by))),
    "defender_count": _on_target(lambda b, s, by: len(truth.free_attackers(b, s, not by))),
    "is_pawn_undefendable_hole": _on_target(_hole),
    "tied_defender_count": _tied_defenders,
    "entry_squares": lambda b, i: _entries(b, truth.color_of(i.favors)),
    "king_zone_attackers": _ring_attackers,
    "overlapped_squares": _ring_overlaps,
    "on_open_file": _with_subject(lambda b, s, _: int(not b.pawns & chess.BB_FILES[chess.square_file(s)])),
    "stops_long_castling": _stops_castling(long=True),
    "stops_short_castling": _stops_castling(long=False),
    "battery_partners": _with_subject(_battery_partners),
    "rank_from_own_side": _with_subject(lambda _, s, c: truth.advance(s, c)),
    "targets": _forked,
    "pinned_piece_moves": _pinned_room,
    "absolute_pin": _absolute,
}
