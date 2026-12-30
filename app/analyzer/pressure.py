"""칸마다 누구의 화력이 겹치는지 센다(화력 지도).

"열린 파일이 있다" 같은 모양만으로는 왜 좋은지 알 수 없다. 그래서 모든 근거를 '어느 칸(타깃)을 누가
겨누고, 누가 지키느라 묶였고, 무엇이 막고 있는가'로 바꿔 판에서 다시 세어 볼 수 있게 한다.

타깃을 찾는 탐지기는 네 가지다.
- weak_squares: 상대 폰이 다시는 지킬 수 없는 칸(구멍)에 화력이 겹친 곳
- cross_fires: 상대 기물 하나를 서로 다른 선으로 함께 겨누는 곳
- king_zone: 상대 킹과 그 옆 8칸에 모인 화력
- invasion: 룩이나 퀸이 열린 줄이나 6~7번째 줄에서 실제로 겨누는 것
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

import chess

from app.analyzer.fact_extractor import best_exchange
from app.core.schemas import PieceKind, Schema, Square

OFFICERS = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
HEAVY = (chess.ROOK, chess.QUEEN)
_MAX_ENTRIES = 2


class LineType(StrEnum):
    FILE = "file"
    RANK = "rank"
    DIAGONAL = "diagonal"
    KNIGHT = "knight"
    PAWN = "pawn"


class PressureAttacker(Schema):
    square: Square
    piece: PieceKind
    line_type: LineType


class PressureDefender(Schema):
    square: Square
    piece: PieceKind
    is_tied_down: bool  # 자리를 비우면 타깃을 잃거나 공격이 수비보다 많아진다


class PressureBlocker(Schema):
    square: Square
    piece: PieceKind


class TargetPressure(Schema):
    """근거 하나의 증명. 겨눌 타깃이 없는 근거(비숍 쌍 등)는 target_squares가 비어 있다."""

    target_squares: tuple[Square, ...] = ()  # 첫 칸이 주 타깃이다
    attackers: tuple[PressureAttacker, ...] = ()
    defenders: tuple[PressureDefender, ...] = ()
    blockers: tuple[PressureBlocker, ...] = ()
    metrics: dict[str, int] = {}  # 공격 수와 수비 수는 주 타깃 한 칸에서 센 값이다

    @property
    def tied(self) -> tuple[PressureDefender, ...]:
        return tuple(d for d in self.defenders if d.is_tied_down)


# --- 화력 세기 ------------------------------------------------------------------


def line_type(board: chess.Board, attacker: chess.Square, target: chess.Square) -> LineType:
    match board.piece_type_at(attacker):
        case chess.PAWN:
            return LineType.PAWN
        case chess.KNIGHT:
            return LineType.KNIGHT
    if chess.square_file(attacker) == chess.square_file(target):
        return LineType.FILE
    if chess.square_rank(attacker) == chess.square_rank(target):
        return LineType.RANK
    return LineType.DIAGONAL


def attackers_of(
    board: chess.Board, square: chess.Square, color: chess.Color
) -> list[chess.Square]:
    """square를 겨누는 color의 기물. 핀에 묶여 그 칸으로 갈 수 없는 기물은 뺀다."""
    return [
        s
        for s in _in_order(board.attackers(color, square), color)
        if square in board.pin(color, s)
    ]


def officers_of(
    board: chess.Board, square: chess.Square, color: chess.Color
) -> list[chess.Square]:
    return [s for s in attackers_of(board, square, color) if board.piece_type_at(s) in OFFICERS]


def winnable(board: chess.Board, square: chess.Square, by: chess.Color) -> bool:
    """by가 지금 둘 차례라면 square의 기물을 잡아 이득을 보는가."""
    return best_exchange(_turn(board, by), square) > 0


def tied_defenders(
    board: chess.Board, target: chess.Square, by: chess.Color
) -> list[chess.Square]:
    """by가 겨누는 target을 지키느라 자리를 비울 수 없는 기물.

    기물이 선 칸이면 비웠을 때 실제로 잡혀 손해가 나는지 교환을 끝까지 계산하고, 빈칸이면 공격 수가
    수비 수를 넘게 되는지 센다. 이미 잡을 수 있는 타깃은 지키는 데 실패한 것이라 묶였다고 하지 않는다.
    """
    guards = attackers_of(board, target, not by)
    if not attackers_of(board, target, by):
        return []  # 아직 겨누는 기물이 없다. 비키면 길이 열리는 기물은 지키는 것이 아니라 막는 것이다
    if board.color_at(target) != (not by):
        hits = len(attackers_of(board, target, by))
        pieces = [s for s in guards if board.piece_type_at(s) in OFFICERS]
        return pieces if hits and hits == len(guards) else []
    if winnable(board, target, by):
        return []
    return [s for s in guards if winnable(_without(board, s), target, by)]


def pressure_on(
    board: chess.Board,
    targets: Iterable[chess.Square],
    by: chess.Color,
    *,
    attackers: Iterable[chess.Square] | None = None,
    blockers: Iterable[chess.Square] = (),
    **metrics: int,
) -> TargetPressure:
    """targets에 꽂힌 by의 화력을 모은다. attackers를 주면 그 기물만 공격 기물로 적는다."""
    goals = list(dict.fromkeys(targets))
    if not goals:
        return TargetPressure(blockers=_blockers(board, blockers), metrics=metrics)
    lines: dict[chess.Square, LineType] = {}
    guards: dict[chess.Square, bool] = {}
    chosen = None if attackers is None else set(attackers)
    for goal in goals:
        for square in attackers_of(board, goal, by):
            if chosen is None or square in chosen:
                lines.setdefault(square, line_type(board, square, goal))
        tied = tied_defenders(board, goal, by)
        for square in attackers_of(board, goal, not by):
            guards[square] = guards.get(square, False) or square in tied
    main = goals[0]
    counted = {
        "attacker_count": len(attackers_of(board, main, by)),
        "defender_count": len(attackers_of(board, main, not by)),
        "is_pawn_undefendable_hole": int(is_hole(board, main, by)),
        "tied_defender_count": sum(guards.values()),
    }
    return TargetPressure(
        target_squares=tuple(chess.square_name(s) for s in goals),
        attackers=tuple(
            PressureAttacker(square=chess.square_name(s), piece=_kind(board, s), line_type=line)
            for s, line in lines.items()
        ),
        defenders=tuple(
            PressureDefender(square=chess.square_name(s), piece=_kind(board, s), is_tied_down=tied)
            for s, tied in guards.items()
        ),
        blockers=_blockers(board, blockers),
        metrics=counted | metrics,
    )


def _blockers(
    board: chess.Board, squares: Iterable[chess.Square]
) -> tuple[PressureBlocker, ...]:
    return tuple(
        PressureBlocker(square=chess.square_name(s), piece=_kind(board, s)) for s in squares
    )


# --- 탐지기 1: 상대 폰이 지킬 수 없는 칸 ----------------------------------------------


@dataclass(frozen=True)
class WeakSquare:
    square: chess.Square
    attackers: tuple[chess.Square, ...]  # 폰을 뺀 공격 기물
    margin: int  # 공격 수 - 수비 수


def is_hole(board: chess.Board, square: chess.Square, by: chess.Color) -> bool:
    """by가 노리는 4~6번째 줄 칸 가운데, 상대 폰이 앞으로도 공격할 수 없는 칸이면 True."""
    if not 3 <= _rank(square, by) <= 5:
        return False
    enemy = board.pieces(chess.PAWN, not by)
    if not enemy:
        return False  # 폰이 없으면 모든 칸이 그러므로 약점이라고 할 수 없다
    file = chess.square_file(square)
    return not any(
        abs(chess.square_file(p) - file) == 1 and _rank(p, by) > _rank(square, by) for p in enemy
    )


def weak_squares(board: chess.Board, by: chess.Color) -> list[WeakSquare]:
    """화력이 겹친 구멍. 폰이나 상대 기물이 이미 선 칸은 뺀다."""
    found = []
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is not None and (piece.color != by or piece.piece_type == chess.PAWN):
            continue
        if not is_hole(board, square, by):
            continue
        officers = officers_of(board, square, by)
        margin = len(attackers_of(board, square, by)) - len(attackers_of(board, square, not by))
        if officers and margin >= 0 and (len(officers) >= 2 or margin > 0):
            found.append(WeakSquare(square, tuple(officers), margin))
    return sorted(
        found,
        key=lambda w: (
            -_rank(w.square, by),
            -len(w.attackers),
            -w.margin,
            _view(w.square, by),
        ),
    )


# --- 탐지기 2: 서로 다른 선의 협공 ----------------------------------------------------


@dataclass(frozen=True)
class CrossFire:
    target: chess.Square
    attackers: tuple[chess.Square, ...]
    margin: int  # 공격 수 - 수비 수
    tied: tuple[chess.Square, ...]


def cross_fires(board: chess.Board, by: chess.Color) -> list[CrossFire]:
    """by의 기물 둘 이상이 서로 다른 선으로 겨누고, 수비가 남아돌지 않는 상대 기물."""
    found = []
    for target in chess.SquareSet(board.occupied_co[not by] & ~board.kings):
        attackers = [
            s for s in attackers_of(board, target, by) if board.piece_type_at(s) != chess.KING
        ]
        if len({_direction(board, s, target) for s in attackers}) < 2:
            continue
        margin = len(attackers) - len(attackers_of(board, target, not by))
        tied = tied_defenders(board, target, by)
        if margin >= 0 or any(board.piece_type_at(s) in HEAVY for s in tied):
            found.append(CrossFire(target, tuple(attackers), margin, tuple(tied)))
    return sorted(
        found, key=lambda c: (-c.margin, -len(c.tied), -len(c.attackers), _view(c.target, by))
    )


def _direction(
    board: chess.Board, attacker: chess.Square, target: chess.Square
) -> tuple[int, int, int]:
    """같은 줄에 겹쳐 선 룩과 퀸은 한 방향으로, 나이트와 폰은 저마다 다른 방향으로 본다."""
    if board.piece_type_at(attacker) in (chess.KNIGHT, chess.PAWN):
        return (attacker, 0, 0)
    file = chess.square_file(target) - chess.square_file(attacker)
    rank = chess.square_rank(target) - chess.square_rank(attacker)
    return (-1, _sign(file), _sign(rank))


# --- 탐지기 3: 킹 주변의 화력 ---------------------------------------------------------


@dataclass(frozen=True)
class KingZone:
    king: chess.Square
    attackers: tuple[chess.Square, ...]  # 킹 존을 겨누는 기물(폰과 킹 제외)
    # 공격 쪽 기물이 이미 서 있는 칸은 겨누는 타깃이 아니라 받쳐 주는 칸이므로 아래 둘에서 뺀다
    overlaps: tuple[chess.Square, ...]  # 둘 이상이 함께 겨누는 칸. 수비가 모자란 칸이 먼저다
    hits: tuple[chess.Square, ...]  # 하나라도 겨누는 칸 전체


def king_zone(board: chess.Board, defender: chess.Color) -> KingZone | None:
    """defender의 킹과 옆 8칸을 겨누는 상대 기물을 센다."""
    king = board.king(defender)
    if king is None:
        return None
    zone = chess.SquareSet(chess.BB_KING_ATTACKS[king]) | chess.SquareSet([king])
    aimed = {s: officers_of(board, s, not defender) for s in zone}
    attackers = _in_order({a for group in aimed.values() for a in group}, not defender)

    def need(square: chess.Square) -> tuple[int, int, tuple[int, int]]:
        guards = [s for s in attackers_of(board, square, defender) if s != king]
        return (len(guards) - len(aimed[square]), -len(aimed[square]), _view(square, not defender))

    spots = [s for s, group in aimed.items() if group and s != king]
    hits = sorted((s for s in spots if board.color_at(s) != (not defender)), key=need)
    return KingZone(
        king=king,
        attackers=tuple(attackers),
        overlaps=tuple(s for s in hits if len(aimed[s]) >= 2),
        hits=tuple(hits),
    )


# --- 탐지기 4: 열린 줄과 6~7번째 줄 침투 ------------------------------------------------


class CastlingSide(StrEnum):
    SHORT = "short"
    LONG = "long"


@dataclass(frozen=True)
class Invasion:
    """룩이나 퀸 하나가 실제로 겨누는 것."""

    open_file: bool  # 폰이 하나도 없는 파일에 서 있다
    prey: tuple[chess.Square, ...]  # 겨누는 상대 폰과 기물. 약한 것이 먼저다
    entries: tuple[chess.Square, ...]  # 그 파일로 들어갈 수 있는 6~7번째 줄 칸
    castling: CastlingSide | None  # 이 기물 때문에 상대가 못 하는 캐슬링
    castling_squares: tuple[chess.Square, ...]  # 그 캐슬링에서 킹이 지나야 하는, 공격받는 칸
    partners: tuple[chess.Square, ...]  # 한 수 만에 같은 파일로 합류할 수 있는 동료 룩과 퀸

    @property
    def targets(self) -> tuple[chess.Square, ...]:
        return (*self.prey[:2], *self.castling_squares, *self.entries[:_MAX_ENTRIES])


def invasion(board: chess.Board, square: chess.Square) -> Invasion:
    color = board.color_at(square)
    assert color is not None
    enemy, file = not color, chess.SquareSet(chess.BB_FILES[chess.square_file(square)])
    reach = board.attacks(square) & board.pin(color, square)

    def weakness(target: chess.Square) -> tuple[bool, int, int, tuple[int, int]]:
        hits = len(attackers_of(board, target, color))
        guards = len(attackers_of(board, target, enemy))
        return (not winnable(board, target, color), guards - hits, -hits, _view(target, color))

    prey = sorted(reach & board.occupied_co[enemy] & ~board.kings, key=weakness)
    side, passing = _castling_stopped(board, reach, enemy)
    entries = [
        s
        for s in reach & file
        if 5 <= _rank(s, color) <= 6
        and board.piece_at(s) is None
        and not board.attackers(enemy, s) & board.pieces(chess.PAWN, enemy)
    ]
    partners = [
        s
        for kind in HEAVY
        for s in board.pieces(kind, color)
        if s != square
        and s not in file
        and any(
            board.piece_at(t) is None and _joined(board, square, t)
            for t in board.attacks(s) & board.pin(color, s) & file
        )
    ]
    return Invasion(
        open_file=not file & board.pawns,
        prey=tuple(prey),
        entries=tuple(sorted(entries, key=lambda s: -_rank(s, color))),
        castling=side,
        castling_squares=passing,
        partners=tuple(_in_order(partners, color)),
    )


def _joined(board: chess.Board, square: chess.Square, spot: chess.Square) -> bool:
    return not chess.SquareSet.between(square, spot) & board.occupied


def _castling_stopped(
    board: chess.Board, reach: chess.SquareSet, enemy: chess.Color
) -> tuple[CastlingSide | None, tuple[chess.Square, ...]]:
    """킹은 공격받는 칸을 지나 캐슬링할 수 없다. 길이 막혀 있는지와 상관없이 그 칸만 본다."""
    home = 0 if enemy == chess.WHITE else 7
    for side, allowed, files in (
        (CastlingSide.LONG, board.has_queenside_castling_rights(enemy), (3, 2)),
        (CastlingSide.SHORT, board.has_kingside_castling_rights(enemy), (5, 6)),
    ):
        squares = tuple(s for f in files if (s := chess.square(f, home)) in reach)
        if allowed and squares:
            return side, squares
    return None, ()


# --- 도우미 --------------------------------------------------------------------


def _turn(board: chess.Board, color: chess.Color) -> chess.Board:
    view = board.copy(stack=False)
    if view.turn != color:
        view.turn = color
        view.ep_square = None
    return view


def _without(board: chess.Board, square: chess.Square) -> chess.Board:
    view = board.copy(stack=False)
    view.remove_piece_at(square)
    return view


def _rank(square: chess.Square, color: chess.Color) -> int:
    rank = chess.square_rank(square)
    return rank if color == chess.WHITE else 7 - rank


def _view(square: chess.Square, color: chess.Color) -> tuple[int, int]:
    return chess.square_file(square), _rank(square, color)


def _in_order(squares: Iterable[chess.Square], color: chess.Color) -> list[chess.Square]:
    """color 쪽에서 볼 때 앞에 나간 기물부터. 색을 뒤집어도 같은 순서가 나온다."""
    return sorted(squares, key=lambda s: (-_rank(s, color), chess.square_file(s)))


def _kind(board: chess.Board, square: chess.Square) -> PieceKind:
    kind = board.piece_type_at(square)
    assert kind is not None
    return PieceKind(chess.piece_name(kind))


def _sign(value: int) -> int:
    return (value > 0) - (value < 0)
