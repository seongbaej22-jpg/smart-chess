"""칸마다 누구의 화력이 겹치는지 센다(화력 지도).

"열린 파일이 있다" 같은 모양만으로는 왜 좋은지 알 수 없다. 그래서 모든 근거를 '어느 칸(타깃)을 누가
겨누고, 누가 지키느라 묶였고, 무엇이 막고 있는가'로 바꿔 판에서 다시 세어 볼 수 있게 한다.

타깃을 찾는 탐지기는 네 가지다.
- weak_squares: 상대 폰이 다시는 지킬 수 없는 칸(구멍)에 화력이 겹친 곳
- cross_fires: 상대 기물 하나를 서로 다른 선으로 함께 겨누는 곳
- king_zone: 상대 킹과 그 옆 8칸에 모인 화력
- invasion: 룩이나 퀸이 열린 줄이나 6~7번째 줄에서 실제로 겨누는 것

공격 수와 수비 수는 board.attackers()만으로 세지 않는다. 같은 줄에서 앞선 자기편 룩, 비숍, 퀸 뒤에 겹쳐
선 기물(X-ray 배터리)도 앞의 기물이 잡고 나면 이어서 닿으므로 함께 센다(fire_on).

여기까지는 지금 판에 이미 겹친 화력이다(0수). one_ply_moves와 pressure_points는 지금은 버티지만
한 수면 무너지는 타깃을 합법 수로 찾는다. 공격을 하나 늘리는 수(증원)와, 묶인 수비 기물을 잡거나
쫓는 수(수비 제거)다. escape_route는 가운데 남은 킹이 캐슬링으로 피해도 방패 폰이 뚫리는지 두어 본다.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache

import chess

from app.analyzer.fact_extractor import PIECE_VALUES, best_exchange, exchange_gain
from app.core.schemas import PieceKind, Schema, Square, UciMove

OFFICERS = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
HEAVY = (chess.ROOK, chess.QUEEN)
SLIDERS = (chess.BISHOP, chess.ROOK, chess.QUEEN)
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
    xray: bool = False  # 앞선 자기편 룩, 비숍, 퀸 뒤에 겹쳐 서서 타깃까지 이어 닿는다


class PressureDefender(Schema):
    square: Square
    piece: PieceKind
    is_tied_down: bool  # 자리를 비우면 타깃을 잃거나 공격이 수비보다 많아진다


class PotentialAttacker(Schema):
    """지금은 타깃을 겨누지 않지만, 안전한 한 수로 공격선에 합류하는 기물."""

    square: Square
    piece: PieceKind
    to: Square
    move: UciMove
    target: Square


class CastlingSide(StrEnum):
    SHORT = "short"
    LONG = "long"


class EscapeRoute(Schema):
    """가운데 남은 킹이 캐슬링으로 피해도 방패 폰이 뚫리는 모습. 실제로 두어 보고 확인한 것만 적는다."""

    wing: CastlingSide
    shield: Square  # 뚫리는 방패 폰(h2 등)
    attackers: tuple[Square, ...]  # 그 폰을 겨누는 기물. 겹쳐 선 기물도 넣는다
    guard: Square | None = None  # 킹 말고 그 폰을 지키는 유일한 기물
    remover: UciMove | None = None  # 그 수비 기물을 손해 없이 잡는 수. None이면 바로 뚫린다


class PressureBlocker(Schema):
    square: Square
    piece: PieceKind


class PressureMove(Schema):
    """지금은 버티는 타깃을 무너뜨리는 한 수."""

    move: UciMove
    target: Square
    guard: Square | None = None  # 수비 제거라면 이 수로 잡거나 쫓는 수비 기물
    wins: bool  # 그다음 타깃을 잡으면 이득인지. False면 공격 수가 수비 수보다 많아지기만 한다
    played: bool = False  # 엔진의 좋은 수순이 실제로 두는 수


class TargetPressure(Schema):
    """근거 하나의 증명. 겨눌 타깃이 없는 근거(비숍 쌍 등)는 target_squares가 비어 있다."""

    target_squares: tuple[Square, ...] = ()  # 첫 칸이 주 타깃이다
    attackers: tuple[PressureAttacker, ...] = ()
    defenders: tuple[PressureDefender, ...] = ()
    blockers: tuple[PressureBlocker, ...] = ()
    metrics: dict[str, int] = {}  # 공격 수와 수비 수는 주 타깃 한 칸에서 센 값이다
    reinforcer_moves: tuple[PressureMove, ...] = ()  # 한 수 증원
    remover_moves: tuple[PressureMove, ...] = ()  # 한 수 수비 제거
    potential_attackers: tuple[PotentialAttacker, ...] = ()  # 한 수면 공격선에 합류하는 기물
    escape_route_blocked: EscapeRoute | None = None  # 타깃이 상대 킹 곁일 때만 적는다

    @property
    def xray_attackers(self) -> tuple[PressureAttacker, ...]:
        return tuple(a for a in self.attackers if a.xray)

    @property
    def tied(self) -> tuple[PressureDefender, ...]:
        return tuple(d for d in self.defenders if d.is_tied_down)

    @property
    def one_ply(self) -> tuple[PressureMove, ...]:
        """한 수 위협 전체. 엔진이 두는 수, 정말 이득이 나는 수, 수비를 없애는 수 순서다."""
        moves = (*self.remover_moves, *self.reinforcer_moves)
        return tuple(sorted(moves, key=lambda m: (not m.played, not m.wins)))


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


def xray_attackers(
    board: chess.Board, square: chess.Square, color: chess.Color
) -> list[chess.Square]:
    """앞선 자기편 룩, 비숍, 퀸을 통해 square까지 이어 닿는 기물. 앞의 기물이 잡은 뒤에 따라 들어간다."""
    front = attackers_of(board, square, color)
    known, found, view = set(front), list[chess.Square](), board
    while sliders := [s for s in front if board.piece_type_at(s) in SLIDERS]:
        if view is board:
            view = board.copy(stack=False)
        for s in sliders:
            view.remove_piece_at(s)
        front = [s for s in attackers_of(view, square, color) if s not in known]
        known.update(front)
        found += front
    return found


def fire_on(board: chess.Board, square: chess.Square, color: chess.Color) -> list[chess.Square]:
    """square에 쏟을 수 있는 color의 화력 전체. 바로 겨누는 기물이 먼저고, 뒤에 겹쳐 선 기물이 다음이다."""
    return attackers_of(board, square, color) + xray_attackers(board, square, color)


def officers_of(
    board: chess.Board, square: chess.Square, color: chess.Color
) -> list[chess.Square]:
    return [s for s in attackers_of(board, square, color) if board.piece_type_at(s) in OFFICERS]


def winnable(board: chess.Board, square: chess.Square, by: chess.Color) -> bool:
    """by가 지금 둘 차례라면 square의 기물을 잡아 이득을 보는가."""
    if not board.is_attacked_by(by, square):
        return False
    return best_exchange(_turn(board, by), square) > 0


def lands_safely(board: chess.Board, square: chess.Square, target: chess.Square) -> bool:
    """square의 기물을 target으로 옮긴 뒤, 상대가 되잡아도 손해가 아닌지 교환을 끝까지 계산한다.

    합법 수만 따라가므로 핀에 묶인 기물은 잡으러 오지도, 지켜 주지도 못한다.
    """
    piece, victim = board.piece_at(square), board.piece_type_at(target)
    if piece is None:
        return False
    after = board.copy(stack=False)
    after.remove_piece_at(square)
    after.set_piece_at(target, piece)
    if not after.is_attacked_by(not piece.color, target):
        return True
    after.turn, after.ep_square = not piece.color, None
    return best_exchange(after, target) <= (PIECE_VALUES[victim] if victim is not None else 0)


def tied_defenders(
    board: chess.Board,
    target: chess.Square,
    by: chess.Color,
    among: Iterable[chess.Square] | None = None,
) -> list[chess.Square]:
    """by가 겨누는 target을 지키느라 자리를 비울 수 없는 기물.

    기물이 선 칸이면 비웠을 때 실제로 잡혀 손해가 나는지 교환을 끝까지 계산하고, 빈칸이면 공격 수가
    수비 수를 넘게 되는지 센다. among을 주면 그 가운데서만 찾는다. 이미 잡을 수 있는 타깃은 지키는 데 실패한 것이라 묶였다고 하지 않는다.
    """
    guards = attackers_of(board, target, not by)
    asked = set(guards if among is None else among)
    if not attackers_of(board, target, by):
        return []  # 아직 겨누는 기물이 없다. 비키면 길이 열리는 기물은 지키는 것이 아니라 막는 것이다
    if board.color_at(target) != (not by):
        balanced = len(fire_on(board, target, by)) == len(fire_on(board, target, not by))
        pieces = [s for s in guards if s in asked and board.piece_type_at(s) in OFFICERS]
        return pieces if balanced else []
    if not asked or winnable(board, target, by):
        return []
    return [s for s in guards if s in asked and winnable(_without(board, s), target, by)]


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
    behind: dict[chess.Square, LineType] = {}
    guards: dict[chess.Square, bool] = {}
    chosen = None if attackers is None else set(attackers)
    for goal in goals:
        for square in attackers_of(board, goal, by):
            if chosen is None or square in chosen:
                lines.setdefault(square, line_type(board, square, goal))
    for square in xray_attackers(board, goals[0], by):
        if square not in lines:
            behind[square] = line_type(board, square, goals[0])
    for goal in goals:
        tied = tied_defenders(board, goal, by)
        for square in attackers_of(board, goal, not by):
            guards[square] = guards.get(square, False) or square in tied
    main = goals[0]
    counted = {
        "attacker_count": len(fire_on(board, main, by)),
        "xray_attacker_count": len(xray_attackers(board, main, by)),
        "defender_count": len(fire_on(board, main, not by)),
        "is_pawn_undefendable_hole": int(is_hole(board, main, by)),
        "tied_defender_count": sum(guards.values()),
    }
    return TargetPressure(
        target_squares=tuple(chess.square_name(s) for s in goals),
        attackers=tuple(
            PressureAttacker(
                square=chess.square_name(s), piece=_kind(board, s), line_type=line, xray=s in behind
            )
            for s, line in (*lines.items(), *behind.items())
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
        if chess.square_file(square) in (0, 7):
            continue  # 가장자리에서는 기물이 겨눌 수 있는 칸이 줄어 거점이 되지 못한다
        if not is_hole(board, square, by):
            continue
        officers = officers_of(board, square, by)
        margin = len(fire_on(board, square, by)) - len(fire_on(board, square, not by))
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
        margin = len(attackers) + len(xray_attackers(board, target, by))
        margin -= len(fire_on(board, target, not by))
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


@dataclass(frozen=True)
class Invasion:
    """룩이나 퀸 하나가 실제로 겨누는 것."""

    open_file: bool  # 폰이 하나도 없는 파일에 서 있다
    prey: tuple[chess.Square, ...]  # 겨누는 상대 폰과 기물. 약한 것이 먼저다
    entries: tuple[chess.Square, ...]  # 그 파일로 들어갈 수 있는 6~7번째 줄 칸
    castling: CastlingSide | None  # 이 기물 때문에 상대가 못 하는 캐슬링
    castling_squares: tuple[chess.Square, ...]  # 그 캐슬링에서 킹이 지나야 하는, 공격받는 칸
    partners: tuple[chess.Square, ...]  # 한 수 만에 같은 파일로 합류할 수 있는 동료 룩과 퀸
    caged_king: chess.Square | None  # 7번째 줄의 룩 때문에 맨 뒤 줄에서 못 나오는 상대 킹

    @property
    def targets(self) -> tuple[chess.Square, ...]:
        caged = () if self.caged_king is None else (self.caged_king,)
        return (*caged, *self.prey[:2], *self.castling_squares, *self.entries[:_MAX_ENTRIES])


def invasion(board: chess.Board, square: chess.Square) -> Invasion:
    color = board.color_at(square)
    assert color is not None
    enemy, file = not color, chess.SquareSet(chess.BB_FILES[chess.square_file(square)])
    reach = board.attacks(square) & board.pin(color, square)

    def weakness(target: chess.Square) -> tuple[bool, int, int, tuple[int, int]]:
        hits = len(fire_on(board, target, color))
        guards = len(fire_on(board, target, enemy))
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
        caged_king=_caged_king(board, square, reach),
    )


def _caged_king(
    board: chess.Board, rook: chess.Square, reach: chess.SquareSet
) -> chess.Square | None:
    """7번째 줄에 잡을 폰이 없어도, 룩이 상대 킹을 맨 뒤 줄에 가두었으면 그 킹의 칸."""
    color = board.color_at(rook)
    assert color is not None
    king, rank = board.king(not color), chess.SquareSet(chess.BB_RANKS[chess.square_rank(rook)])
    if king is None or board.piece_type_at(rook) != chess.ROOK or _rank(rook, color) != 6:
        return None
    if _rank(king, color) != 7 or rank & board.pieces(chess.PAWN, not color):
        return None
    steps = chess.SquareSet(chess.BB_KING_ATTACKS[king]) & rank & ~board.occupied_co[not color]
    cut = [s for s in steps if s in reach or (s == rook and board.is_attacked_by(color, rook))]
    return king if steps and len(cut) == len(steps) else None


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


# --- 한 수 앞: 증원과 수비 제거 --------------------------------------------------------


@dataclass(frozen=True)
class PressurePoint:
    """지금 바로 잡을 수 있거나, 지금은 버티지만 한 수만 더하면 무너지는 기물."""

    target: chess.Square
    attackers: tuple[chess.Square, ...]  # 지금 겨누는 기물
    reinforcers: tuple[PressureMove, ...]
    removers: tuple[PressureMove, ...]


def pressure_points(board: chess.Board, by: chess.Color) -> list[PressurePoint]:
    """by가 지금 잡으면 이득이거나, 한 수만 더하면 잡게 되는 상대 기물. 비싼 것이 먼저다."""
    found, fen = [], board.fen()
    for target in chess.SquareSet(board.occupied_co[not by] & ~board.kings):
        if not board.is_attacked_by(by, target):
            continue
        reinforcers, removers = _one_ply(fen, target, by)
        if any(m.wins for m in (*reinforcers, *removers)) or winnable(board, target, by):
            attackers = tuple(attackers_of(board, target, by))
            found.append(PressurePoint(target, attackers, reinforcers, removers))
    return sorted(
        found,
        key=lambda p: (
            -PIECE_VALUES[board.piece_type_at(p.target) or chess.PAWN],
            not p.removers,
            _view(p.target, by),
        ),
    )


def one_ply_moves(
    board: chess.Board, target: chess.Square, by: chess.Color
) -> tuple[tuple[PressureMove, ...], tuple[PressureMove, ...]]:
    """target의 균형을 깨는 by의 한 수. (증원, 수비 제거) 순서다.

    by가 이미 하나 이상 겨누고 있고, 수비가 공격보다 많아야 하나 많거나 묶인 수비 기물이 있는
    타깃만 본다. 이미 잡을 수 있는 타깃은 한 수가 더 필요하지 않으므로 뺀다.
    """
    if not board.is_attacked_by(by, target):
        return (), ()
    return _one_ply(board.fen(), target, by)


@lru_cache(maxsize=1024)
def _one_ply(
    fen: str, target: chess.Square, by: chess.Color
) -> tuple[tuple[PressureMove, ...], tuple[PressureMove, ...]]:
    view, moves = _own_moves(fen, by)
    hits, guards = attackers_of(view, target, by), attackers_of(view, target, not by)
    if not moves or not hits:
        return (), ()
    # 교환 계산은 느리므로, 먼저 닿는 칸만 보고 후보가 될 수 있는 수를 추린다.
    fire, shield = fire_on(view, target, by), len(fire_on(view, target, not by))
    joining = _reaching(view, moves, _firing_spots(view, target, by, through=fire), fire)
    hunting = {guard: _hunting(view, moves, guard, by) for guard in guards}
    if not joining and not any(hunting.values()) or winnable(view, target, by):
        return (), ()
    tied = tied_defenders(view, target, by, among=[g for g in guards if hunting[g]])
    if shield - len(fire) > 1 and not tied and not tied_defenders(view, target, by):
        return (), ()
    ahead, name = len(fire) > shield, chess.square_name(target)

    def collapse(after: chess.Board) -> bool | None:
        """그다음 잡으면 이득이면 True, 공격 수가 새로 수비 수를 넘기만 하면 False, 아니면 None."""
        if winnable(after, target, by):
            return True
        more = len(fire_on(after, target, by)) > len(fire_on(after, target, not by))
        return False if more and not ahead else None

    def holds(wins: bool) -> Callable[[chess.Board], bool]:
        return lambda after: bool(result := collapse(after)) or (result is not None and not wins)

    reinforcers, removers = [], []
    for move in joining:
        if not lands_safely(view, move.from_square, move.to_square):
            continue
        after = _moved(view, move, by)
        wins = collapse(after)
        # 맞바꾸며 들어간 기물은 되잡혀 사라지므로, 어떻게 되잡혀도 여전히 무너질 때만 증원이다
        if wins is not None and (
            not view.is_capture(move) or _falls_anyway(after, move.to_square, holds(wins))
        ):
            reinforcers.append(PressureMove(move=move.uci(), target=name, wins=wins))
    for guard in tied:
        removers += _removers(view, hunting[guard], target, guard, by)
    order = {move.uci(): i for i, move in enumerate(moves)}
    return (
        tuple(sorted(reinforcers, key=lambda m: (not m.wins, order[m.move]))),
        tuple(sorted(removers, key=lambda m: order[m.move])),
    )


def potential_attackers(
    board: chess.Board, target: chess.Square, by: chess.Color
) -> tuple[PotentialAttacker, ...]:
    """합법 한 수로 target의 공격선에 안전하게 합류해, 겨누는 기물의 수를 늘리는 by의 기물."""
    return _joiners(board.fen(), target, by)


@lru_cache(maxsize=1024)
def _joiners(
    fen: str, target: chess.Square, by: chess.Color
) -> tuple[PotentialAttacker, ...]:
    view, moves = _own_moves(fen, by)
    fire = fire_on(view, target, by)
    spots = _firing_spots(view, target, by, through=fire)
    return tuple(
        PotentialAttacker(
            square=chess.square_name(move.from_square),
            piece=_kind(view, move.from_square),
            to=chess.square_name(move.to_square),
            move=move.uci(),
            target=chess.square_name(target),
        )
        for move in _reaching(view, moves, spots, fire)
        if lands_safely(view, move.from_square, move.to_square)
        and len(fire_on(_moved(view, move, by), target, by)) > len(fire)
    )


# --- 캐슬링으로 피할 수 있는가 ---------------------------------------------------------


@lru_cache(maxsize=64)
def _escape_route(fen: str, color: chess.Color) -> EscapeRoute | None:
    view = _turn(chess.Board(fen), color)
    if view.was_into_check():
        return None
    for move in sorted(view.generate_castling_moves(), key=lambda m: -m.to_square):
        after = view.copy(stack=False)
        after.push(move)
        king = after.king(color)
        assert king is not None
        ahead = chess.SquareSet(chess.BB_KING_ATTACKS[king]) & after.pieces(chess.PAWN, color)
        for shield in sorted(ahead, key=lambda s: -len(fire_on(after, s, not color))):
            fire = fire_on(after, shield, not color)
            guards = [s for s in attackers_of(after, shield, color) if s != king]
            route = EscapeRoute(
                wing=CastlingSide.SHORT if move.to_square > move.from_square else CastlingSide.LONG,
                shield=chess.square_name(shield),
                attackers=tuple(chess.square_name(s) for s in fire),
                guard=chess.square_name(guards[0]) if len(guards) == 1 else None,
            )
            if winnable(after, shield, not color):
                return route
            if fire and len(guards) == 1 and (hunt := _strips(after, guards[0], shield)) is not None:
                return route.model_copy(update={"remover": hunt.uci()})
    return None


def _strips(board: chess.Board, guard: chess.Square, shield: chess.Square) -> chess.Move | None:
    """둘 차례인 쪽이 guard를 손해 없이 잡아, 어떻게 되잡혀도 shield까지 뚫는 수."""
    by = board.turn

    def falls(view: chess.Board) -> bool:
        return winnable(view, shield, by)

    for capture in board.generate_legal_captures(to_mask=chess.BB_SQUARES[guard]):
        gone = _moved(board, capture, by)
        if exchange_gain(board, capture) >= 0 and falls(gone) and _falls_anyway(gone, guard, falls):
            return capture
    return None


def escape_route(board: chess.Board, color: chess.Color) -> EscapeRoute | None:
    """color의 킹이 지금 캐슬링해도 방패 폰이 뚫리면 그 까닭. 캐슬링할 수 없거나 버티면 None.

    캐슬링을 두어 본 판에서 방패 폰을 바로 잡으면 이득인지, 아니면 킹 말고 하나뿐인 수비 기물을 손해 없이
    잡고 나서(어떻게 되잡혀도) 이득인지 교환을 끝까지 계산한다.
    """
    return _escape_route(board.fen(), color)


def _removers(
    view: chess.Board,
    moves: Iterable[chess.Move],
    target: chess.Square,
    guard: chess.Square,
    by: chess.Color,
) -> list[PressureMove]:
    """묶인 수비 기물 guard를 손해 없이 잡거나, 더 싼 기물로 공격해 쫓는 수.

    잡은 기물이 되잡혀도, 쫓긴 기물이 어디로 피해도 타깃을 다시 지키지 못할 때만 센다.
    """
    found, occupied = [], view.piece_at(target) is not None

    def falls(after: chess.Board) -> bool:
        if occupied:
            return winnable(after, target, by)
        return len(fire_on(after, target, by)) > len(fire_on(after, target, not by))

    def record(move: chess.Move) -> None:
        found.append(
            PressureMove(
                move=move.uci(),
                target=chess.square_name(target),
                guard=chess.square_name(guard),
                wins=occupied,
            )
        )

    for move in moves:
        if move.to_square == guard:
            after = _moved(view, move, by)
            if exchange_gain(view, move) >= 0 and falls(after) and _falls_anyway(after, guard, falls):
                record(move)
        elif lands_safely(view, move.from_square, move.to_square):
            after = _moved(view, move, by)
            shelters = [
                s
                for s in after.attacks(guard) & ~after.occupied_co[not by] & after.pin(not by, guard)
                if target in _relocated(after, guard, s).attacks(s)
                and lands_safely(after, guard, s)
            ]
            if not shelters and falls(_without(after, guard)):
                record(move)
    return found


def _reaching(
    view: chess.Board,
    moves: Iterable[chess.Move],
    spots: dict[chess.PieceType, chess.SquareSet],
    already: Iterable[chess.Square] = (),
) -> list[chess.Move]:
    """옮긴 기물이 spots에 서게 되는 수. 이미 겨누던 기물은 뺀다."""
    kinds = {m.from_square: view.piece_type_at(m.from_square) or chess.PAWN for m in moves}
    return [
        m for m in moves if m.to_square in spots[kinds[m.from_square]] and m.from_square not in already
    ]


def _hunting(
    view: chess.Board, moves: Iterable[chess.Move], guard: chess.Square, by: chess.Color
) -> list[chess.Move]:
    """guard를 바로 잡는 수와, 더 싼 기물로 guard를 새로 겨누는 수."""
    value = PIECE_VALUES[view.piece_type_at(guard) or chess.PAWN]
    chasing = _reaching(view, moves, _firing_spots(view, guard, by))
    cheaper = [m for m in chasing if PIECE_VALUES[view.piece_type_at(m.from_square) or 0] < value]
    return [m for m in moves if m.to_square == guard] + cheaper


def _falls_anyway(
    after: chess.Board, square: chess.Square, falls: Callable[[chess.Board], bool]
) -> bool:
    """상대가 square를 어떤 기물로 되잡아도 타깃이 여전히 무너지는가."""
    by = after.turn
    answers = _turn(after, not by)
    captures = answers.generate_legal_captures(to_mask=chess.BB_SQUARES[square])
    return all(falls(_moved(answers, reply, by)) for reply in list(captures))


@lru_cache(maxsize=16)
def _own_moves(fen: str, by: chess.Color) -> tuple[chess.Board, tuple[chess.Move, ...]]:
    """by가 둘 차례라고 본 판과 그 합법 수. 상대가 체크를 받는 중이면 한 수 쉴 수 없으므로 비운다."""
    board = chess.Board(fen)
    if board.turn != by and board.is_check():
        return board, ()
    view = _turn(board, by)
    moves = [
        move
        for move in view.legal_moves
        if move.promotion is None and view.piece_type_at(move.from_square) != chess.KING
    ]
    # 색을 뒤집어도 같은 수를 먼저 말하도록, 두는 쪽에서 본 자리로 줄 세운다
    moves.sort(key=lambda m: (_view(m.to_square, by), _view(m.from_square, by)))
    return view, tuple(moves)


def _firing_spots(
    board: chess.Board,
    target: chess.Square,
    by: chess.Color,
    through: Iterable[chess.Square] = (),
) -> dict[chess.PieceType, chess.SquareSet]:
    """종류마다, by의 기물이 서면 target을 겨누게 되는 칸.

    through에 준 룩, 비숍, 퀸 뒤에 겹쳐 서는 칸도 넣는다. 앞의 기물이 잡고 나면 이어서 닿기 때문이다.
    """
    sliders = board.bishops | board.rooks | board.queens
    walls = board.occupied & ~(chess.SquareSet(through).mask & sliders)
    diagonal = chess.BB_DIAG_ATTACKS[target][chess.BB_DIAG_MASKS[target] & walls]
    straight = (
        chess.BB_FILE_ATTACKS[target][chess.BB_FILE_MASKS[target] & walls]
        | chess.BB_RANK_ATTACKS[target][chess.BB_RANK_MASKS[target] & walls]
    )
    return {
        chess.PAWN: chess.SquareSet(chess.BB_PAWN_ATTACKS[not by][target]),
        chess.KNIGHT: chess.SquareSet(chess.BB_KNIGHT_ATTACKS[target]),
        chess.BISHOP: chess.SquareSet(diagonal),
        chess.ROOK: chess.SquareSet(straight),
        chess.QUEEN: chess.SquareSet(diagonal | straight),
        chess.KING: chess.SquareSet(),
    }


# --- 도우미 --------------------------------------------------------------------


def _turn(board: chess.Board, color: chess.Color) -> chess.Board:
    view = board.copy(stack=False)
    if view.turn != color:
        view.turn = color
        view.ep_square = None
    return view


def _moved(board: chess.Board, move: chess.Move, turn: chess.Color) -> chess.Board:
    """move를 둔 뒤 turn이 이어서 둔다고 본 판."""
    after = board.copy(stack=False)
    after.push(move)
    return _turn(after, turn)


def _relocated(board: chess.Board, square: chess.Square, target: chess.Square) -> chess.Board:
    view = board.copy(stack=False)
    piece = view.remove_piece_at(square)
    if piece is not None:
        view.set_piece_at(target, piece)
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
