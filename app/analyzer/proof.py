"""근거(Factor) 하나를 타깃과 화력으로 증명하고, 같은 내용을 LED 묶음으로 바꾼다.

문장, 수치, LED가 모두 여기서 만든 TargetPressure 하나를 쓰므로 서로 어긋날 수 없다.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum

import chess

from app.analyzer.activity import activity_of
from app.analyzer.position_factors import (
    Factor,
    FactorKind,
    center_control,
    own_view,
    piece_ref,
    same_color_pawns,
    shield_gaps,
)
from app.analyzer.pressure import (
    OFFICERS,
    CastlingSide,
    PotentialAttacker,
    PressureAttacker,
    PressureDefender,
    PressureMove,
    TargetPressure,
    attackers_of,
    escape_route,
    fire_on,
    invasion,
    king_zone,
    line_type,
    one_ply_moves,
    potential_attackers,
    pressure_on,
)
from app.core.schemas import PieceRef, Schema, Side, Square


_MAX_ONE_PLY_TARGETS = 3  # 앞에 적힌 타깃일수록 중요하다


class LedRole(StrEnum):
    TARGET = "target"  # 압박받는 칸과 기물, 위험한 킹 존, 약점
    ATTACKER = "attacker"  # 타깃에 화력을 꽂는 유리한 쪽 기물
    CONTROL = "control"  # 유리한 쪽이 앞에서 누르는 칸
    DEFENDER = "defender"  # 타깃을 지키느라 묶인 기물
    BLOCKER = "blocker"  # 공격선이나 길을 막고 선 기물


class LedColor(StrEnum):
    RED = "red"
    ORANGE = "orange"
    GREEN = "green"
    BLUE = "blue"
    YELLOW = "yellow"


LED_COLORS = {
    LedRole.TARGET: LedColor.RED,
    LedRole.ATTACKER: LedColor.ORANGE,
    LedRole.CONTROL: LedColor.GREEN,
    LedRole.DEFENDER: LedColor.BLUE,
    LedRole.BLOCKER: LedColor.YELLOW,
}


class LedGroup(Schema):
    role: LedRole
    color: LedColor
    squares: tuple[Square, ...]


def prove(board: chess.Board, factor: Factor) -> TargetPressure:
    """factor로 이득을 보는 쪽의 화력이 어디에 꽂히는지 판에서 다시 센다. 한 수 앞의 화력도 적는다."""
    found, by = _standing(board, factor), factor.favors is Side.WHITE
    reinforcers: list[PressureMove] = []
    removers: list[PressureMove] = []
    joiners: list[PotentialAttacker] = []
    goals = [chess.parse_square(name) for name in found.target_squares]
    for target in goals[:_MAX_ONE_PLY_TARGETS]:
        if board.color_at(target) != by and target != board.king(not by):
            joining, removing = one_ply_moves(board, target, by)
            reinforcers += joining
            removers += removing
            joiners += potential_attackers(board, target, by)
    blocked = escape_route(board, not by) if _near_king(board, goals[:1], not by) else None
    if not reinforcers and not removers and not joiners and blocked is None:
        return found
    return found.model_copy(
        update={
            "reinforcer_moves": tuple(reinforcers),
            "remover_moves": tuple(removers),
            "potential_attackers": tuple(joiners),
            "escape_route_blocked": blocked,
        }
    )


def _near_king(board: chess.Board, goals: Iterable[chess.Square], color: chess.Color) -> bool:
    """타깃이 color의 킹과 두 칸 안이거나 같은 파일이라, 뚫리면 킹이 피해야 하는 곳인가."""
    king = board.king(color)
    return king is not None and any(
        chess.square_distance(king, s) <= 2 or chess.square_file(king) == chess.square_file(s)
        for s in goals
    )


def _standing(board: chess.Board, factor: Factor) -> TargetPressure:
    """지금 판에 이미 놓인 화력."""
    by = factor.favors is Side.WHITE
    pieces, others, blockers = _at(factor.pieces), _at(factor.others), _at(factor.blockers)
    match factor.kind:
        case FactorKind.KING_FILE:
            king, rook = pieces[0], others[0]
            door = chess.square(chess.square_file(rook), chess.square_rank(king))
            zone = king_zone(board, not by)
            near = [s for s in zone.hits if s in board.attacks(rook)] if zone else []
            goals = [king] if door == king else [door, *near]
            found = pressure_on(board, goals, by, blockers=blockers)
            return _with_attackers(board, found, [rook], king)
        case FactorKind.KING_ATTACK:
            zone = king_zone(board, not by)
            assert zone is not None
            spots = list((zone.overlaps or zone.hits)[:2])
            for attacker in zone.attackers:  # 겹친 칸 말고 다른 칸을 겨누는 기물도 빠뜨리지 않는다
                if not any(attacker in board.attackers(by, s) for s in spots):
                    spots += [s for s in zone.hits if attacker in board.attackers(by, s)][:1]
            return pressure_on(
                board,
                spots,
                by,
                attackers=zone.attackers,
                king_zone_attackers=len(zone.attackers),
                overlapped_squares=len(zone.overlaps),
            )
        case FactorKind.KING_CENTER:
            zone = king_zone(board, not by)
            assert zone is not None
            return pressure_on(
                board,
                (*zone.hits[:3], zone.king),
                by,
                attackers=zone.attackers,
                king_zone_attackers=len(zone.attackers),
            )
        case FactorKind.PAWN_SHIELD:
            gaps = shield_gaps(board, not by)
            assert factor.key_square is not None
            gaps.sort(key=lambda s: chess.square_name(s) != factor.key_square)
            return pressure_on(board, (*gaps, *pieces), by, shield_gaps=len(gaps))
        case FactorKind.BACK_RANK:
            home = chess.BB_RANKS[chess.square_rank(pieces[0])]
            walls = chess.SquareSet(chess.BB_KING_ATTACKS[pieces[0]]) & board.occupied_co[not by]
            found = pressure_on(board, pieces, by, blockers=walls - chess.SquareSet(home))
            return _with_attackers(board, found, others, pieces[0])
        case FactorKind.CHECKMATE:
            return _with_attackers(board, pressure_on(board, pieces, by), others, pieces[0])
        case FactorKind.PASSED_PAWN:
            path = promotion_path(board, pieces[0])
            found = pressure_on(
                board, path[-1:], by, blockers=[s for s in path if board.piece_at(s)]
            )
            guards = [s for s in path if board.piece_at(s) is not None and board.color_at(s) != by]
            tied = [_defender(board, s) for s in guards]
            found = found.model_copy(
                update={"defenders": (*tied, *(d for d in found.defenders if d not in tied))}
            )
            return _with_attackers(board, found, pieces, path[-1] if path else pieces[0])
        case FactorKind.BACKWARD_PAWN:
            return pressure_on(board, (*pieces, pieces[0] + (-8 if by else 8)), by)
        case (
            FactorKind.ISOLATED_PAWN
            | FactorKind.DOUBLED_PAWN
            | FactorKind.CROSS_FIRE
            | FactorKind.PRESSURE_POINT
            | FactorKind.HANGING_PIECE
            | FactorKind.TRAPPED_PIECE
            | FactorKind.PASSIVE_PIECE
            | FactorKind.WEAK_PIECE
            | FactorKind.DEVELOPMENT
        ):
            return pressure_on(board, pieces, by)
        case FactorKind.BAD_BISHOP:
            return pressure_on(board, pieces, by, blockers=same_color_pawns(board, pieces[0]))
        case FactorKind.WEAK_SQUARE:
            assert factor.key_square is not None
            return pressure_on(board, [chess.parse_square(factor.key_square)], by)
        case FactorKind.ROOK_FILE | FactorKind.ROOK_SEVENTH:
            view = invasion(board, pieces[0])
            found = pressure_on(
                board,
                view.targets,
                by,
                on_open_file=int(view.open_file),
                stops_long_castling=int(view.castling is CastlingSide.LONG),
                stops_short_castling=int(view.castling is CastlingSide.SHORT),
                battery_partners=len(view.partners),
                cages_king=int(view.caged_king is not None),
            )
            return _with_attackers(board, found, pieces, view.targets[0])
        case FactorKind.OUTPOST | FactorKind.STRONG_PIECE:
            return _reach(board, pieces[0], by)
        case FactorKind.PIN:
            # 뒤의 기물이 진짜 타깃이고, 앞의 기물은 그것을 가리느라 묶여 있다.
            found = pressure_on(board, others[1:2], by)
            found = found.model_copy(
                update={"defenders": (_defender(board, others[0]),)}
            )
            return _with_attackers(board, found, pieces, others[1])
        case FactorKind.FORK | FactorKind.SKEWER | FactorKind.DISCOVERED_ATTACK:
            found = pressure_on(board, others, by, attackers=pieces)
            return _with_attackers(board, found, pieces, others[0]) if others else found
        case FactorKind.CENTER_SPACE:
            held = entry_squares(board, by)
            return pressure_on(board, held[:3], by, entry_squares=len(held))
        case FactorKind.MOBILITY:
            # 가장 활발한 기물이 실제로 겨누는 것
            busiest = _by_activity(board, by)[-1:]
            return _reach(board, busiest[0], by) if busiest else TargetPressure()
        case FactorKind.MATERIAL | FactorKind.BISHOP_PAIR | FactorKind.TACTIC:
            return TargetPressure()


def leds(board: chess.Board, factor: Factor, proof: TargetPressure) -> tuple[LedGroup, ...]:
    """앞에 적은 묶음이 칸을 먼저 차지한다. LED 하나는 한 가지 색만 낼 수 있기 때문이다."""
    by = factor.favors is Side.WHITE
    actors = [a.square for a in proof.attackers]
    lit: list[tuple[LedRole, Iterable[Square]]] = [
        (LedRole.BLOCKER, [b.square for b in proof.blockers]),
        (LedRole.TARGET, proof.target_squares),
        (LedRole.ATTACKER, actors),
        (LedRole.DEFENDER, [d.square for d in proof.tied]),
    ]
    match factor.kind:
        case FactorKind.MATERIAL:
            kinds = {chess.PIECE_NAMES.index(kind.value) for kind in factor.surplus}
            lit.append((LedRole.ATTACKER, _names(s for k in kinds for s in board.pieces(k, by))))
        case FactorKind.BISHOP_PAIR | FactorKind.OUTPOST | FactorKind.STRONG_PIECE:
            lit.append((LedRole.ATTACKER, [ref.square for ref in factor.pieces]))
            lit += [(LedRole.CONTROL, _forward(board, s)) for s in _at(factor.pieces)]
        case FactorKind.ROOK_FILE | FactorKind.ROOK_SEVENTH:
            lit.append((LedRole.CONTROL, _forward(board, _at(factor.pieces)[0])))
        case FactorKind.MOBILITY:
            busiest = _by_activity(board, by)[-1:]
            lit.append((LedRole.ATTACKER, _names(busiest)))
            lit += [(LedRole.CONTROL, _forward(board, s)) for s in busiest]
        case FactorKind.KING_FILE:
            king, rook = _at(factor.pieces)[0], _at(factor.others)[0]
            goal = chess.square(chess.square_file(rook), chess.square_rank(king))
            lit.append((LedRole.CONTROL, _names(chess.SquareSet.between(rook, goal))))
        case FactorKind.PASSED_PAWN:
            lit.append((LedRole.CONTROL, _names(promotion_path(board, _at(factor.pieces)[0]))))
        case FactorKind.PIN:
            pinner, behind = _at(factor.pieces)[0], _at(factor.others)[1]
            lit.append((LedRole.CONTROL, _names(chess.SquareSet.between(pinner, behind))))
        case FactorKind.PRESSURE_POINT:
            lit.append((LedRole.CONTROL, [m.move[2:4] for m in proof.one_ply[:1]]))
        case FactorKind.CENTER_SPACE:
            lit.append((LedRole.CONTROL, _names(center_control(board, by))))
    if factor.key_square is not None:
        lit.append((LedRole.CONTROL, [factor.key_square]))
    return led_groups(lit)


def led_groups(lit: Iterable[tuple[LedRole, Iterable[Square]]]) -> tuple[LedGroup, ...]:
    taken: set[Square] = set()
    chosen: dict[LedRole, list[Square]] = {}
    for role, squares in lit:
        for square in squares:
            if square not in taken:
                taken.add(square)
                chosen.setdefault(role, []).append(square)
    return tuple(
        LedGroup(role=role, color=LED_COLORS[role], squares=tuple(squares))
        for role, squares in chosen.items()
    )


# --- 타깃 고르기 -----------------------------------------------------------------


def promotion_path(board: chess.Board, pawn: chess.Square) -> list[chess.Square]:
    step = 8 if board.color_at(pawn) == chess.WHITE else -8
    path, square = [], pawn + step
    while 0 <= square < 64:
        path.append(square)
        square += step
    return path


def entry_squares(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    """color가 더 많은 화력으로 차지한 중앙 칸 가운데 상대 진영 쪽. 상대가 나오지 못하는 칸이다."""
    held = [s for s in center_control(board, color) if own_view(s, color)[1] >= 4]

    def margin(square: chess.Square) -> int:
        return len(fire_on(board, square, color)) - len(fire_on(board, square, not color))

    return sorted(held, key=lambda s: (-margin(s), own_view(s, color)))


def _reach(board: chess.Board, square: chess.Square, by: chess.Color) -> TargetPressure:
    """기물 하나가 겨누는 상대 기물과 킹 존. 수비가 적은 것이 먼저다."""
    aimed = board.attacks(square) & board.pin(by, square)
    prey = sorted(
        aimed & board.occupied_co[not by] & ~board.kings,
        key=lambda s: (len(attackers_of(board, s, not by)), own_view(s, by)),
    )
    zone = king_zone(board, not by)
    near = [s for s in zone.hits if s in aimed and s not in prey] if zone is not None else []
    return pressure_on(board, (*prey[:2], *near[:2]), by)


def _by_activity(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    officers = [s for kind in OFFICERS for s in board.pieces(kind, color)]
    return sorted(officers, key=lambda s: (activity_of(board, s).excess, own_view(s, color)))


def sleeping_pieces(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    """앞에서 누르는 칸이 하나도 없고, 같은 종류의 평균보다 뚜렷이 덜 일하는 기물."""
    return [
        s
        for s in _by_activity(board, color)
        if (work := activity_of(board, s)).excess <= -0.75 and not work.forward
    ]


# --- 도우미 --------------------------------------------------------------------


def _with_attackers(
    board: chess.Board,
    found: TargetPressure,
    squares: Iterable[chess.Square],
    goal: chess.Square,
) -> TargetPressure:
    """길이 막혔거나 한 수 뒤에야 닿는 공격 기물도 적는다. 공격 수(metrics)에는 넣지 않는다."""
    known = {a.square for a in found.attackers}
    extra = [
        PressureAttacker(
            square=ref.square, piece=ref.kind, line_type=line_type(board, square, goal)
        )
        for square in squares
        if (ref := piece_ref(board, square)).square not in known
    ]
    return found.model_copy(update={"attackers": (*extra, *found.attackers)})


def _defender(board: chess.Board, square: chess.Square) -> PressureDefender:
    ref = piece_ref(board, square)
    return PressureDefender(square=ref.square, piece=ref.kind, is_tied_down=True)


def _forward(board: chess.Board, square: chess.Square) -> tuple[Square, ...]:
    return activity_of(board, square).forward


def _names(squares: Iterable[chess.Square]) -> list[Square]:
    return [chess.square_name(s) for s in squares]


def _at(refs: Iterable[PieceRef]) -> list[chess.Square]:
    return [chess.parse_square(ref.square) for ref in refs]
