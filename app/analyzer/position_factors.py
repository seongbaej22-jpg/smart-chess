"""형세의 근거가 될 수 있는 요소를 판의 모양에서 계산한다.

엔진을 쓰지 않는 순수 계산이다. 여기서 정하는 weight_cp는 요소끼리 순서를 매기려고 정한
어림값일 뿐이며, 실제 크기는 eval_reasons.py가 엔진으로 잰 engine_cp를 우선한다.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum

import chess

from app.analyzer.activity import activity_of, army_activity, escape_squares
from app.analyzer.fact_extractor import PIECE_VALUES, describe_position, find_pins
from app.analyzer.pressure import (
    HEAVY,
    KingZone,
    attackers_of,
    cross_fires,
    invasion,
    is_hole,
    king_zone,
    officers_of,
    pressure_points,
    weak_squares,
    winnable,
)
from app.core.schemas import CastlingStatus, PieceKind, PieceRef, Schema, Side, Square

MINORS = (chess.KNIGHT, chess.BISHOP)
_CENTER = (chess.D4, chess.E4, chess.D5, chess.E5)
WIDE_CENTER = tuple(chess.square(file, rank) for rank in range(2, 6) for file in range(2, 6))
_HOME_MINORS = {
    chess.WHITE: {chess.B1: chess.KNIGHT, chess.G1: chess.KNIGHT, chess.C1: chess.BISHOP, chess.F1: chess.BISHOP},
    chess.BLACK: {chess.B8: chess.KNIGHT, chess.G8: chess.KNIGHT, chess.C8: chess.BISHOP, chess.F8: chess.BISHOP},
}
_PASSED_WEIGHT = (0, 0, 10, 15, 30, 60, 110, 0)  # 자기 쪽에서 센 랭크(0부터)별 통과 폰
_ENDGAME_MATERIAL = 800  # 상대가 퀸 없이 룩 하나와 나이트나 비숍 하나 이하면 킹이 안전하다고 본다


class FactorKind(StrEnum):
    # 판의 모양에서 나오는 요소
    MATERIAL = "material"
    KING_FILE = "king_file"  # 킹 쪽 열린 파일에 상대 룩이나 퀸이 있음
    KING_ATTACK = "king_attack"  # 킹과 옆 8칸을 상대 기물 둘 이상이 함께 겨눔
    KING_CENTER = "king_center"  # 캐슬링하지 못한 킹이 가운데나 f1, f8에 있음
    PAWN_SHIELD = "pawn_shield"  # 캐슬링한 킹 앞의 폰이 없거나 너무 나갔음
    PASSED_PAWN = "passed_pawn"
    ISOLATED_PAWN = "isolated_pawn"
    DOUBLED_PAWN = "doubled_pawn"
    BACKWARD_PAWN = "backward_pawn"
    OUTPOST = "outpost"
    BAD_BISHOP = "bad_bishop"
    PASSIVE_PIECE = "passive_piece"  # 갈 수 있는 칸이 거의 없음
    BISHOP_PAIR = "bishop_pair"
    ROOK_FILE = "rook_file"  # 룩이나 퀸이 열린 파일에서 타깃을 겨눔
    ROOK_SEVENTH = "rook_seventh"  # 룩이 6~7번째 줄까지 들어가 타깃을 겨눔
    WEAK_SQUARE = "weak_square"  # 상대 폰이 못 지키는 칸에 화력이 겹침. key_square가 그 칸이다
    CROSS_FIRE = "cross_fire"  # 기물 하나를 상대 기물 둘 이상이 다른 선으로 함께 겨눔
    PRESSURE_POINT = "pressure_point"  # 상대가 바로 잡을 수 있거나, 한 수만 더하면 무너지는 기물
    PIN = "pin"
    DEVELOPMENT = "development"
    CENTER_SPACE = "center_space"
    MOBILITY = "mobility"
    TRAPPED_PIECE = "trapped_piece"  # 어디로 가도 잡히는 기물
    BACK_RANK = "back_rank"  # 자기 폰에 갇힌 킹의 첫 줄이 비어 있음
    # 엔진 결과에서만 나오는 요소
    CHECKMATE = "checkmate"
    FORK = "fork"
    SKEWER = "skewer"
    DISCOVERED_ATTACK = "discovered_attack"
    HANGING_PIECE = "hanging_piece"
    TACTIC = "tactic"  # 수순으로 기물을 얻지만 이름 붙일 만한 모양은 아님
    STRONG_PIECE = "strong_piece"  # 없애 보면 점수가 유난히 크게 나빠지는 기물
    WEAK_PIECE = "weak_piece"  # 없애 보아도 점수가 별로 나빠지지 않는 기물


class PieceTrait(StrEnum):
    """기물이 활약하거나 부진한 까닭으로 말할 수 있는, 판에서 확인되는 사실."""

    PINS = "pins"  # refs: 묶인 기물, 그 뒤의 기물
    AIMS_AT_KING = "aims_at_king"  # refs: 상대 킹, squares: 킹 옆에서 노리는 칸
    OPEN_LINE = "open_line"  # 자기 폰이 없는 파일에 선 룩
    FORWARD = "forward"  # amount: 앞에서 안전하게 누르는 칸 수, squares: 그 칸
    CENTRAL = "central"  # squares: 지켜보는 중앙 칸
    ATTACKS = "attacks"  # refs: 노리는 상대 기물(킹 제외)
    AT_HOME = "at_home"  # 아직 시작 칸에 있음
    PINNED = "pinned"  # refs: 묶고 있는 상대 기물
    CRAMPED = "cramped"  # amount: 안전하게 갈 수 있는 칸 수
    ON_RIM = "on_rim"  # 가장자리 파일에 선 나이트


class PieceNote(Schema):
    trait: PieceTrait
    refs: tuple[PieceRef, ...] = ()
    squares: tuple[Square, ...] = ()
    amount: int = 0


class Factor(Schema):
    kind: FactorKind
    side: Side  # 이 요소를 가진 쪽
    good: bool  # side에게 이로우면 True
    pieces: tuple[PieceRef, ...] = ()  # 주인공 기물
    others: tuple[PieceRef, ...] = ()  # 노리거나 묶인 상대 기물
    blockers: tuple[PieceRef, ...] = ()  # KING_FILE: 상대와 킹 사이를 막는 기물
    file: str | None = None
    key_square: Square | None = None  # 전술이 일어나는 칸(포크를 거는 칸, 메이트하는 칸)
    note: PieceNote | None = None  # STRONG_PIECE, WEAK_PIECE의 까닭
    amount: int = 0  # 요소마다 뜻이 다른 수. 만드는 함수에 적어 둔다
    surplus: tuple[PieceKind, ...] = ()  # MATERIAL: side가 더 가진 기물
    deficit: tuple[PieceKind, ...] = ()  # MATERIAL: side가 덜 가진 기물
    weight_cp: int  # 규칙으로 어림한 크기
    engine_cp: int | None = None  # 기물을 바꿔 본 국면을 엔진이 다시 평가해 잰 크기

    @property
    def favors(self) -> Side:
        if self.good:
            return self.side
        return Side.BLACK if self.side is Side.WHITE else Side.WHITE

    @property
    def size_cp(self) -> int:
        return self.weight_cp if self.engine_cp is None else self.engine_cp

    @property
    def squares(self) -> tuple[Square, ...]:
        refs = (*self.pieces, *self.blockers, *self.others)
        return tuple(dict.fromkeys(ref.square for ref in refs))


def position_factors(board: chess.Board) -> tuple[Factor, ...]:
    """양쪽의 요소를 어림한 크기가 큰 순서로 돌려준다."""
    found: list[Factor] = [*_material(board), *_pins(board), *_mobility(board)]
    for color in (chess.WHITE, chess.BLACK):
        found += _king(board, color)
        found += _pawns(board, color)
        found += _minor_pieces(board, color)
        found += _rooks(board, color)
        found += _weak_squares(board, color)
        found += _cross_fires(board, color)
    found += _development(board)
    found += _center_space(board)
    return tuple(sorted(found, key=lambda f: (-f.weight_cp, f.kind, _place(f))))


def own_view(square: chess.Square, color: chess.Color) -> tuple[int, int]:
    """color가 앉은 쪽에서 본 자리. 크기가 같은 것들을 이 순서로 놓아야 색을 뒤집어도 답이 같다."""
    return chess.square_file(square), _rank(square, color)


def _ordered(squares: Iterable[chess.Square], color: chess.Color) -> list[chess.Square]:
    return sorted(squares, key=lambda s: own_view(s, color))


def _place(factor: Factor) -> tuple[int, int]:
    if not factor.pieces:
        return (0, 0)
    first = factor.pieces[0]
    return own_view(chess.parse_square(first.square), first.side is Side.WHITE)


# --- 기물 수 -------------------------------------------------------------------


def _material(board: chess.Board) -> list[Factor]:
    diff = {
        kind: len(board.pieces(kind, chess.WHITE)) - len(board.pieces(kind, chess.BLACK))
        for kind in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN)
    }
    balance = sum(PIECE_VALUES[kind] * n for kind, n in diff.items())
    if balance == 0:
        return []
    sign = 1 if balance > 0 else -1
    more = [_kind(k) for k, n in diff.items() for _ in range(max(0, sign * n))]
    less = [_kind(k) for k, n in diff.items() for _ in range(max(0, -sign * n))]
    return [
        Factor(
            kind=FactorKind.MATERIAL,
            side=side_of(balance > 0),
            good=True,
            amount=abs(balance),  # 기물 가치의 차이(cp)
            surplus=tuple(more),
            deficit=tuple(less),
            weight_cp=abs(balance),
        )
    ]


# --- 킹 ------------------------------------------------------------------------


def is_endgame(board: chess.Board, attacker: chess.Color) -> bool:
    """attacker의 남은 기물로는 킹을 위협하기 어려운 국면이면 True."""
    force = sum(
        PIECE_VALUES[kind] * len(board.pieces(kind, attacker))
        for kind in (*MINORS, chess.ROOK, chess.QUEEN)
    )
    return not board.pieces(chess.QUEEN, attacker) and force <= _ENDGAME_MATERIAL


def _king(board: chess.Board, color: chess.Color) -> list[Factor]:
    king = board.king(color)
    if king is None:
        return []
    # 첫 줄 메이트와 무너진 폰 방패는 기물이 줄어도 위험하므로 엔드게임인지 따지지 않는다.
    always = [*_back_rank(board, color), *_pawn_shield(board, color)]
    if is_endgame(board, not color):
        return always
    found: list[Factor] = []
    king_file, king_ref = chess.square_file(king), piece_ref(board, king)
    facts = describe_position(board)
    status = facts.white if color == chess.WHITE else facts.black
    castling = status.castling
    for line in status.king_file_lines:
        door = chess.square(chess.FILE_NAMES.index(line.file), chess.square_rank(king))
        if line.half_open and not line.immediate:
            continue
        if door != king and board.piece_at(door) is not None:
            if board.color_at(door) != color or board.piece_type_at(door) in HEAVY:
                continue  # 룩끼리 맞선 줄은 킹의 위험이 아니라 줄다툼이다
        # 막힌 파일은 당장의 위협이 아니다. 막는 기물이 비켜야 문제가 되므로 훨씬 작게 본다.
        held = door != king and board.piece_at(door) is not None  # 킹 옆 칸을 자기 기물이 지키고 섰다
        weight = 10 if len(line.blockers) > 1 else 24 if line.blockers or held else 60
        if line.half_open:
            weight = weight * 4 // 5
        same_file = line.file == chess.FILE_NAMES[king_file]
        if not same_file:
            weight //= 2
        if castling is CastlingStatus.AVAILABLE:
            weight //= 2  # 캐슬링으로 피할 수 있다
        found.append(
            Factor(
                kind=FactorKind.KING_FILE,
                side=side_of(color),
                good=False,
                pieces=(king_ref,),
                others=(line.attacker,),
                blockers=line.blockers,
                file=line.file,
                amount=int(same_file),  # 킹이 바로 그 파일에 있으면 1
                weight_cp=weight,
            )
        )
    found.sort(key=lambda f: -f.weight_cp)
    del found[1:]  # 같은 이야기를 파일마다 되풀이하지 않는다

    zone = king_zone(board, color)
    assert zone is not None
    if len(zone.attackers) >= 2 and zone.hits:
        found.append(
            Factor(
                kind=FactorKind.KING_ATTACK,
                side=side_of(color),
                good=False,
                pieces=(king_ref,),
                others=tuple(piece_ref(board, s) for s in zone.attackers),
                key_square=chess.square_name((*zone.overlaps, *zone.hits)[0]),
                amount=len(zone.attackers),  # 킹 존을 겨누는 기물 수
                weight_cp=_convergence_weight(board, zone, color),
            )
        )
    central = castling is CastlingStatus.LOST and (
        king_file in (3, 4) or _shuts_in_a_rook(board, king, color)
    )
    exposed = any(f.kind is not FactorKind.KING_FILE or not f.blockers for f in found)
    if central and not exposed and board.pieces(chess.QUEEN, not color):
        found.append(
            Factor(
                kind=FactorKind.KING_CENTER,
                side=side_of(color),
                good=False,
                pieces=(king_ref,),
                others=tuple(piece_ref(board, s) for s in zone.attackers),
                weight_cp=35,
            )
        )
    return found + always


def _shuts_in_a_rook(board: chess.Board, king: chess.Square, color: chess.Color) -> bool:
    """캐슬링하지 못한 채 f1(f8)에 서서 g, h파일의 자기 룩을 가둔 킹."""
    corner = (chess.G1, chess.H1) if color == chess.WHITE else (chess.G8, chess.H8)
    return own_view(king, color) == (5, 0) and any(
        board.piece_at(s) == chess.Piece(chess.ROOK, color) for s in corner
    )


def _back_rank(board: chess.Board, color: chess.Color) -> list[Factor]:
    """상대에게 룩이나 퀸이 하나라도 있으면 룩 엔드게임에서도 본다."""
    king, ways = board.king(color), _back_rank_entries(board, color)
    if king is None or not ways:
        return []
    return [
        Factor(
            kind=FactorKind.BACK_RANK,
            side=side_of(color),
            good=False,
            pieces=(piece_ref(board, king),),
            others=tuple(piece_ref(board, s) for s in ways),
            weight_cp=25,
        )
    ]


def shield_gaps(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    """캐슬링 자리의 킹 앞 세 파일에서, 지켜 줄 폰이 없거나 너무 나가 비어 있는 칸.

    한 칸 나간 폰은 아직 방패다. 다만 g3, b3처럼 피앙케토로 나간 폰은 그 뒤에 비숍(또는 킹)이 있어야
    방패로 친다. 중앙 폰은 나가는 것이 제 일이라, 폰도 없고 그 줄을 지키는 룩이나 퀸도 없을 때만 센다.
    """
    king = board.king(color)
    if king is None or _rank(king, color) > 1 or chess.square_file(king) in (3, 4):
        return []
    file, home = chess.square_file(king), _rank(king, color)
    pawns, enemy = board.pieces(chess.PAWN, color), board.occupied_co[not color]
    heavy = (board.rooks | board.queens) & board.occupied_co[color]
    gaps = []
    for f in range(max(0, file - 1), min(7, file + 1) + 1):
        lane = chess.BB_FILES[f]
        nearest = min((r for s in pawns & lane if (r := _rank(s, color)) >= home), default=None)
        if f in (3, 4):
            broken = nearest is None and not heavy & lane
        elif nearest is None or nearest >= 3:
            broken = True
        else:
            behind = _square(f, 1, color)
            guarded = board.piece_type_at(behind) == chess.BISHOP or behind == king
            broken = nearest == 2 and f in (1, 6) and not guarded
        spot = _square(f, home if nearest == home + 1 else home + 1, color)
        if broken and not enemy & chess.BB_SQUARES[spot]:
            gaps.append(spot)
    return gaps


def _pawn_shield(board: chess.Board, color: chess.Color) -> list[Factor]:
    """상대에게 킹을 공격할 전력(퀸, 또는 룩과 나이트나 비숍)이 남아 있을 때만 약점으로 본다."""
    king, gaps = board.king(color), shield_gaps(board, color)
    queen = bool(board.pieces(chess.QUEEN, not color))
    army = board.occupied_co[not color]
    backed = bool(board.rooks & army and (board.knights | board.bishops) & army)
    if king is None or not gaps or not (queen or backed):
        return []
    aimed = {s: officers_of(board, s, not color) for s in gaps}
    gaps.sort(key=lambda s: (-len(aimed[s]), own_view(s, color)))
    own = board.pieces(chess.PAWN, color)
    weight = sum(8 if own & chess.BB_FILES[chess.square_file(s)] else 14 for s in gaps)
    weight += 10 * sum(bool(hunters) for hunters in aimed.values())
    hunters = dict.fromkeys(s for group in aimed.values() for s in group)
    return [
        Factor(
            kind=FactorKind.PAWN_SHIELD,
            side=side_of(color),
            good=False,
            pieces=(piece_ref(board, king),),
            others=tuple(piece_ref(board, s) for s in hunters),
            key_square=chess.square_name(gaps[0]),
            amount=len(gaps),  # 폰이 비어 있는 방패 칸 수
            weight_cp=weight if queen else weight // 2,
        )
    ]


def _convergence_weight(board: chess.Board, zone: KingZone, color: chess.Color) -> int:
    """킹 존에 모인 기물 수로 정하고, 둘 이상이 겹친 칸의 수비가 모자라면 더한다."""
    weight = 25 * (len(zone.attackers) - 1)
    if zone.overlaps:
        spot = zone.overlaps[0]
        guards = [s for s in attackers_of(board, spot, color) if s != zone.king]
        weight += 10 if len(guards) >= len(attackers_of(board, spot, not color)) else 20
    return weight


def _back_rank_entries(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    """첫 줄의 킹이 자기 기물에 갇혀 있을 때, 지키는 기물 없는 첫 줄로 바로 들어올 룩과 퀸."""
    king = board.king(color)
    if king is None or _rank(king, color) != 0 or king_escapes(board, color):
        return []
    home = chess.SquareSet(chess.BB_RANKS[chess.square_rank(king)])
    heavy = chess.SquareSet((board.rooks | board.queens) & board.occupied_co[not color])
    view = with_turn(board, not color)
    entries = {
        move.from_square: move
        for move in view.legal_moves
        if move.from_square in heavy and move.to_square in home and view.gives_check(move)
    }
    ways = []
    for square, move in sorted(entries.items()):
        after = view.copy(stack=False)
        after.push(move)
        if king_escapes(after, color):
            continue  # 룩이 7번째 줄을 떠나 첫 줄로 들어오면 킹이 빠져나갈 길이 생긴다
        if all(s == king for s in attackers_of(board, move.to_square, color)):
            ways.append(square)
    return ways


def king_escapes(board: chess.Board, color: chess.Color) -> chess.SquareSet:
    """첫 줄을 벗어나 킹이 숨 쉴 수 있는 칸."""
    king = board.king(color)
    if king is None:
        return chess.SquareSet()
    return chess.SquareSet(
        s
        for s in chess.SquareSet(chess.BB_KING_ATTACKS[king]) - board.occupied_co[color]
        if chess.square_rank(s) != chess.square_rank(king)
        and not board.is_attacked_by(not color, s)
    )


# --- 폰 ------------------------------------------------------------------------


def is_passed(board: chess.Board, square: chess.Square, color: chess.Color) -> bool:
    ahead = _ahead(square, color, files=(-1, 0, 1))
    own_ahead = _ahead(square, color, files=(0,)) & board.pieces(chess.PAWN, color)
    return not own_ahead and not ahead & board.pieces(chess.PAWN, not color)


def _pawns(board: chess.Board, color: chess.Color) -> list[Factor]:
    side = side_of(color)
    pawns = board.pieces(chess.PAWN, color)
    ordered = _ordered(pawns, color)
    enemy = board.pieces(chess.PAWN, not color)
    found: list[Factor] = []

    def add(kind: FactorKind, squares: Iterable[chess.Square], good: bool, **extra: int) -> None:
        refs = tuple(piece_ref(board, s) for s in squares)
        if refs:
            found.append(
                Factor(
                    kind=kind,
                    side=side,
                    good=good,
                    pieces=refs,
                    file=refs[0].square[0],
                    amount=extra.get("amount", len(refs)),
                    weight_cp=extra["weight_cp"],
                )
            )

    passed = sorted(
        (s for s in ordered if is_passed(board, s, color)), key=lambda s: -_rank(s, color)
    )
    if passed:
        rank = _rank(passed[0], color)
        weight = _PASSED_WEIGHT[rank]
        stop = passed[0] + (8 if color == chess.WHITE else -8)
        if board.color_at(stop) == (not color):
            weight //= 2  # 상대 기물이 바로 앞을 막고 있다
        # amount: 승격까지 남은 칸 수
        add(FactorKind.PASSED_PAWN, passed[:1], True, weight_cp=weight, amount=7 - rank)

    isolated = [
        s for s in ordered if s not in passed and not _neighbors(chess.square_file(s)) & pawns
    ]
    half_open = [s for s in isolated if not enemy & chess.BB_FILES[chess.square_file(s)]]
    # 실제로 공격받는 폰, 그다음 정면이 열린 폰을 먼저 말한다
    isolated.sort(key=lambda s: (not attackers_of(board, s, not color), s not in half_open))
    add(
        FactorKind.ISOLATED_PAWN,
        isolated,
        False,
        weight_cp=15 * len(isolated) + 10 * len(half_open),
    )

    doubled = [
        s
        for s in ordered
        if len(pawns & chess.BB_FILES[chess.square_file(s)]) > 1
    ]
    if doubled:
        first = chess.square_file(doubled[0])
        same = [s for s in doubled if chess.square_file(s) == first]
        same.sort(key=lambda s: not attackers_of(board, s, not color))
        extra_pawns = len(doubled) - len({chess.square_file(s) for s in doubled})
        add(FactorKind.DOUBLED_PAWN, same, False, weight_cp=12 * extra_pawns, amount=extra_pawns)

    step = 8 if color == chess.WHITE else -8
    backward = [
        s
        for s in ordered
        if s not in isolated
        and s not in passed
        and board.piece_type_at(s + step) != chess.PAWN
        and board.attackers(not color, s + step) & enemy
        and not any(
            _rank(n, color) <= _rank(s, color) for n in _neighbors(chess.square_file(s)) & pawns
        )
    ]
    add(FactorKind.BACKWARD_PAWN, backward[:1], False, weight_cp=15)
    return found


# --- 나이트와 비숍 ----------------------------------------------------------------


def safe_squares(board: chess.Board, square: chess.Square) -> chess.SquareSet:
    """square의 기물이 갈 수 있고 상대 폰에게 바로 잡히지 않는 칸."""
    color = board.color_at(square)
    if color is None:
        return chess.SquareSet()
    reach = board.attacks(square) & ~board.occupied_co[color]
    enemy_pawns = board.pieces(chess.PAWN, not color)
    return chess.SquareSet(
        s for s in reach if not board.attackers(not color, s) & enemy_pawns
    )


def _is_trapped(board: chess.Board, square: chess.Square, color: chess.Color) -> bool:
    """공격받는데 갈 곳이 없는 기물. 핀으로 묶인 기물은 갇힌 것이 아니라 핀으로 다룬다."""
    if not attackers_of(board, square, not color) or board.is_pinned(color, square):
        return False
    if board.piece_type_at(square) in HEAVY and not winnable(board, square, not color):
        return False  # 룩과 퀸은 같은 급과 마주 보는 일이 흔하므로 정말 잃을 때만 갇혔다고 한다
    return not escape_squares(board, square)


def is_undeveloped(board: chess.Board, square: chess.Square) -> bool:
    piece = board.piece_at(square)
    return piece is not None and _HOME_MINORS[piece.color].get(square) == piece.piece_type


def _minor_pieces(board: chess.Board, color: chess.Color) -> list[Factor]:
    side = side_of(color)
    pawns, enemy_pawns = board.pieces(chess.PAWN, color), board.pieces(chess.PAWN, not color)
    found: list[Factor] = []
    for kind in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        for square in board.pieces(kind, color):
            ref = piece_ref(board, square)
            chased = _ahead(square, color, files=(-1, 1)) & enemy_pawns
            if (
                kind in MINORS
                and 3 <= _rank(square, color) <= 5
                and board.attackers(color, square) & pawns
                and not chased
                and is_hole(board, square, color)
                and 1 <= chess.square_file(square) <= 6
                and not winnable(board, square, not color)
            ):
                found.append(
                    Factor(
                        kind=FactorKind.OUTPOST,
                        side=side,
                        good=True,
                        pieces=(ref,),
                        weight_cp=40 if kind == chess.KNIGHT else 20,
                    )
                )
                continue
            if is_undeveloped(board, square):
                continue
            room = len(safe_squares(board, square))
            walls = same_color_pawns(board, square) if kind == chess.BISHOP else chess.SquareSet()
            if len(walls) >= 2 and room <= 4 and _shut_in(board, square, walls, color):
                found.append(
                    Factor(
                        kind=FactorKind.BAD_BISHOP,
                        side=side,
                        good=False,
                        pieces=(ref,),
                        amount=len(walls),  # 비숍과 같은 색 칸에 선 자기 중앙 폰 수
                        weight_cp=15 * len(walls),
                    )
                )
            elif _is_trapped(board, square, color):
                found.append(
                    Factor(
                        kind=FactorKind.TRAPPED_PIECE,
                        side=side,
                        good=False,
                        pieces=(ref,),
                        others=tuple(
                            piece_ref(board, s) for s in attackers_of(board, square, not color)
                        ),
                        weight_cp={chess.ROOK: 60, chess.QUEEN: 90}.get(kind, 45),
                    )
                )
            elif kind in MINORS and room <= 1:
                found.append(
                    Factor(
                        kind=FactorKind.PASSIVE_PIECE,
                        side=side,
                        good=False,
                        pieces=(ref,),
                        amount=room,  # 안전하게 갈 수 있는 칸 수
                        weight_cp=35 if room == 0 else 25,
                    )
                )
    bishops = [len(board.pieces(chess.BISHOP, c)) for c in (color, not color)]
    if bishops[0] >= 2 and bishops[1] < 2:
        found.append(
            Factor(
                kind=FactorKind.BISHOP_PAIR,
                side=side,
                good=True,
                pieces=tuple(piece_ref(board, s) for s in _ordered(board.pieces(chess.BISHOP, color), color)),
                weight_cp=35,
            )
        )
    return found


def same_color_pawns(board: chess.Board, square: chess.Square) -> chess.SquareSet:
    """비숍과 같은 색 칸에 나와 있는 자기편 중앙(c~f파일) 폰. 많을수록 비숍의 길이 막힌다."""
    color = board.color_at(square)
    if color is None:
        return chess.SquareSet()
    shade = chess.BB_LIGHT_SQUARES if chess.BB_LIGHT_SQUARES & chess.BB_SQUARES[square] else chess.BB_DARK_SQUARES
    return chess.SquareSet(
        s
        for s in board.pieces(chess.PAWN, color) & shade
        if 2 <= chess.square_file(s) <= 5 and _rank(s, color) >= 2
    )


def _shut_in(
    board: chess.Board, bishop: chess.Square, walls: chess.SquareSet, color: chess.Color
) -> bool:
    """비숍이 막혀 나아갈 수 없는 같은 색 폰들 뒤에 있거나, 그 폰에 앞 대각선이 바로 막혔는지.

    폰 사슬 바깥으로 나왔거나 앞이 세 칸 넘게 트인 비숍은 폰이 같은 색에 있어도 나쁜 비숍이 아니다.
    """
    rank = _rank(bishop, color)
    fixed = [s for s in walls if _is_fixed(board, s, color)]
    ahead = [s for s in board.attacks(bishop) if _rank(s, color) > rank]
    file = chess.square_file(bishop)
    longest = max(
        sum((chess.square_file(s) > file) == right and s not in walls for s in ahead)
        for right in (False, True)
    )
    if not fixed or longest >= 3:
        return False
    return all(_rank(s, color) > rank for s in fixed) or any(s in walls for s in ahead)


def _is_fixed(board: chess.Board, pawn: chess.Square, color: chess.Color) -> bool:
    return board.piece_type_at(pawn + (8 if color == chess.WHITE else -8)) == chess.PAWN


# --- 타깃에 겹친 화력 --------------------------------------------------------------


def _rooks(board: chess.Board, color: chess.Color) -> list[Factor]:
    """열린 파일이나 6~7번째 줄의 룩과 퀸. 실제로 겨누는 것이 없으면 근거로 삼지 않는다."""
    found: list[Factor] = []
    for square in _ordered((s for kind in HEAVY for s in board.pieces(kind, color)), color):
        view, rank = invasion(board, square), _rank(square, color)
        rook = board.piece_type_at(square) == chess.ROOK
        inside = rook and rank in (5, 6)
        rivals = board.rooks & board.occupied_co[not color] & chess.BB_FILES[chess.square_file(square)]
        if not view.targets or not (inside or (view.open_file and not rivals)):
            continue
        pressed = [
            s
            for s in view.prey[:2]
            if len(attackers_of(board, s, color)) >= len(attackers_of(board, s, not color))
        ]
        weight = 8 * len(pressed) + (10 if view.castling else 0) + (6 if view.partners else 0)
        if inside:
            weight += 35 if rank == 6 else 30
            weight += 5 if view.open_file else 0
        else:
            weight += (15 if rook else 5) + 5 * len(view.entries[:2])
        found.append(
            Factor(
                kind=FactorKind.ROOK_SEVENTH if inside else FactorKind.ROOK_FILE,
                side=side_of(color),
                good=True,
                pieces=(piece_ref(board, square),),
                others=tuple(piece_ref(board, s) for s in view.prey[:2]),
                file=chess.FILE_NAMES[chess.square_file(square)] if view.open_file else None,
                amount=rank + 1,  # 자기 쪽에서 센 줄 번호
                weight_cp=weight,
            )
        )
    return found


def _weak_squares(board: chess.Board, color: chess.Color) -> list[Factor]:
    """color의 화력이 겹친 구멍 가운데 가장 깊은 곳 하나."""
    if is_endgame(board, color) and is_endgame(board, not color):
        return []
    found = weak_squares(board, color)
    if not found:
        return []
    best = found[0]
    weight = {3: 5, 4: 18, 5: 24}[_rank(best.square, color)]
    weight += min(12, 4 * best.margin) + (6 if 2 <= chess.square_file(best.square) <= 5 else 0)
    return [
        Factor(
            kind=FactorKind.WEAK_SQUARE,
            side=side_of(color),
            good=True,
            pieces=tuple(piece_ref(board, s) for s in best.attackers),
            key_square=chess.square_name(best.square),
            amount=len(best.attackers),  # 겹쳐 겨누는 기물 수(폰 제외)
            weight_cp=weight,
        )
    ]


def _cross_fires(board: chess.Board, color: chess.Color) -> list[Factor]:
    """color의 기물 가운데 상대의 협공을 받는 것. 가장 급한 둘만 본다."""
    found: list[Factor] = []
    fires = cross_fires(board, not color)[:2]
    for fire in fires:
        kind = board.piece_type_at(fire.target)
        # 폰이 지키고 있으면 수가 더 많아도 먼저 잡을 수 없으니, 정말 잡을 수 있을 때만 더한다.
        spare = 8 * fire.margin if winnable(board, fire.target, not color) else 0
        weight = 20 + spare + (0 if kind == chess.PAWN else 8)
        weight += 10 if any(board.piece_type_at(s) != chess.PAWN for s in fire.tied) else 0
        found.append(
            Factor(
                kind=FactorKind.CROSS_FIRE,
                side=side_of(color),
                good=False,
                pieces=(piece_ref(board, fire.target),),
                others=tuple(piece_ref(board, s) for s in fire.attackers),
                amount=len(fire.attackers),
                weight_cp=min(60, weight),
            )
        )
    return found + _pressure_points(board, color, {fire.target for fire in fires})


def _pressure_points(
    board: chess.Board, color: chess.Color, told: set[chess.Square]
) -> list[Factor]:
    """color의 기물 가운데 상대가 바로 잡거나 한 수(증원, 수비 제거)면 무너뜨리는 것. 협공으로 말한 것은 뺀다."""
    points = [p for p in pressure_points(board, not color) if p.target not in told]
    return [
        Factor(
            kind=FactorKind.PRESSURE_POINT,
            side=side_of(color),
            good=False,
            pieces=(piece_ref(board, point.target),),
            others=tuple(piece_ref(board, s) for s in point.attackers),
            amount=len(point.attackers),
            weight_cp=18 + min(12, PIECE_VALUES[board.piece_type_at(point.target) or chess.PAWN] // 50),
        )
        for point in points[:3]
    ]


# --- 기물 하나의 상태 --------------------------------------------------------------


def piece_note(board: chess.Board, square: chess.Square, good: bool) -> PieceNote | None:
    """square의 기물이 활약하는(good) 또는 부진한 까닭. 판에서 확인되지 않으면 None."""
    piece = board.piece_at(square)
    if piece is None or piece.piece_type in (chess.PAWN, chess.KING):
        return None
    room = len(safe_squares(board, square))
    name = chess.square_name(square)
    prey = _ordered(
        board.attacks(square) & board.occupied_co[not piece.color] & ~board.kings, piece.color
    )
    if good:
        for pin in find_pins(board):
            if pin.pinner.square == name:
                return PieceNote(trait=PieceTrait.PINS, refs=(pin.pinned, pin.behind))
        king = board.king(not piece.color)
        if king is not None and not is_endgame(board, piece.color):
            near = board.attacks(square) & chess.BB_KING_ATTACKS[king]
            aimed = _ordered(near & ~board.occupied_co[piece.color], piece.color)
            if aimed:
                return PieceNote(
                    trait=PieceTrait.AIMS_AT_KING,
                    refs=(piece_ref(board, king),),
                    squares=tuple(chess.square_name(s) for s in aimed),
                )
        file = chess.BB_FILES[chess.square_file(square)]
        if piece.piece_type == chess.ROOK and not board.pieces(chess.PAWN, piece.color) & file:
            return PieceNote(trait=PieceTrait.OPEN_LINE)
        if prey:
            # 지키는 기물이 적은 것을 먼저 말한다
            prey.sort(key=lambda s: len(attackers_of(board, s, not piece.color)))
            refs = tuple(piece_ref(board, s) for s in prey)
            return PieceNote(trait=PieceTrait.ATTACKS, refs=refs)
        forward = activity_of(board, square).forward
        if len(forward) >= 2:
            return PieceNote(trait=PieceTrait.FORWARD, squares=forward, amount=len(forward))
        central = [s for s in _ordered(_CENTER, piece.color) if s in board.attacks(square) or s == square]
        if piece.piece_type in MINORS and len(central) >= 2:
            return PieceNote(
                trait=PieceTrait.CENTRAL, squares=tuple(chess.square_name(s) for s in central)
            )
        return None
    if is_undeveloped(board, square):
        return PieceNote(trait=PieceTrait.AT_HOME)
    for pin in find_pins(board):
        if pin.pinned.square == name:
            return PieceNote(trait=PieceTrait.PINNED, refs=(pin.pinner,))
    if room <= (2 if piece.piece_type in MINORS else 3):
        return PieceNote(trait=PieceTrait.CRAMPED, amount=room)
    if piece.piece_type == chess.KNIGHT and chess.square_file(square) in (0, 7):
        return PieceNote(trait=PieceTrait.ON_RIM)
    return None


# --- 양쪽을 견주는 요소 ------------------------------------------------------------


def _pins(board: chess.Board) -> list[Factor]:
    return [
        Factor(
            kind=FactorKind.PIN,
            side=pin.pinner.side,
            good=True,
            pieces=(pin.pinner,),
            others=(pin.pinned, pin.behind),
            amount=int(pin.absolute),  # 뒤의 기물이 킹이면 1
            weight_cp=25 if pin.absolute else 15,
        )
        for pin in find_pins(board)
        if pin.pinned.kind is not PieceKind.PAWN
    ]


def _development(board: chess.Board) -> list[Factor]:
    home = {
        color: [s for s in squares if is_undeveloped(board, s)]
        for color, squares in _HOME_MINORS.items()
    }
    gap = len(home[chess.BLACK]) - len(home[chess.WHITE])
    if abs(gap) < 2 or any(is_endgame(board, color) for color in chess.COLORS):
        return []
    late = chess.BLACK if gap > 0 else chess.WHITE
    return [
        Factor(
            kind=FactorKind.DEVELOPMENT,
            side=side_of(late),
            good=False,
            pieces=tuple(piece_ref(board, s) for s in _ordered(home[late], late)),
            amount=abs(gap),  # 상대보다 덜 나온 기물 수
            weight_cp=25 * abs(gap),
        )
    ]


def center_control(board: chess.Board, color: chess.Color) -> chess.SquareSet:
    """넓은 중앙 16칸(c3~f6) 가운데 상대보다 더 많은 기물로 지배하는 칸."""
    return chess.SquareSet(
        s
        for s in WIDE_CENTER
        if len(board.attackers(color, s)) > len(board.attackers(not color, s))
    )


def _center_space(board: chess.Board) -> list[Factor]:
    """중앙에서 지배하는 칸 수로 공간을 견준다. 폰이 더 나아간 쪽일 때만 공간으로 본다."""
    if any(is_endgame(board, color) for color in chess.COLORS):
        return []
    held = {c: center_control(board, c) for c in chess.COLORS}
    gap = len(held[chess.WHITE]) - len(held[chess.BLACK])
    ahead = gap > 0
    pawns = {
        c: [s for s in _ordered(board.pieces(chess.PAWN, c), c) if 2 <= chess.square_file(s) <= 5]
        for c in chess.COLORS
    }
    reach = {c: sum(max(0, _rank(s, c) - 1) for s in pawns[c]) for c in chess.COLORS}
    push = reach[ahead] - reach[not ahead]
    if abs(gap) < 3 or push <= 0:
        return []
    return [
        Factor(
            kind=FactorKind.CENTER_SPACE,
            side=side_of(ahead),
            good=True,
            pieces=tuple(piece_ref(board, s) for s in pawns[ahead] if _rank(s, ahead) >= 3),
            amount=abs(gap),  # 중앙에서 더 지배하는 칸 수
            weight_cp=min(50, 5 * abs(gap) + 4 * push),
        )
    ]


def _mobility(board: chess.Board) -> list[Factor]:
    """기물 하나가 아니라 전체가 얼마나 앞에서 일하는지 견준다."""
    if board.is_check():
        return []  # 체크를 받으면 먼저 피해야 해서 비교가 되지 않는다
    gap = army_activity(board, chess.WHITE) - army_activity(board, chess.BLACK)
    if abs(gap) < 2.5:
        return []
    return [
        Factor(
            kind=FactorKind.MOBILITY,
            side=side_of(gap > 0),
            good=True,
            amount=round(abs(gap)),  # 평균보다 더 일하는 정도(표준편차)의 차이
            weight_cp=min(50, round(8 * abs(gap))),
        )
    ]


# --- 도우미 --------------------------------------------------------------------


def with_turn(board: chess.Board, color: chess.Color) -> chess.Board:
    """color가 둘 차례라고 가정한 사본."""
    view = board.copy(stack=False)
    if view.turn != color:
        view.turn = color
        view.ep_square = None
    return view


def _rank(square: chess.Square, color: chess.Color) -> int:
    rank = chess.square_rank(square)
    return rank if color == chess.WHITE else 7 - rank


def _square(file: int, rank: int, color: chess.Color) -> chess.Square:
    """color가 앉은 쪽에서 센 줄 번호로 칸을 만든다."""
    return chess.square(file, rank if color == chess.WHITE else 7 - rank)


def _ahead(
    square: chess.Square, color: chess.Color, *, files: tuple[int, ...]
) -> chess.SquareSet:
    """square보다 앞쪽 랭크에 있는, 지정한 파일들의 칸."""
    file = chess.square_file(square)
    return chess.SquareSet(
        chess.square(file + step, rank)
        for step in files
        if 0 <= file + step < 8
        for rank in range(8)
        if (rank > chess.square_rank(square)) == (color == chess.WHITE)
        and rank != chess.square_rank(square)
    )


def _neighbors(file: int) -> chess.SquareSet:
    mask = chess.SquareSet()
    for near in (file - 1, file + 1):
        if 0 <= near < 8:
            mask |= chess.BB_FILES[near]
    return mask


def piece_ref(board: chess.Board, square: chess.Square) -> PieceRef:
    piece = board.piece_at(square)
    if piece is None:
        raise ValueError(f"{chess.square_name(square)}에 기물이 없습니다")
    return PieceRef(
        side=side_of(piece.color), kind=_kind(piece.piece_type), square=chess.square_name(square)
    )


def _kind(piece_type: chess.PieceType) -> PieceKind:
    return PieceKind(chess.piece_name(piece_type))


def side_of(white: bool) -> Side:
    return Side.WHITE if white else Side.BLACK
