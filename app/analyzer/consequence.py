"""'그래서 뭐?'에 답할 구체적인 제약과 손익을 계산한다(ConsequenceSummary).

"룩이 e3을 겨눈다"는 관찰일 뿐이다. 여기서는 그 근거 때문에 상대가 무엇을 못 하고 무엇을 잃는지를
판에서 다시 세어 볼 수 있는 값으로 바꾼다. 계산되지 않는 것은 비워 두고, 말로 채우지 않는다.

- active_power_gap: 킹이 가운데 남아 이어지지 못한 룩과 적진까지 닿는 상대 룩의 차이, 또는 덜 나온 기물의 차이
- breach_forecast: 타깃의 공격 수와 수비 수, 한 수 뒤에 뒤집히는지, 뚫리면 드러나는 기물
- escape_denied: 캐슬링으로 피해도 방패 폰이 뚫리는지
- castling_lost: 가운데 남은 킹이 캐슬링할 권리마저 잃었는지
- material_or_promotion_path: 기물을 얻거나, 남는 기물이 있거나, 막을 수 없는 통과 폰이 있는지
- entry_denied: 상대 기물이 나오면 바로 잡히는 칸
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from enum import StrEnum

import chess

from app.analyzer.activity import escape_squares
from app.analyzer.fact_extractor import PIECE_VALUES, best_exchange, exchange_gain
from app.analyzer.position_factors import MINORS, is_passed, is_undeveloped, piece_ref
from app.analyzer.pressure import (
    HEAVY,
    OFFICERS,
    EscapeRoute,
    TargetPressure,
    attackers_of,
    fire_on,
    king_zone,
    tied_defenders,
    winnable,
)
from app.core.schemas import PieceRef, Schema, Side, Square, UciMove

EVEN_MATERIAL_CP = 200  # 기물 차이가 이보다 작을 때만 '사실상 룩을 더 쓴다'고 말한다


class PowerGap(Schema):
    """기물 수는 비슷한데 한쪽 기물만 일하는 모습."""

    side: Side  # 전력을 더 쓰는 쪽
    idle_rooks: tuple[Square, ...] = ()  # 가운데 남은 킹 때문에 이어지지 못하고 제자리에 선 상대 룩
    active_rooks: tuple[Square, ...] = ()  # 자기 폰이 없는 파일에서 적진까지 닿는 룩
    idle_minors: tuple[Square, ...] = ()  # 아직 시작 칸에 있는 상대 나이트와 비숍
    gap: int  # 일하는 룩, 또는 나온 나이트와 비숍 수의 차이


class BreachTrigger(StrEnum):
    NOW = "now"  # 지금 바로 잡을 수 있다
    REINFORCE = "reinforce"  # 공격이 하나 늘면 뚫린다
    REMOVE = "remove"  # 수비 기물을 잡거나 쫓으면 뚫린다
    LEAVES = "leaves"  # 묶인 수비 기물이 비키면 뚫린다


class BreachForecast(Schema):
    target: Square
    attackers: int  # 지금 겨누는 수. 겹쳐 선 기물도 센다
    defenders: int
    trigger: BreachTrigger
    move: UciMove | None = None  # REINFORCE, REMOVE에서 두는 한 수
    guard: Square | None = None  # REMOVE, LEAVES에서 사라지는 수비 기물
    attackers_after: int  # 그 일이 일어난 뒤의 수
    defenders_after: int
    # 타깃에서 교환이 끝난 뒤 새로 공격받는 상대 기물과 킹. 비싼 것이 먼저다
    exposed: tuple[PieceRef, ...] = ()
    # 새로 공격받는 기물 바로 뒤에 같은 줄로 서 있는 기물과 킹
    behind: tuple[PieceRef, ...] = ()

    @property
    def flips(self) -> bool:
        """지금은 버티지만 그 한 수 뒤에는 공격이 수비보다 많아지는가."""
        return self.attackers <= self.defenders and self.attackers_after > self.defenders_after


class EscapeDenied(Schema):
    """캐슬링해도 방패가 뚫린다. 엔진도 캐슬링을 해결책으로 보지 않을 때만 적는다."""

    route: EscapeRoute
    cost_cp: int  # 캐슬링한 뒤 상대가 지금보다 더 좋아지는 정도


class PathKind(StrEnum):
    MATE = "mate"
    PROMOTION = "promotion"  # 수순 안에서 폰이 승격한다
    UNSTOPPABLE = "unstoppable"  # 막을 기물이 없는 통과 폰
    WINS = "wins"  # 수순이나 교환으로 기물을 얻는다
    SURPLUS = "surplus"  # 똑같이 바꾸고 나면 더 가진 기물이 남는다


class MaterialPath(Schema):
    kind: PathKind
    gain_cp: int = 0
    piece: PieceRef | None = None  # 잃는 기물, 또는 승격하는 폰


class EntryDenied(Schema):
    runner: PieceRef
    square: Square
    guard: PieceRef


class ConsequenceSummary(Schema):
    active_power_gap: PowerGap | None = None
    breach_forecast: BreachForecast | None = None
    escape_denied: EscapeDenied | None = None
    material_or_promotion_path: MaterialPath | None = None
    entry_denied: EntryDenied | None = None
    castling_lost: Side | None = None  # 캐슬링할 권리를 잃은 채 킹이 가운데 남은 쪽

    @property
    def is_concrete(self) -> bool:
        """형세가 뚜렷이 기운 까닭이라고 말할 만한 손익이나 제약이 하나라도 있는가."""
        return any(
            found is not None
            for found in (
                self.active_power_gap,
                self.breach_forecast,
                self.escape_denied,
                self.material_or_promotion_path,
                self.castling_lost,
            )
        )


# --- 전력 격차 -------------------------------------------------------------------


def power_gap(board: chess.Board, by: chess.Color) -> PowerGap | None:
    """상대 킹이 가운데 남아 룩이 놀고 있을 때, by가 룩을 몇 개 더 쓰는 셈인지."""
    king = board.king(not by)
    if king is None or chess.square_file(king) not in (3, 4, 5) or _rank(king, not by) != 0:
        return None
    if abs(_balance(board)) >= EVEN_MATERIAL_CP:
        return None
    rooks = {color: list(board.pieces(chess.ROOK, color)) for color in chess.COLORS}
    working = {color: [s for s in rooks[color] if _works(board, s)] for color in chess.COLORS}
    idle = [s for s in rooks[not by] if s not in working[not by] and _is_stranded(board, s)]
    gap = len(working[by]) - len(working[not by])
    if not idle or gap < 1:
        return None
    return PowerGap(
        side=Side.WHITE if by else Side.BLACK,
        idle_rooks=tuple(chess.square_name(s) for s in idle),
        active_rooks=tuple(chess.square_name(s) for s in working[by]),
        gap=gap,
    )


def development_gap(board: chess.Board, by: chess.Color) -> PowerGap | None:
    """상대가 덜 꺼낸 나이트와 비숍만큼 by가 기물을 더 쓰는 셈인지."""
    home = {
        color: [s for kind in MINORS for s in board.pieces(kind, color) if is_undeveloped(board, s)]
        for color in chess.COLORS
    }
    gap = len(home[not by]) - len(home[by])
    if gap < 2 or abs(_balance(board)) >= EVEN_MATERIAL_CP:
        return None
    return PowerGap(
        side=Side.WHITE if by else Side.BLACK,
        idle_minors=tuple(chess.square_name(s) for s in home[not by]),
        gap=gap,
    )


def _works(board: chess.Board, rook: chess.Square) -> bool:
    """자기 폰이 없는 파일에 서서 판의 절반 너머까지 닿는 룩. 앞에 겹쳐 선 자기 룩과 퀸은 통과한다."""
    color = board.color_at(rook)
    assert color is not None
    lane = chess.BB_FILES[chess.square_file(rook)]
    if board.pieces(chess.PAWN, color) & lane:
        return False
    view = board.copy(stack=False)
    for s in chess.SquareSet(lane & board.occupied_co[color]):
        if s != rook and board.piece_type_at(s) in HEAVY:
            view.remove_piece_at(s)
    return any(_rank(s, color) >= 4 for s in view.attacks(rook) & lane)


def _is_stranded(board: chess.Board, rook: chess.Square) -> bool:
    """맨 뒤 줄에 선 채 다른 룩과 이어지지 못한 룩."""
    color = board.color_at(rook)
    assert color is not None
    linked = board.attacks(rook) & board.pieces(chess.ROOK, color)
    return _rank(rook, color) == 0 and not linked


# --- 수비 붕괴 예고 ----------------------------------------------------------------


def breach_forecast(
    board: chess.Board, proof: TargetPressure, by: chess.Color
) -> BreachForecast | None:
    """근거의 타깃이 지금, 또는 한 수 뒤에 어떻게 뚫리는지. 버티는 타깃이면 None."""
    goals = [
        s
        for s in map(chess.parse_square, proof.target_squares)
        if board.color_at(s) != by and board.piece_type_at(s) != chess.KING
    ]
    for goal in goals[:1]:
        if board.piece_at(goal) is not None and winnable(board, goal, by):
            return _forecast(board, board, goal, by, BreachTrigger.NOW)
    # 빈칸은 킹 바로 옆일 때만 '뚫린다'고 말할 수 있다. 다른 빈칸에 화력이 느는 것은 손익이 아니다
    king = board.king(not by)
    real = [s for s in goals if board.piece_at(s) or king is not None and chess.square_distance(king, s) == 1]
    if coming := [m for m in proof.one_ply if chess.parse_square(m.target) in real]:
        # 공격 수가 실제로 수비 수를 넘는 한 수를 먼저 고른다. 말로 세어 보여 줄 수 있기 때문이다
        chosen = [_after(board, m.move, m.guard, m.target, by) for m in coming]
        pairs = list(zip(coming, chosen, strict=True))
        move, after = max(
            pairs, key=lambda p: (p[0].played, p[0].wins, _margin(p[1], p[0].target, by) > 0)
        )
        trigger = BreachTrigger.REINFORCE if move.guard is None else BreachTrigger.REMOVE
        found = _forecast(board, after, chess.parse_square(move.target), by, trigger)
        return found.model_copy(update={"move": move.move, "guard": move.guard})
    for goal in goals:
        if board.piece_at(goal) is None:
            continue
        for guard in tied_defenders(board, goal, by):
            if chess.square_name(guard) in proof.target_squares:
                continue
            after = board.copy(stack=False)
            after.remove_piece_at(guard)
            found = _forecast(board, after, goal, by, BreachTrigger.LEAVES)
            return found.model_copy(update={"guard": chess.square_name(guard)})
    return _king_door(board, goals, by)


def _king_door(
    board: chess.Board, goals: Sequence[chess.Square], by: chess.Color
) -> BreachForecast | None:
    """상대 킹 바로 옆의 빈칸에 by의 기물이 손해 없이 들어갈 수 있으면 이미 뚫린 문이다."""
    zone = king_zone(board, not by)
    if zone is None:
        return None
    for goal in goals:
        if board.piece_at(goal) is not None or goal not in zone.hits:
            continue
        guards = [s for s in fire_on(board, goal, not by) if s != zone.king]
        if len(fire_on(board, goal, by)) >= 2 and len(fire_on(board, goal, by)) > len(guards):
            return _forecast(board, board, goal, by, BreachTrigger.NOW)
    return None


def _after(
    board: chess.Board, uci: UciMove, guard: Square | None, target: Square, by: chess.Color
) -> chess.Board:
    """한 수를 두고, 쫓긴 수비 기물이면 자리를 비운 것으로 본 판."""
    after = _turn(board, by)
    after.push(chess.Move.from_uci(uci))
    if guard is not None and uci[2:4] != guard:
        after.remove_piece_at(chess.parse_square(guard))
    return _turn(after, by)


def _margin(board: chess.Board, target: Square, by: chess.Color) -> int:
    goal = chess.parse_square(target)
    return len(fire_on(board, goal, by)) - len(fire_on(board, goal, not by))


def _forecast(
    before: chess.Board,
    after: chess.Board,
    goal: chess.Square,
    by: chess.Color,
    trigger: BreachTrigger,
) -> BreachForecast:
    exposed, behind = _exposed(before, after, goal, by)
    return BreachForecast(
        target=chess.square_name(goal),
        attackers=len(fire_on(before, goal, by)),
        defenders=len(fire_on(before, goal, not by)),
        trigger=trigger,
        attackers_after=len(fire_on(after, goal, by)),
        defenders_after=len(fire_on(after, goal, not by)),
        exposed=exposed,
        behind=behind,
    )


def _exposed(
    before: chess.Board, after: chess.Board, goal: chess.Square, by: chess.Color
) -> tuple[tuple[PieceRef, ...], tuple[PieceRef, ...]]:
    """goal에서 교환을 끝까지 한 뒤, 거기 선 by의 기물이 새로 공격하는 상대 기물과 그 바로 뒤의 기물."""
    end = _traded(_turn(after, by), goal)
    if end is None or end.color_at(goal) != by:
        return (), ()
    enemy = end.occupied_co[not by] & ~end.pawns
    fresh = [s for s in end.attacks(goal) & enemy if not before.is_attacked_by(by, s)]
    hidden = []
    for s in fresh:
        view = end.copy(stack=False)
        view.remove_piece_at(s)
        hidden += [t for t in view.attacks(goal) & ~end.attacks(goal) & enemy]

    def worth(square: chess.Square) -> int:
        kind = end.piece_type_at(square)
        return -10_000 if kind == chess.KING else -PIECE_VALUES[kind or chess.PAWN]

    def refs(squares: Iterable[chess.Square]) -> tuple[PieceRef, ...]:
        return tuple(piece_ref(end, s) for s in sorted(squares, key=worth))

    return refs(fresh), refs(hidden)


def _traded(board: chess.Board, goal: chess.Square) -> chess.Board | None:
    """둘 차례인 쪽이 goal을 잡고, 서로 이득일 때만 되잡으며 교환을 끝낸 판. 잡을 수 없으면 None."""
    view, started = board.copy(stack=False), False
    while True:
        captures = list(view.generate_legal_captures(to_mask=chess.BB_SQUARES[goal]))
        if not started and board.piece_at(goal) is None:
            captures = [
                chess.Move(s, goal)
                for s in attackers_of(view, goal, view.turn)
                if view.is_legal(chess.Move(s, goal))
            ]
        if not captures:
            return view if started else None
        cheapest = min(captures, key=lambda m: _price(view, m))
        if started and exchange_gain(view, cheapest) <= 0:
            return view
        view.push(cheapest)
        started = True


def _price(board: chess.Board, move: chess.Move) -> int:
    kind = board.piece_type_at(move.from_square)
    return 10_000 if kind == chess.KING else PIECE_VALUES[kind or chess.PAWN]


# --- 기물과 승격 ------------------------------------------------------------------


def unstoppable(board: chess.Board, pawn: chess.Square) -> bool:
    """상대에게 킹과 폰만 남았고, 상대 킹이 폰을 따라잡지 못하며, 앞길이 비어 있는 통과 폰."""
    color = board.color_at(pawn)
    assert color is not None
    if any(board.pieces(kind, not color) for kind in OFFICERS) or not is_passed(board, pawn, color):
        return False
    king = board.king(not color)
    file, goal_rank = chess.square_file(pawn), 7 if color == chess.WHITE else 0
    goal = chess.square(file, goal_rank)
    if king is None or chess.SquareSet.between(pawn, goal) & board.occupied or board.piece_at(goal):
        return False
    steps = min(5, abs(goal_rank - chess.square_rank(pawn)))  # 시작 칸에서는 두 칸을 나아간다
    pursuit = chess.square_distance(king, goal) - (board.turn != color)
    return pursuit > steps


def material_path(
    board: chess.Board,
    by: chess.Color,
    *,
    lead_cp: int = 0,
    runner: chess.Square | None = None,
    line_gain_cp: int = 0,
    promotes: bool = False,
    mates: bool = False,
    prize: chess.Square | None = None,
) -> MaterialPath | None:
    """이 근거가 기물의 득실로 이어지는 길. 큰 것부터 본다."""
    pawn = piece_ref(board, runner) if runner is not None else None
    if mates:
        return MaterialPath(kind=PathKind.MATE)
    if promotes:
        return MaterialPath(kind=PathKind.PROMOTION, gain_cp=line_gain_cp, piece=pawn)
    if runner is not None and unstoppable(board, runner):
        return MaterialPath(kind=PathKind.UNSTOPPABLE, piece=pawn)
    if line_gain_cp >= 100:
        victim = piece_ref(board, prize) if prize is not None else None
        return MaterialPath(kind=PathKind.WINS, gain_cp=line_gain_cp, piece=victim)
    if prize is not None and (gain := best_exchange(_turn(board, by), prize)) >= 100:
        return MaterialPath(kind=PathKind.WINS, gain_cp=gain, piece=piece_ref(board, prize))
    if lead_cp >= 100:
        return MaterialPath(kind=PathKind.SURPLUS, gain_cp=lead_cp)
    return None


# --- 진입 차단 -------------------------------------------------------------------


def entry_denied(
    board: chess.Board, targets: Iterable[Square], by: chess.Color
) -> EntryDenied | None:
    """상대 기물이 나오고 싶어도, 나오면 손해를 보며 잡히는 빈 타깃 칸."""
    for name in targets:
        square = chess.parse_square(name)
        guards = attackers_of(board, square, by)
        if board.piece_at(square) is not None or not guards:
            continue
        for runner in attackers_of(board, square, not by):
            if board.piece_type_at(runner) in OFFICERS and square not in escape_squares(board, runner):
                return EntryDenied(
                    runner=piece_ref(board, runner), square=name, guard=piece_ref(board, guards[0])
                )
    return None


# --- 도우미 --------------------------------------------------------------------


def _balance(board: chess.Board) -> int:
    return sum(
        PIECE_VALUES[kind] * (len(board.pieces(kind, True)) - len(board.pieces(kind, False)))
        for kind in (chess.PAWN, *OFFICERS)
    )


def _rank(square: chess.Square, color: chess.Color) -> int:
    rank = chess.square_rank(square)
    return rank if color == chess.WHITE else 7 - rank


def _turn(board: chess.Board, color: chess.Color) -> chess.Board:
    view = board.copy(stack=False)
    if view.turn != color:
        view.turn, view.ep_square = color, None
    return view
