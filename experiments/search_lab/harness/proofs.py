"""국면에서 무엇을 '증명할 수 있는지' 세어 정답 라벨을 만들고 검증한다. 전략은 이 파일을 보지 않는다.

라벨은 사람이 적은 의견이 아니라 두 가지로 확인되는 것만 담는다.
- 판에서 바로 셀 수 있는 것: 겹친 화력, 약한 폰, 구멍, 열린 줄, 막힌 캐슬링
- 깊은 Stockfish 수순에서 실제로 일어나는 것: 기물 이득, 승격, 메이트, 그 칸에 들어가는 수
약한 폰이나 구멍처럼 흔한 특징은 수순이 건드릴 때만 넣는다. 화력이 수비만큼 겹친 자리는 그 자체가 압박이라
수순이 건드리지 않아도 넣는다. 불리한 쪽이 둘 차례면 최선 수순은 위협을 피하므로, 그쪽이 한 수 쉬었을 때의
수순(threat)도 함께 본다.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import chess

from experiments.search_lab.harness.geometry import (
    VALUE,
    can_join,
    exchange,
    guards,
    moves_along,
    points,
    turned,
    xray,
)
from experiments.search_lab.harness.schema import ConsequenceKind

OFFICERS = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
HEAVY = (chess.ROOK, chess.QUEEN)
CENTER = chess.SquareSet(chess.square(f, r) for r in (3, 4) for f in range(2, 6))
TACTIC_PLIES = 12  # 유형 A의 결과가 나와야 하는 반수(6수)
QUIET_PLIES = 8  # 유형 B에서 기물 손익이 없어야 하는 반수(4수)
CASTLING_COST = 80  # 캐슬링이 최선보다 이만큼 나쁘면 캐슬링이 막힌 것과 같다고 본다
QUIET_EDGE = 120  # 유형 B로 볼 최소 우세(cp)
# 몇 수 안에 바뀌지 않는 약점. 이 가운데 하나가 있어야 positional_bind라고 할 수 있다
LASTING = frozenset(
    {
        "고립 폰",
        "겹폰",
        "뒤처진 폰",
        "상대 폰이 못 지키는 칸",
        "열린 줄로 들어가는 칸",
        "자기 폰에 갇힌 비숍",
        "통과 폰의 앞길",
    }
)
TRAP_PLIES = 16  # 유형 D에서 기물 손익이 없어야 하는 반수(8수)


@dataclass
class Proofs:
    """칸이나 결과마다 그렇게 볼 수 있는 까닭."""

    targets: dict[int, list[str]] = field(default_factory=dict)
    culprits: dict[int, list[str]] = field(default_factory=dict)
    consequences: dict[ConsequenceKind, str] = field(default_factory=dict)
    motifs: list[str] = field(default_factory=list)  # 유형 C를 이루는 압박 요소
    payoff_ply: int | None = None

    def aim(self, square: int, why: str) -> None:
        self.targets.setdefault(square, []).append(why)

    def blame(self, square: int, why: str) -> None:
        self.culprits.setdefault(square, []).append(why)


# --- 수순 따라가기 -------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    """수순의 한 수. origin은 움직인 기물이, home은 잡힌 기물이 지금 판에서 선 칸이다."""

    ply: int
    move: chess.Move
    mover: chess.Color
    origin: chess.Square
    captured: chess.PieceType | None
    home: chess.Square | None
    before: chess.Board
    after: chess.Board


def walk(board: chess.Board, pv: Sequence[str]) -> list[Step]:
    view, where = board.copy(stack=False), {s: s for s in chess.SquareSet(board.occupied)}
    steps = []
    for ply, uci in enumerate(pv, 1):
        move = view.parse_uci(uci)
        before = view.copy(stack=False)
        spot = move.to_square
        if view.is_en_passant(move):
            spot += -8 if view.turn else 8
        captured = view.piece_type_at(spot) if view.is_capture(move) else None
        home = where.pop(spot, None) if captured is not None else None
        origin = where.pop(move.from_square)
        if view.is_castling(move):
            short = chess.square_file(move.to_square) == 6
            rook = chess.square(7 if short else 0, chess.square_rank(move.from_square))
            where[chess.square(5 if short else 3, chess.square_rank(rook))] = where.pop(rook)
        where[move.to_square] = origin
        mover = view.turn
        view.push(move)
        steps.append(Step(ply, move, mover, origin, captured, home, before, view.copy(stack=False)))
    return steps


def settled_lead(board: chess.Board, side: chess.Color) -> int:
    """side가 앞선 기물 점수. 상대가 당장 잡아서 버는 몫은 미리 뺀다."""
    lead = points(board, side) - points(board, not side)
    if board.turn == side or board.is_check():
        return lead
    victims = chess.SquareSet(board.occupied_co[side] & ~board.kings)
    return lead - max((exchange(board, s) for s in victims), default=0)


def payoff(board: chess.Board, steps: Sequence[Step], side: chess.Color, gain: int = 2) -> int | None:
    """side가 gain점 이상 벌고 수순 끝까지 되돌려주지 않는 첫 반수."""
    start = points(board, side) - points(board, not side)
    first = None
    for step in steps:
        if settled_lead(step.after, side) - start >= gain:
            first = first or step.ply
        else:
            first = None
    return first


def promotion(steps: Sequence[Step], side: chess.Color) -> int | None:
    return next((s.ply for s in steps if s.mover == side and s.move.promotion), None)


# --- 판에서 셀 수 있는 것 --------------------------------------------------------------


def advance(square: chess.Square, color: chess.Color) -> int:
    rank = chess.square_rank(square)
    return rank + 1 if color else 8 - rank


def fire(board: chess.Board, square: chess.Square, side: chess.Color) -> tuple[set[int], set[int]]:
    """square에 꽂힌 side의 화력(뒤에 겹친 기물 포함)과, 상대의 수비."""
    hits = set(guards(board, square, side).must)
    battery = {s for s in xray(board, square, side) if _behind_own(board, s, square, side)}
    return hits | battery, set(guards(board, square, not side).must)


def _behind_own(board: chess.Board, origin: int, square: int, side: chess.Color) -> bool:
    return all(
        board.color_at(s) == side and moves_along(board.piece_type_at(s), s, square)
        for s in chess.SquareSet.between(origin, square) & board.occupied
    )


def weak_pawns(board: chess.Board, owner: chess.Color) -> dict[int, str]:
    pawns = board.pieces(chess.PAWN, owner)
    files = [chess.square_file(p) for p in pawns]
    found: dict[int, str] = {}
    for pawn in pawns:
        file = chess.square_file(pawn)
        near = [p for p in pawns if abs(chess.square_file(p) - file) == 1]
        if not near:
            found[pawn] = "고립 폰"
        elif all(advance(p, owner) > advance(pawn, owner) for p in near):
            stop = pawn + (8 if owner else -8)
            if board.attackers(not owner, stop) & board.pieces(chess.PAWN, not owner):
                found[pawn] = "뒤처진 폰"
        if files.count(file) > 1 and pawn not in found:
            found[pawn] = "겹폰"
    return found


def passed_pawns(board: chess.Board, side: chess.Color) -> list[int]:
    enemy = board.pieces(chess.PAWN, not side)
    return [
        pawn
        for pawn in board.pieces(chess.PAWN, side)
        if not any(
            abs(chess.square_file(e) - chess.square_file(pawn)) <= 1
            and advance(e, side) > advance(pawn, side)
            for e in enemy
        )
    ]


def is_hole(board: chess.Board, square: chess.Square, side: chess.Color) -> bool:
    """side의 4~6번째 줄 칸 가운데 상대 폰이 앞으로도 공격할 수 없는 칸."""
    enemy = board.pieces(chess.PAWN, not side)
    return bool(enemy) and 4 <= advance(square, side) <= 6 and not any(
        abs(chess.square_file(p) - chess.square_file(square)) == 1
        and advance(p, side) > advance(square, side)
        for p in enemy
    )


def safe_moves(board: chess.Board, square: chess.Square) -> set[int]:
    """옮겨 가도 더 싼 기물에 잡히거나 공짜로 잡히지 않는 칸."""
    piece = board.piece_at(square)
    assert piece is not None
    value, safe = VALUE[piece.piece_type], set()
    for target in board.attacks(square) & ~board.occupied_co[piece.color] & board.pin(piece.color, square):
        victim = board.piece_type_at(target)
        after = board.copy(stack=False)
        after.remove_piece_at(square)
        after.set_piece_at(target, piece)
        hunters = [VALUE[after.piece_type_at(s) or chess.PAWN] for s in after.attackers(not piece.color, target)]
        guarded = bool(after.attackers(piece.color, target))
        if (victim and VALUE[victim] >= value) or not hunters or (guarded and min(hunters) >= value):
            safe.add(target)
    return safe


def active_power(board: chess.Board, side: chess.Color) -> int:
    """폰과 킹을 뺀 기물들이 적진, 넓은 중앙, 상대 기물, 상대 킹 옆을 안전하게 누르는 횟수."""
    king = board.king(not side)
    return sum(
        advance(target, side) >= 5
        or target in CENTER
        or (king is not None and chess.square_distance(king, target) <= 1)
        for kind in OFFICERS
        for piece in board.pieces(kind, side)
        for target in safe_moves(board, piece)
    )


def undeveloped(board: chess.Board, side: chess.Color) -> int:
    start = chess.Board()
    minors = start.pieces(chess.KNIGHT, side) | start.pieces(chess.BISHOP, side)
    return sum(board.piece_at(s) == start.piece_at(s) for s in minors)


def bad_bishops(board: chess.Board, owner: chess.Color) -> list[int]:
    """넓은 중앙의 자기 폰 둘 이상과 같은 색이고, 안전하게 갈 칸이 넷 이하인 비숍."""
    pawns = [p for p in board.pieces(chess.PAWN, owner) if 2 <= chess.square_file(p) <= 5]
    return [
        bishop
        for bishop in board.pieces(chess.BISHOP, owner)
        if sum(_shade(p) == _shade(bishop) and advance(p, owner) >= 3 for p in pawns) >= 2
        and len(safe_moves(board, bishop)) <= 4
    ]


def _shade(square: chess.Square) -> int:
    return (chess.square_file(square) + chess.square_rank(square)) % 2


def castling_stops(board: chess.Board, owner: chess.Color) -> dict[int, set[int]]:
    """아직 캐슬링할 권리가 있는 owner의 킹이 지나야 하는데 공격받는 칸과, 그 칸을 노리는 기물."""
    home, found = 0 if owner else 7, {}
    for allowed, files in (
        (board.has_kingside_castling_rights(owner), (5, 6)),
        (board.has_queenside_castling_rights(owner), (3, 2)),
    ):
        for file in files if allowed else ():
            square = chess.square(file, home)
            if hunters := set(board.attackers(not owner, square)):
                found[square] = hunters
    return found


def king_ring(board: chess.Board, owner: chess.Color) -> chess.SquareSet:
    king = board.king(owner)
    assert king is not None
    return chess.SquareSet(chess.BB_KING_ATTACKS[king])


def king_flights(board: chess.Board, owner: chess.Color) -> list[int]:
    """킹이 안전하게 갈 수 있는 칸."""
    king = board.king(owner)
    assert king is not None
    return [
        s
        for s in king_ring(board, owner) & ~board.occupied_co[owner]
        if s in guards(board, s, owner).must and king in guards(board, s, owner).must
    ]


def overloaded(board: chess.Board, side: chess.Color) -> dict[int, list[int]]:
    """side가 노리는 기물을 둘 이상 혼자서, 또는 빠지면 잃게 되도록 지키는 상대 기물."""
    duties: dict[int, list[int]] = {}
    for target in chess.SquareSet(board.occupied_co[not side] & ~board.kings):
        if not guards(board, target, side).must or exchange(turned(board, side), target) > 0:
            continue
        for guard in guards(board, target, not side).must:
            if board.piece_type_at(guard) == chess.KING:
                continue
            view = turned(board, side)
            view.remove_piece_at(guard)
            if exchange(view, target) > 0:
                duties.setdefault(guard, []).append(target)
    return {guard: held for guard, held in duties.items() if len(held) >= 2}


def pinned(board: chess.Board, side: chess.Color) -> dict[int, set[int]]:
    """side의 긴 기물이 킹이나 더 비싼 기물 앞에 묶은 상대 기물과, 묶은 기물."""
    found: dict[int, set[int]] = {}
    for kind in (chess.BISHOP, chess.ROOK, chess.QUEEN):
        for hunter in board.pieces(kind, side):
            for front in board.attacks(hunter) & board.occupied_co[not side]:
                if board.piece_type_at(front) == chess.KING:
                    continue
                view = board.copy(stack=False)
                view.remove_piece_at(front)
                opened = view.attacks(hunter) & ~board.attacks(hunter) & board.occupied_co[not side]
                for behind in opened:
                    ahead, back = board.piece_type_at(front), board.piece_type_at(behind)
                    assert ahead is not None and back is not None
                    if VALUE[back] > max(VALUE[ahead], VALUE[kind] if back != chess.KING else 0):
                        found.setdefault(front, set()).add(hunter)
    return found


def batteries(board: chess.Board, side: chess.Color) -> list[tuple[int, int, chess.SquareSet]]:
    """같은 줄에 겹쳐 선 side의 긴 기물 두 개와, 앞 기물이 그 줄로 내다보는 칸."""
    found = []
    sliders = [s for k in (chess.BISHOP, chess.ROOK, chess.QUEEN) for s in board.pieces(k, side)]
    for back in sliders:
        for front in sliders:
            if back == front or chess.SquareSet.between(back, front) & board.occupied:
                continue
            if not moves_along(board.piece_type_at(back), back, front) or not moves_along(
                board.piece_type_at(front), back, front
            ):
                continue
            line = chess.SquareSet(chess.SquareSet.ray(back, front)) & board.attacks(front)
            ahead = chess.SquareSet(s for s in line if chess.square_distance(back, s) > chess.square_distance(back, front))
            if ahead:
                found.append((back, front, ahead))
    return found


# --- 라벨 만들기 ---------------------------------------------------------------------


@dataclass(frozen=True)
class Lines:
    """깊은 Stockfish가 낸 것. 수순은 모두 UCI다."""

    main: Sequence[str]
    cp: int = 0  # 백이 볼 때의 점수
    mate_in: int | None = None
    others: Sequence[Sequence[str]] = ()  # 최선과 비슷하게 좋은 다른 갈래
    threat: Sequence[str] = ()  # 불리한 쪽이 한 수 쉬었을 때 유리한 쪽의 최선
    castling_cost: int | None = None  # 불리한 쪽이 지금 캐슬링하면 최선보다 더 나빠지는 정도(cp)


def prove(board: chess.Board, side: chess.Color, lines: Lines, *, horizon: int) -> Proofs:
    """side의 우세를 설명할 수 있는 타깃, 범인 기물, 결과를 모두 모은다."""
    found = Proofs()
    steps = walk(board, lines.main)
    mating = lines.mate_in is not None and (lines.mate_in > 0) == side
    landing = min(
        (p for p in (payoff(board, steps, side), promotion(steps, side)) if p is not None and p <= horizon),
        default=None,
    )
    found.payoff_ply = landing
    if mating:
        _prove_mate(board, side, steps, found)
    elif landing is not None:
        _prove_gain(board, side, steps[:landing], found)
        found.consequences["material_or_promotion"] = f"{(landing + 1) // 2}수째에 2점 이상 벌거나 승격함"
    near = steps[:horizon]
    for line in lines.others:
        near += walk(board, line)[:horizon]
    near += walk(turned(board, side), lines.threat)[:horizon]
    moves = [s for s in near if s.mover == side]
    _prove_king(board, side, moves, found, mating=mating, castling_cost=lines.castling_cost)
    # 전술로 끝나는 국면에서 사소한 정적 약점은 까닭이 아니다
    static = not mating and landing is None
    _prove_pressure(board, side, moves, found, static=static)
    if static:
        _prove_activity(board, side, found)
        late = min((p for p in (payoff(board, steps, side), promotion(steps, side)) if p is not None), default=None)
        if late is not None:
            found.consequences["material_or_promotion"] = f"수순을 {(late + 1) // 2}수까지 이으면 2점 이상 벌거나 승격함"
    ahead = lines.cp if side else -lines.cp
    lasting = LASTING & {why for reasons in found.targets.values() for why in reasons}
    if not mating and ahead >= QUIET_EDGE and lasting and (landing is None or landing > QUIET_PLIES):
        found.consequences["positional_bind"] = (
            f"{QUIET_PLIES // 2}수 안에 기물 손익이 없는데 {ahead / 100:.1f}폰 우세({', '.join(sorted(lasting))})"
        )
    return found


def _prove_mate(board: chess.Board, side: chess.Color, steps: Sequence[Step], found: Proofs) -> None:
    king = board.king(not side)
    assert king is not None
    found.consequences["mate_net"] = f"{(len(steps) + 1) // 2}수 메이트"
    found.consequences["escape_denied"] = "메이트가 될 때 킹이 갈 칸이 없음"
    found.aim(king, "메이트를 당하는 킹")
    for step in steps:
        if step.mover == side:
            found.blame(step.origin, "메이트 수순에서 움직임")
            if step.after.is_check() or step.captured is not None:
                found.aim(step.move.to_square, "메이트 수순에서 들어가는 칸")
    if steps and steps[-1].after.is_checkmate():
        last = steps[-1].after
        end = last.king(not side)
        assert end is not None
        found.aim(end, "메이트가 되는 자리")
        homes = {s.move.to_square: s.origin for s in steps if s.mover == side}
        ring = chess.SquareSet(chess.BB_KING_ATTACKS[end]) | chess.SquareSet([end])
        for kind in (*OFFICERS, chess.PAWN):
            for piece in last.pieces(kind, side):
                if last.attacks(piece) & ring:
                    home = homes.get(piece, piece)
                    if board.color_at(home) == side:
                        found.blame(home, "메이트가 될 때 킹 둘레를 막음")


def _prove_gain(board: chess.Board, side: chess.Color, steps: Sequence[Step], found: Proofs) -> None:
    for step in steps:
        if step.mover != side:
            continue
        found.blame(step.origin, "이득을 보는 수순에서 움직임")
        if step.captured is not None:
            found.aim(step.move.to_square, "이득을 보는 수순에서 잡는 칸")
            if step.home is not None and board.color_at(step.home) == (not side):
                found.aim(step.home, "이득을 보는 수순에서 잃는 기물")
        elif step.move.promotion:
            found.aim(step.move.to_square, "승격하는 칸")
        victims = _threatened(step.after, step.move.to_square, side)
        if step.after.is_check():
            king = step.after.king(not side)
            assert king is not None
            victims = victims | {king}
        if len(victims) >= 2 or (victims and step.captured is None):
            found.aim(step.move.to_square, "여러 기물을 함께 노리는 칸" if len(victims) >= 2 else "위협을 거는 칸")
            for victim in victims:
                if board.piece_at(victim) == step.after.piece_at(victim):
                    found.aim(victim, "수순에서 위협받는 기물")


def _threatened(board: chess.Board, square: chess.Square, side: chess.Color) -> set[int]:
    """square의 기물이 노리는 상대 기물 가운데, 더 비싸거나 지키는 기물이 없는 것."""
    mine = VALUE[board.piece_type_at(square) or chess.PAWN]
    return {
        s
        for s in board.attacks(square) & board.occupied_co[not side] & ~board.kings
        if VALUE[board.piece_type_at(s) or chess.PAWN] > mine or not guards(board, s, not side).must
        if board.piece_type_at(s) != chess.PAWN
    }


def _prove_pressure(
    board: chess.Board, side: chess.Color, mine: Sequence[Step], found: Proofs, *, static: bool
) -> None:
    enemy = not side
    landed = {s.move.to_square for s in mine}
    used = landed | {s.home for s in mine if s.home is not None}
    # 수순의 한 수가 새로 노리게 된 기물도 건드린 것으로 본다
    pressed = {
        t
        for s in mine
        if s.ply <= QUIET_PLIES
        for t in s.after.attacks(s.move.to_square) & ~s.before.attacks(s.move.from_square)
        if s.after.piece_at(t) == board.piece_at(t)
    }
    weak, pins = weak_pawns(board, enemy), pinned(board, side)
    for target in chess.SquareSet(board.occupied_co[enemy] & ~board.kings):
        hits, holds = fire(board, target, side)
        touched, name = target in used, chess.square_name(target)
        if len(hits) >= 2 and len(hits) >= len(holds):
            found.aim(target, f"공격 {len(hits)}개, 수비 {len(holds)}개")
            if touched:
                found.aim(target, "수순이 치는 자리")
                found.consequences.setdefault(
                    "breach_forecast", f"{name}에 공격 {len(hits)}개, 수비 {len(holds)}개이고 수순이 그 자리를 친다"
                )
        if static and target in weak and (hits or touched) and (touched or target in pressed) and len(hits) >= len(holds) - 1:
            found.aim(target, weak[target])
        if target in pins:
            found.motifs.append("핀")
            if touched or target in pressed or hits:
                found.aim(target, "묶인 기물")
                for hunter in pins[target]:
                    found.blame(hunter, f"{name}을(를) 묶음")
    for square in chess.SQUARES if static else ():
        owner = board.color_at(square)
        if owner == enemy or not is_hole(board, square, side):
            continue
        officers = [s for s in guards(board, square, side).must if board.piece_type_at(s) in OFFICERS]
        seated = owner == side and board.piece_type_at(square) in (chess.KNIGHT, chess.BISHOP)
        hits, holds = fire(board, square, side)
        if (seated and hits and len(hits) >= len(holds)) or (
            owner is None and officers and len(hits) >= len(holds) and square in landed
        ):
            found.aim(square, "상대 폰이 못 지키는 칸")
            if seated:
                found.blame(square, "쫓겨나지 않는 자리에 선 기물")
    if static:
        _prove_files(board, side, landed, found)
    for pawn in passed_pawns(board, side):
        ready = static and advance(pawn, side) >= 5 and bool(board.attackers(side, pawn))
        if ready or any(s.origin == pawn for s in mine):
            found.blame(pawn, "통과 폰")
            found.aim(pawn + (8 if side else -8), "통과 폰의 앞길")
            found.aim(chess.square(chess.square_file(pawn), 7 if side else 0), "통과 폰의 승격 칸")
    for bishop in bad_bishops(board, enemy) if static else ():
        found.aim(bishop, "자기 폰에 갇힌 비숍")
        found.blame(bishop, "불리한 쪽의 나쁜 비숍")
    for target in found.targets:
        for hunter in fire(board, target, side)[0]:
            if board.piece_type_at(hunter) != chess.KING:
                found.blame(hunter, f"{chess.square_name(target)}을(를) 겨눔")
    for target in found.targets:
        for guard in guards(board, target, enemy).must:
            for hunter in guards(board, guard, side).must:
                if board.piece_type_at(hunter) in OFFICERS and board.piece_type_at(guard) in OFFICERS:
                    found.blame(hunter, f"{chess.square_name(target)}을(를) 지키는 기물을 겨눔")
    for step in mine:
        aimed = step.after.attacks(step.move.to_square) | chess.SquareSet([step.move.to_square])
        if (
            step.ply <= QUIET_PLIES
            and board.piece_type_at(step.origin) != chess.KING
            and any(t in aimed for t in found.targets)
        ):
            found.blame(step.origin, "수순에서 타깃으로 향함")
    for back, front, ahead in batteries(board, side):
        if any(t in found.targets for t in ahead):
            found.motifs.append("배터리")
            found.blame(back, "배터리의 뒤 기물")
            found.blame(front, "배터리의 앞 기물")
    if overloaded(board, side):
        found.motifs.append("수비 과부하")


def _prove_files(board: chess.Board, side: chess.Color, landed: set[int], found: Proofs) -> None:
    """폰이 없거나 자기 폰만 없는 파일의 룩·퀸이 안전하게 들어갈 수 있는 7~8번째 줄."""
    own = board.pieces(chess.PAWN, side)
    for kind in HEAVY:
        for rook in board.pieces(kind, side):
            file = chess.SquareSet(chess.BB_FILES[chess.square_file(rook)])
            if file & own:
                continue
            for entry in board.attacks(rook) & file:
                if advance(entry, side) < 6:
                    continue
                hits, holds = fire(board, entry, side)
                if entry in landed or (not file & board.pawns and len(hits) >= len(holds)):
                    found.aim(entry, "열린 줄로 들어가는 칸")
                    found.blame(rook, "열린 줄을 차지함")


def _prove_king(
    board: chess.Board,
    side: chess.Color,
    mine: Sequence[Step],
    found: Proofs,
    *,
    mating: bool,
    castling_cost: int | None,
) -> None:
    enemy = not side
    king = board.king(enemy)
    assert king is not None
    ring = king_ring(board, enemy)
    zone = ring | chess.SquareSet([king])
    hunters = {
        piece
        for kind in OFFICERS
        for piece in board.pieces(kind, side)
        if board.attacks(piece) & zone & board.pin(side, piece)
    }
    stops = castling_stops(board, enemy)
    if stops or (castling_cost is not None and castling_cost >= CASTLING_COST):
        found.motifs.append("캐슬링 차단")
        why = "캐슬링하면 더 나빠짐" if not stops else "킹이 지나야 하는 칸이 공격받음"
        found.consequences["escape_denied"] = f"{why}: {', '.join(map(chess.square_name, stops)) or f'{castling_cost}cp'}"
        found.aim(king, "캐슬링하지 못하는 킹")
        for square, by in stops.items():
            found.aim(square, "캐슬링할 때 지나야 하는데 공격받는 칸")
            for hunter in by:
                if board.piece_type_at(hunter) != chess.KING:
                    found.blame(hunter, "캐슬링을 막음")
    checks = [s for s in mine if s.after.is_check()]
    stormed = [s for s in mine if s.move.to_square in ring]
    if len(hunters) >= 2 and (checks or stormed or mating):
        found.aim(king, f"킹 둘레를 {len(hunters)}개가 겨눔")
        found.motifs.append("킹 공격")
        for hunter in hunters:
            found.blame(hunter, "킹 둘레를 겨눔")
        for square in ring:
            hits, holds = fire(board, square, side)
            others = {h for h in holds if h != king}
            if len(hits) >= 2 and len(hits) > len(others) and any(s.move.to_square == square for s in stormed):
                found.aim(square, "킹 옆에서 수비가 모자란 칸")
                found.consequences.setdefault("breach_forecast", f"킹 옆 {chess.square_name(square)}이 뚫림")
        if not king_flights(board, enemy) and (checks or mating):
            found.consequences.setdefault("escape_denied", "킹이 안전하게 갈 칸이 없음")
    lost = {s.home for s in mine if s.home is not None}
    for kind in OFFICERS:
        for piece in board.pieces(kind, enemy) & chess.SquareSet(lost):
            hunted = guards(board, piece, side).must or any(
                can_join(board, h, piece) for k in (*OFFICERS, chess.PAWN) for h in board.pieces(k, side)
            )
            if hunted and not safe_moves(board, piece):
                found.aim(piece, "빠져나갈 칸이 없는 기물")
                found.consequences.setdefault("escape_denied", f"{chess.square_name(piece)}의 기물이 갈 곳이 없음")


def _prove_activity(board: chess.Board, side: chess.Color, found: Proofs) -> None:
    mine, theirs = active_power(board, side), active_power(board, not side)
    late = undeveloped(board, not side) - undeveloped(board, side)
    if (mine - theirs >= 6 and mine >= 1.4 * theirs) or late >= 2:
        found.consequences["active_power_gap"] = f"앞에서 누르는 횟수 {mine} 대 {theirs}, 전개 차이 {late}"


def static_edges(board: chess.Board, side: chess.Color) -> list[str]:
    """수순을 보지 않아도 side의 우세를 설명할 만한 것. 함정 국면에는 하나도 없어야 한다."""
    enemy, found = not side, []
    lead = points(board, side) - points(board, enemy)
    if lead > 0:
        found.append(f"기물 {lead}점 우위")
    for title, mine, theirs in (
        ("통과 폰", len(passed_pawns(board, side)), len(passed_pawns(board, enemy))),
        ("상대의 약한 폰", len(weak_pawns(board, enemy)), len(weak_pawns(board, side)) + 1),
        ("상대의 나쁜 비숍", len(bad_bishops(board, enemy)), len(bad_bishops(board, side))),
        ("캐슬링 차단", len(castling_stops(board, enemy)), len(castling_stops(board, side))),
        ("상대의 늦은 전개", undeveloped(board, enemy), undeveloped(board, side) + 1),
        ("상대의 묶인 기물", len(pinned(board, side)), len(pinned(board, enemy))),
        ("열린 줄의 룩과 퀸", _on_open_files(board, side), _on_open_files(board, enemy) + 1),
        ("가운데 남은 상대 킹", _stranded(board, enemy), _stranded(board, side)),
        ("비숍 쌍", len(board.pieces(chess.BISHOP, side)) // 2, len(board.pieces(chess.BISHOP, enemy)) // 2),
        ("중앙 폰", _central_pawns(board, side), _central_pawns(board, enemy) + 1),
        ("상대 진영에 들어간 폰", _far_pawns(board, side), _far_pawns(board, enemy) + 1),
    ):
        if mine > theirs:
            found.append(f"{title} {mine} 대 {theirs}")
    mine, theirs = active_power(board, side), active_power(board, enemy)
    if mine - theirs >= 6 and mine >= 1.4 * theirs:
        found.append(f"기물 활동 {mine} 대 {theirs}")
    for target in chess.SquareSet(board.occupied_co[enemy] & ~board.kings):
        if (gain := exchange(turned(board, side), target)) >= 1:
            found.append(f"{chess.square_name(target)} 기물이 걸려 {gain}점")
    ours, yours = _ring_hunters(board, side), _ring_hunters(board, enemy)
    if ours >= 3 and ours > yours:
        found.append(f"킹 둘레를 겨누는 기물 {ours} 대 {yours}")
    return found


def _on_open_files(board: chess.Board, side: chess.Color) -> int:
    pieces = [s for kind in HEAVY for s in board.pieces(kind, side)]
    return sum(not board.pawns & chess.BB_FILES[chess.square_file(s)] for s in pieces)


def _central_pawns(board: chess.Board, side: chess.Color) -> int:
    return len(board.pieces(chess.PAWN, side) & chess.BB_CENTER)


def _far_pawns(board: chess.Board, side: chess.Color) -> int:
    return sum(advance(p, side) >= 4 for p in board.pieces(chess.PAWN, side))


def _stranded(board: chess.Board, owner: chess.Color) -> int:
    """캐슬링할 권리를 잃고 c~f 파일에 남은 킹. 퀸이 없으면 위험하지 않으므로 세지 않는다."""
    king = board.king(owner)
    assert king is not None
    central = 2 <= chess.square_file(king) <= 5
    return int(central and not board.has_castling_rights(owner) and bool(board.pieces(chess.QUEEN, not owner)))


def _ring_hunters(board: chess.Board, side: chess.Color) -> int:
    ring = king_ring(board, not side)
    return sum(bool(board.attacks(p) & ring) for kind in OFFICERS for p in board.pieces(kind, side))


def ranked(marks: dict[int, list[str]], limit: int) -> list[str]:
    """까닭이 많은 칸부터 limit개."""
    order: Iterable[int] = sorted(marks, key=lambda s: (-len(set(marks[s])), s))
    return [chess.square_name(s) for s in list(order)[:limit]]
