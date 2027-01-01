"""전술을 원인으로 잰다. 포크, 핀, 꿰뚫기(스큐어)만 다룬다.

전술의 이름은 "노린다"와 "얻는다"를 잇는 다리다. 그래서 정답은 이름이 아니라 네 칸으로 적는다.

- actor: 누가 노리나. 아직 두지 않은 전술이면 move를 두어야 이루어진다.
- prize: 무엇이 떨어지나
- hold: 상대가 왜 못 구하나. 함께 노려지는 기물(포크), 뒤에 선 기물(핀), 먼저 비켜야 하는 앞 기물(꿰뚫기)
- gain: 주고받은 뒤 몇 점을 얻나

모양만 전술인 것을 거르려고 셋을 모두 확인한다.
1. 사람이 둔 대국에서 나온 Lichess 퍼즐의 주제와, 여기서 판을 보고 찾은 모양이 같다.
2. hold를 비켜 세우면 우세의 큰 몫이 사라진다. 아직 두지 않은 전술은 그 수를 못 두게 해도 사라져야 한다.
3. 다른 엔진으로 다시 재도 같다.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from enum import StrEnum
from statistics import median

import chess

from evals_cause.edits import VALUE, is_calm
from evals_cause.engine import Engine
from evals_cause.measure import CORE_CP, CORE_SHARE, LIMIT_CP, MIN_LEAD_CP, STEADY_SHARE, Record, share_of

NODES = 200_000
MAX_AHEAD = 1  # 전술 전에 이미 기물이 많았으면 전술이 유리한 까닭의 전부가 아니다
MAX_EDITS, MIN_EDITS = 5, 2
SETTLE_PLIES = 6


class Kind(StrEnum):
    FORK = "fork"
    PIN = "pin"
    SKEWER = "skewer"


class Tactic(Record):
    kind: Kind
    leader: str
    move: str  # 전술을 이루는 수
    played: bool = False  # 이미 두었는가
    actor: str
    helpers: tuple[str, ...] = ()  # 핀에 묶인 기물을 함께 노리는 기물. 누가 노리는지 물으면 이쪽도 맞다
    prize: str
    hold: str
    gain: int  # 주고받은 뒤의 이득(점)
    won: int  # prize의 값
    lead_cp: int = 0
    effects: tuple[int, ...] = ()  # hold를 비켜 세울 때마다 줄어든 우세
    share: float = 0.0  # 그 가운데 값이 우세에서 차지하는 몫
    steady: float = 0.0
    barred: float | None = None  # 그 수를 못 두게 했을 때 줄어든 몫
    without: str | None = None  # hold만 비켜 세운 판. 모양은 비슷하지만 전술이 없다

    @property
    def is_real(self) -> bool:
        told = len(self.effects) >= MIN_EDITS and self.share >= CORE_SHARE and self.steady >= 0.75
        return told and self.gain >= 1 and (self.barred is None or self.barred >= CORE_SHARE)


def find(before: chess.Board, line: Sequence[chess.Move], kind: Kind) -> Tactic | None:
    """before에서 line[0]을 두어 이루는 전술. 이긴 쪽이 prize를 실제로 잡는 수순이 line에 있어야 한다."""
    move, side = line[0], before.turn
    after = before.copy(stack=False)
    after.push(move)
    if move.promotion or after.is_checkmate() or _ahead(before, side) > MAX_AHEAD:
        return None
    taken = _taken(before, line)
    shapes = {Kind.FORK: _forks, Kind.PIN: _pins, Kind.SKEWER: _skewers}[kind](after, move.to_square)
    for actor, prize, hold in shapes:
        if prize not in taken:
            continue
        helpers = tuple(
            chess.square_name(s) for s in after.attackers(side, prize) if s != actor and s == move.to_square
        )
        return Tactic(
            kind=kind,
            leader="white" if side else "black",
            move=move.uci(),
            actor=chess.square_name(actor),
            helpers=helpers,
            prize=chess.square_name(prize),
            hold=chess.square_name(hold),
            gain=_gain(before, line),
            won=_value(after, prize),
        )
    return None


def _forks(after: chess.Board, actor: chess.Square) -> Iterator[tuple[int, int, int]]:
    side = after.color_at(actor)
    worth = _value(after, actor)
    prey = [
        s
        for s in after.attacks(actor) & after.occupied_co[not side]
        if after.piece_type_at(s) == chess.KING or _value(after, s) > worth or not after.attackers(not side, s)
    ]
    if len(prey) != 2:  # 셋 넘게 노리면 무엇이 떨어질지 한 문장으로 적기 어렵다
        return
    for prize, hold in (prey, prey[::-1]):
        if after.piece_type_at(prize) != chess.KING:
            yield actor, prize, hold


def _rays(board: chess.Board, side: chess.Color) -> Iterator[tuple[int, int, int]]:
    """side의 룩, 비숍, 퀸과 그 줄에 차례로 선 상대 기물 둘."""
    for actor in chess.SquareSet(board.occupied_co[side] & (board.rooks | board.bishops | board.queens)):
        for front in board.attacks(actor) & board.occupied_co[not side]:
            beyond = board.copy(stack=False)
            beyond.remove_piece_at(front)
            line = chess.SquareSet.ray(actor, front) & beyond.attacks(actor) & board.occupied_co[not side]
            for back in line - board.attacks(actor):
                yield actor, front, back


def _pins(after: chess.Board, moved: chess.Square) -> Iterator[tuple[int, int, int]]:
    for actor, front, back in _rays(after, not after.turn):
        if _value(after, back) > _value(after, front) or after.piece_type_at(back) == chess.KING:
            if moved == actor or moved in after.attackers(not after.turn, front):
                yield actor, front, back


def _skewers(after: chess.Board, moved: chess.Square) -> Iterator[tuple[int, int, int]]:
    for actor, front, back in _rays(after, not after.turn):
        dearer = after.piece_type_at(front) == chess.KING or _value(after, front) >= _value(after, back)
        if actor == moved and dearer and after.piece_type_at(back) != chess.KING:
            yield actor, back, front


def _taken(before: chess.Board, line: Sequence[chess.Move]) -> set[chess.Square]:
    """이긴 쪽이 전술을 건 다음 잡은 기물이, 전술을 건 그때 서 있던 칸."""
    view, side = before.copy(stack=False), before.turn
    view.push(line[0])
    home = {s: s for s in chess.SquareSet(view.occupied_co[not side])}
    found = set()
    for move in line[1:]:
        if view.turn == side and move.to_square in home and view.is_capture(move):
            found.add(home[move.to_square])
        start = home.pop(move.from_square, None)
        home.pop(move.to_square, None)
        if start is not None:
            home[move.to_square] = start
        view.push(move)
    # 달아나다 잡힌 기물은 그 자리에서 떨어진 것이 아니다
    return {s for s in found if any(m.to_square == s for m in line[1:])}


def _gain(before: chess.Board, line: Sequence[chess.Move]) -> int:
    view, side = before.copy(stack=False), before.turn
    start = _ahead(view, side)
    for move in line:
        view.push(move)
    return _ahead(view, side) - start


def settle(engine: Engine, before: chess.Board, line: Sequence[chess.Move]) -> list[chess.Move]:
    """마지막에 바로 되잡히는 것까지 세도록, 주고받기가 끝날 때까지 이어 둔다."""
    view = before.copy(stack=False)
    for move in line:
        view.push(move)
    full = list(line)
    for move in engine.best_line(view, NODES)[:SETTLE_PLIES]:
        if not (view.is_capture(move) or view.is_check()):
            break
        full.append(move)
        view.push(move)
    return full


def _ahead(board: chess.Board, side: chess.Color) -> int:
    return sum(
        VALUE[p.piece_type] * (1 if p.color == side else -1)
        for p in board.piece_map().values()
        if p.piece_type != chess.KING
    )


def _value(board: chess.Board, square: chess.Square) -> int:
    kind = board.piece_type_at(square)
    return VALUE[kind] if kind is not None and kind != chess.KING else 0


# --- 전술이 정말 까닭인가 ---------------------------------------------------------------


def standing(before: chess.Board, tactic: Tactic) -> chess.Board:
    """전술이 판에 놓인 모습."""
    after = before.copy(stack=False)
    after.push(chess.Move.from_uci(tactic.move))
    return after


def spared(after: chess.Board, tactic: Tactic) -> tuple[chess.Board, ...]:
    """hold를 가까운 다른 칸으로 비켜 세워 전술만 없앤 판들."""
    actor, prize, hold = (chess.parse_square(s) for s in (tactic.actor, tactic.prize, tactic.hold))
    piece = after.piece_at(hold)
    assert piece is not None
    found = []
    squares = sorted(chess.SquareSet(~after.occupied), key=lambda s: (chess.square_distance(s, hold), s))
    for square in squares:
        if piece.piece_type == chess.PAWN and chess.square_rank(square) in (0, 7):
            continue
        view = after.copy(stack=False)
        view.remove_piece_at(hold)
        view.set_piece_at(square, piece)
        view.castling_rights = view.clean_castling_rights()
        if view.is_attacked_by(not piece.color, square) or square in chess.SquareSet.ray(actor, prize):
            continue
        if view.is_attacked_by(piece.color, prize) and not after.is_attacked_by(piece.color, prize):
            continue  # 새로 prize를 지켜 주면 '비켜 세우기'가 아니라 '지켜 주기'가 된다
        if is_calm(after, view, [square], prize):
            found.append(view)
    return tuple(found[:MAX_EDITS])


def weigh(engine: Engine, before: chess.Board, tactic: Tactic, *, played: bool) -> Tactic | None:
    """엔진으로 확인한다. played면 전술을 이미 둔 판을, 아니면 두기 전의 판을 문항으로 쓴다."""
    after = standing(before, tactic)
    sign = 1 if tactic.leader == "white" else -1

    def lead(board: chess.Board, barred: chess.Move | None = None) -> int:
        return max(-LIMIT_CP, min(LIMIT_CP, sign * engine.white_cp(board, NODES, barred)))

    now = lead(after)
    if now < MIN_LEAD_CP:
        return None
    views = spared(after, tactic)
    effects = tuple(now - lead(view) for view in views)
    if len(effects) < MIN_EDITS:
        return None
    middle = median(effects)
    shares = [share_of(now, e) for e in effects]
    closest = min(range(len(effects)), key=lambda i: (abs(effects[i] - middle), i))
    barred = None
    if not played:
        first = lead(before)
        other = lead(before, chess.Move.from_uci(tactic.move))
        barred = round(share_of(first, first - other), 3) if first >= MIN_LEAD_CP else 0.0
    return tactic.model_copy(
        update={
            "played": played,
            "lead_cp": now,
            "effects": effects,
            "share": round(share_of(now, middle), 3) if middle >= CORE_CP else 0.0,
            "steady": sum(s >= STEADY_SHARE for s in shares) / len(shares),
            "barred": barred,
            "without": views[closest].fen() if played else None,
        }
    )
