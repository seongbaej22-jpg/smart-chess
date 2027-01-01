"""기물을 바로 잃지 않는 실수의 정답: 상대가 둘 수 하나가 자리를 어떻게 바꾸는지.

자리의 아이디어는 "무엇을 잡는다"로 확인할 수 없어서, 둘로 나눠 잰다.

- **정말 그 수 때문인가**는 엔진이 답한다. 내 수 뒤에 상대가 그 수 하나만 못 둔다고 치고 다시 잰다. 손해가 대부분 사라질
  때만 아이디어로 본다. 어느 수를 막아도 손해가 남는 판은 까닭이 하나가 아니므로 쓰지 않는다.
- **그 수가 무엇을 하는가**는 판에서 센다. 핀, 새로 위험해진 기물, 갈 곳을 잃은 기물처럼 참인지 거짓인지가 분명한 것만 적는다.

그래서 여기 적힌 일(Effect)은 모두 참이지만, 그중 어느 것이 더 중요한지는 재지 못한다.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from enum import StrEnum

import chess
from pydantic import BaseModel, ConfigDict

from evals_cause.edits import VALUE, is_loose
from evals_cause.engine import Engine
from evals_cause.measure import winning
from evals_cause.review.contract import Mistake
from evals_cause.review.facts import CLOSE, FAIR, NONE, Fate, Judge, Way, harvest, passed
from evals_cause.truth import lines

NODES = 300_000
DROP = 100  # 기물을 잃지 않는 실수는 작으므로 facts.py보다 낮게 잡는다
BIG = 250  # 이보다 크게 나빠졌으면 수순에 드러나지 않아도 기물이 걸린 판으로 본다
LEVEL = 300  # 이보다 기운 판은 쓰지 않는다
SOLE = 0.6  # 그 수를 못 두게 하면 손해의 이만큼은 사라져야 한다
OLD = 0.5  # 상대 수가 없었어도 이만큼 아팠으면 그 수의 아이디어가 아니다
TAMED = 0.5  # 좋은 수 뒤에 그 수를 둬도 손해의 이만큼은 덜 아파야 대응한 것이다
SEEN = 8
AHEAD = 4  # 폰 구조가 바뀌는 것을 이 수까지 따라간다
CHOICES = 8


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Does(StrEnum):
    """그 수가 내 쪽에 하는 일."""

    CHASE = "기물을 쫓음"  # 새로 위험해진 기물
    PIN = "기물을 묶음"
    CRAMP = "기물의 갈 곳을 없앰"
    STOP = "내가 두려던 수를 막음"
    FILE = "열린 줄을 차지함"
    OPEN = "줄을 엶"
    KING = "킹을 겨눔"
    STAY = "캐슬링을 막음"
    PAWN = "폰 구조를 망가뜨림"
    PASS = "통과한 폰을 만들거나 밂"
    POST = "폰으로 쫓을 수 없는 자리를 차지함"


class Effect(_Frozen):
    does: Does
    squares: tuple[str, ...]  # 당하는 기물이나 칸. OPEN은 길이 열린 기물, FILE, PASS, POST는 그 기물이 선 칸


class Plan(_Frozen):
    move: str  # 상대가 둘 수
    line: tuple[str, ...]
    sole: float  # 이 수를 못 두게 하면 사라지는 손해의 몫
    effects: tuple[Effect, ...]


class Answer(_Frozen):
    move: str
    line: tuple[str, ...]
    ways: tuple[Way, ...]
    effects: tuple[Effect, ...]  # 내 수가 상대 쪽에 하는 일


class Quiet(_Frozen):
    mistake: Mistake
    best_cp: int
    mine_cp: int
    fate: Fate  # OWN이면 상대 수에는 아이디어가 없었고, plan은 내 수가 허락한 것이다
    plan: Plan
    replies: tuple[Answer, ...]
    fair: tuple[str, ...] = ()

    @property
    def has_idea(self) -> bool:
        return self.fate is not Fate.OWN


class Pass(StrEnum):
    """문항으로 쓰지 않은 까닭."""

    SMALL = "실수가 아니거나 이미 기운 판"
    MATERIAL = "기물이 오감"
    MANY = "까닭이 한 수로 모이지 않음"
    OLD = "전부터 있던 아이디어"
    UNASKED = "상대의 아이디어가 아님"
    VAGUE = "아이디어가 있는지 뚜렷하지 않음"
    PLAIN = "그 수가 하는 일을 판에서 찾지 못함"
    LOOSE = "좋은 수가 어떻게 대응하는지 뚜렷하지 않음"


def study_quiet(engine: Engine, mistake: Mistake, nodes: int = NODES, ideas_only: bool = False) -> Quiet | Pass:
    """ideas_only면 상대에게 아이디어가 없어 보이는 판을 싸게 거른다. 아이디어가 있는 판은 드물다."""
    before = chess.Board(mistake.fen)
    now = before.copy(stack=False)
    now.push_uci(mistake.theirs)
    later = now.copy(stack=False)
    later.push_uci(mistake.mine)
    me = now.turn
    if now.is_check() or later.is_check() or later.is_game_over():
        return Pass.SMALL
    for share, slack in ((15, 0.4), (5, 0.6)):  # 쓰지 못할 판은 싸게 거른다. 얕게 볼수록 느슨하게
        if reason := _glance(engine, mistake, nodes // share, slack, ideas_only):
            return reason
    judge = Judge(engine, nodes)
    choices = engine.choices(now, nodes * 2, CHOICES)
    best, line = choices[0][1], choices[0][2]
    mine = judge.cp(later, me)
    if best - mine < DROP or abs(best) > LEVEL:
        return Pass.SMALL
    punish = _longer(judge, later, judge.line(later))
    if best - mine > BIG or harvest(later, punish) is not None or harvest(now, line) is not None:
        return Pass.MATERIAL
    lost = winning(best) - winning(mine)
    move = punish[0]
    spared = engine.white_cp(later, nodes, barred=move)
    sole = 1 - (winning(best) - winning(spared if me else -spared)) / lost
    if sole < SOLE:
        return Pass.MANY
    idle = passed(now)
    hurts = _hurts(judge, idle, move, me, best)
    if hurts >= SOLE * lost:
        if _hurts(judge, before, move, me, best) >= OLD * hurts:
            return Pass.OLD
        worse = winning(judge.cp(idle, me)) - winning(mine)
        fate = Fate.HELPED if worse >= SOLE * lost else Fate.LEFT
    elif best - judge.cp(idle, me) < NONE:
        fate = Fate.OWN
    else:
        return Pass.VAGUE
    scene = later if fate is Fate.OWN else idle
    effects = effects_of(scene, move, judge.line(scene, move), line[0])
    if fate is not Fate.OWN:  # 내 수를 둔 뒤에도 그대로인 일만 남긴다
        kept = {e.does for e in effects_of(later, move, punish, line[0])}
        effects = tuple(e for e in effects if e.does in kept)
    if not effects:
        return Pass.PLAIN
    plan = Plan(move=move.uci(), line=tuple(m.uci() for m in punish[:6]), sole=round(sole, 2), effects=effects)
    good = [(m, l) for m, cp, l in choices if best - cp <= CLOSE and m.uci() != mistake.mine]
    replies = [_answer(judge, now, m, l, plan, best, lost) for m, l in good]
    plain = [r.move for r in replies if fate is not Fate.OWN and not r.ways]  # 좋은 수지만 어떻게 대응하는지 못 댄다
    replies = [r for r in replies if r.move not in plain]
    if not replies:
        return Pass.LOOSE
    return Quiet(
        mistake=mistake,
        best_cp=best,
        mine_cp=mine,
        fate=fate,
        plan=plan,
        replies=tuple(replies),
        fair=(*plain, *(m.uci() for m, cp, _ in choices if CLOSE < best - cp <= FAIR and m.uci() != mistake.mine)),
    )


def _longer(judge: Judge, board: chess.Board, line: list[chess.Move]) -> list[chess.Move]:
    """엔진이 짧게 끊은 수순을 이어 붙인다. 짧으면 기물이 오가는 중간에 끝난 것을 알아채지 못한다."""
    while len(line) < SEEN:
        view = board.copy(stack=False)
        for move in line:
            view.push(move)
        if view.is_game_over():
            break
        line = [*line, *judge.line(view)]
    return line


def _glance(engine: Engine, mistake: Mistake, nodes: int, slack: float, ideas_only: bool) -> Pass | None:
    """제대로 재지 않아도 쓰지 못할 것이 뻔한 까닭."""
    judge, before = Judge(engine, nodes), chess.Board(mistake.fen)
    now = before.copy(stack=False)
    now.push_uci(mistake.theirs)
    later, me = now.copy(stack=False), now.turn
    later.push_uci(mistake.mine)
    best, mine = judge.cp(now, me), judge.cp(later, me)
    if best - mine < DROP / 2:
        return Pass.SMALL
    line = judge.line(later)
    if harvest(later, line) is not None:
        return Pass.MATERIAL
    lost, spared = winning(best) - winning(mine), engine.white_cp(later, nodes, barred=line[0])
    if 1 - (winning(best) - winning(spared if me else -spared)) / max(lost, 0.01) < slack * SOLE:
        return Pass.MANY
    hurts = _hurts(judge, passed(now), line[0], me, best) if ideas_only else lost
    if hurts < slack * SOLE * lost or ideas_only and _hurts(judge, before, line[0], me, best) > hurts:
        return Pass.UNASKED
    return None


def _hurts(judge: Judge, board: chess.Board, move: chess.Move, me: chess.Color, best: int) -> float:
    """board에서 상대가 그 수를 두면 내가 잃는 것(이길 가망). 둘 수 없으면 0."""
    if move not in board.legal_moves:
        return 0.0
    return winning(best) - winning(judge.after(board, move, me))


def _answer(
    judge: Judge, now: chess.Board, move: chess.Move, line: Sequence[chess.Move], plan: Plan, best: int, lost: float
) -> Answer:
    me, after = now.turn, now.copy(stack=False)
    after.push(move)
    theirs = chess.Move.from_uci(plan.move)
    targets = {chess.parse_square(s) for e in plan.effects for s in e.squares}
    ways = []
    if after.is_check():
        ways.append(Way.FORCE)
    if theirs not in after.legal_moves and not after.is_check():
        ways.append(Way.BLOCK)  # 그 수를 아예 둘 수 없다
    elif theirs in after.legal_moves and _hurts(judge, after, theirs, me, best) <= TAMED * lost:
        if move.from_square in targets or now.is_castling(move) and _touches_king(plan):
            ways.append(Way.MOVE)
        prey = {chess.parse_square(s) for e in plan.effects if e.does in (Does.CHASE, Does.PIN) for s in e.squares[:1]}
        if any(len(after.attackers(me, s)) > len(now.attackers(me, s)) for s in (theirs.to_square, *prey - {move.from_square})):
            ways.append(Way.BLOCK)  # 그 수가 갈 칸이나 당할 기물을 지킨다
    if now.is_capture(move):
        ways.append(Way.TAKE)
    mine = effects_of(now, move, line, None)
    if any(e.does in (Does.CHASE, Does.PIN, Does.KING) for e in mine):
        ways.append(Way.COUNTER)
    return Answer(move=move.uci(), line=tuple(m.uci() for m in line[:6]), ways=tuple(ways), effects=mine)


def _touches_king(plan: Plan) -> bool:
    return any(e.does in (Does.KING, Does.STAY) for e in plan.effects)


# --- 그 수가 하는 일 ---------------------------------------------------------------


def effects_of(
    board: chess.Board, move: chess.Move, line: Sequence[chess.Move], wish: chess.Move | None
) -> tuple[Effect, ...]:
    """board에서 move를 두면 상대편(당하는 쪽)에 새로 생기는 일. wish는 당하는 쪽이 두고 싶던 수."""
    after = board.copy(stack=False)
    after.push(move)
    found = [*_open(board, after, move), *_pawns(board, line)]
    if len(line) < 2 or line[1].to_square != move.to_square:  # 바로 잡히는 기물이 그 칸에서 하는 일은 남지 않는다
        found += [
            *_chase(board, after),
            *_pin(board, after),
            *_cramp(board, after),
            *_stop(board, after, wish),
            *_king(board, after),
            *_file(board, after, move),
            *_march(board, after, move),
            *_post(after, move),
        ]
    order = list(Does)
    found.sort(key=lambda pair: order.index(pair[0]))
    return tuple(Effect(does=does, squares=tuple(map(chess.square_name, squares))) for does, squares in found)


_Found = Iterator[tuple[Does, Sequence[chess.Square]]]


def _victims(board: chess.Board, after: chess.Board) -> Iterable[chess.Square]:
    """자리를 지킨, 당하는 쪽의 기물."""
    return chess.SquareSet(board.occupied_co[not board.turn] & after.occupied_co[not board.turn])


def _chase(board: chess.Board, after: chess.Board) -> _Found:
    for square in _victims(board, after):
        if is_loose(after, square) and not is_loose(board, square):
            yield Does.CHASE, (square,)


def _pin(board: chess.Board, after: chess.Board) -> _Found:
    old = set(_pins(board))
    for front, back in _pins(after):
        if (front, back) not in old and board.color_at(front) != board.turn:
            yield Does.PIN, (front, back)


def _pins(board: chess.Board) -> Iterator[tuple[chess.Square, chess.Square]]:
    """앞 기물이 비키면 더 비싼 뒤 기물이 잡히는 짝. 뒤가 지켜져 있으면 잡는 쪽보다 비쌀 때만 센다."""
    for actor, front, back in lines(board):
        cost = 99 if board.piece_type_at(back) == chess.KING else _worth(board, back)
        guarded = bool(board.attackers(not board.color_at(actor), back))
        if board.piece_type_at(front) != chess.PAWN and cost > _worth(board, front):
            if cost > _worth(board, actor) or not guarded:
                yield front, back


def _worth(board: chess.Board, square: chess.Square) -> int:
    kind = board.piece_type_at(square)
    return VALUE[kind] if kind else 0


def _cramp(board: chess.Board, after: chess.Board) -> _Found:
    for square in _victims(board, after):
        if board.piece_type_at(square) in (chess.PAWN, chess.KING):
            continue
        was, left = _room(board, square), _room(after, square)
        if left <= 1 and was >= left + 2:
            yield Does.CRAMP, (square,)


def _room(board: chess.Board, square: chess.Square) -> int:
    """더 싼 기물에 잡히지 않고 갈 수 있는 칸 수."""
    side, worth = bool(board.color_at(square)), _worth(board, square)
    return sum(
        board.color_at(to) != side
        and all(_worth(board, hunter) >= worth for hunter in board.attackers(not side, to) if hunter != to)
        for to in board.attacks(square)
    )


def _stop(board: chess.Board, after: chess.Board, wish: chess.Move | None) -> _Found:
    """두고 싶던 수를 못 두게 되거나, 가려던 칸이 새로 막히거나 공격받는다."""
    if wish is None or board.piece_at(wish.from_square) is None:
        return
    goal = wish.to_square
    if board.color_at(goal) == board.turn and after.piece_at(goal) is None:
        return  # 잡힐 기물이 피한 것이지 길을 막은 것이 아니다
    if after.piece_at(wish.from_square) != board.piece_at(wish.from_square):
        return
    taken = after.occupied_co[board.turn] & ~board.occupied_co[board.turn] & chess.BB_SQUARES[goal]
    if taken or len(after.attackers(board.turn, goal)) > len(board.attackers(board.turn, goal)):
        yield Does.STOP, (goal,)


def _open(board: chess.Board, after: chess.Board, move: chess.Move) -> _Found:
    """움직인 기물이 비켜서 뒤의 룩, 비숍, 퀸의 길이 길어졌다."""
    for square in chess.SquareSet((board.rooks | board.bishops | board.queens) & board.occupied_co[board.turn]):
        if square == move.from_square or after.piece_at(square) != board.piece_at(square):
            continue
        if move.from_square in board.attacks(square) and len(after.attacks(square)) >= len(board.attacks(square)) + 2:
            yield Does.OPEN, (square,)


def _file(board: chess.Board, after: chess.Board, move: chess.Move) -> _Found:
    """룩이나 퀸이 폰 없는 줄에 처음 선다. 상대의 룩이나 퀸이 먼저 선 줄은 차지한 것이 아니다."""
    file, heavy = chess.BB_FILES[chess.square_file(move.to_square)], board.rooks | board.queens
    if heavy & chess.BB_SQUARES[move.from_square] and not file & chess.BB_SQUARES[move.from_square]:
        if not file & (board.pawns | heavy & board.occupied_co[not board.turn]):
            yield Does.FILE, (move.to_square,)


def _king(board: chess.Board, after: chess.Board) -> _Found:
    me = not board.turn
    king = board.king(me)
    if king is None or after.king(me) != king:
        return
    ring = chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king]
    was, now = _hunters(board, ring), _hunters(after, ring)
    if len(now) >= 2 and len(now) > len(was):  # 체크 한 번은 그것만으로 얻는 것이 아니다
        yield Does.KING, (king,)
    if board.has_castling_rights(me) and _can_castle(board, me) and not _can_castle(after, me):
        yield Does.STAY, (king,)


def presses(board: chess.Board, side: chess.Color) -> bool:
    """side의 킹 둘레를 기물 둘 이상이 겨누거나 체크다."""
    king = board.king(side)
    if king is None:
        return False
    return board.is_check() and board.turn == side or len(_hunters(board, chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king])) >= 2


def _hunters(board: chess.Board, ring: chess.Bitboard) -> set[chess.Square]:
    """킹 둘레를 겨누는 기물. 방금 둔 쪽, 곧 공격하는 쪽의 것만 센다."""
    king = next(iter(chess.SquareSet(ring & board.kings)))
    side = not board.color_at(king)
    return {s for spot in chess.SquareSet(ring) for s in board.attackers(side, spot) if board.piece_type_at(s) != chess.KING}


def _can_castle(board: chess.Board, side: chess.Color) -> bool:
    """사이의 기물은 비킬 수 있으므로 보지 않고, 킹이 지나갈 칸이 공격받는지만 본다."""
    king = board.king(side)
    if king is None or board.is_check() and board.turn == side:
        return False
    for right, path in ((chess.BB_FILE_H, (1, 2)), (chess.BB_FILE_A, (-1, -2))):
        if board.castling_rights & right & (chess.BB_RANK_1 if side else chess.BB_RANK_8):
            if not any(board.attackers(not side, king + step) for step in path):
                return True
    return False


def _pawns(board: chess.Board, line: Sequence[chess.Move]) -> _Found:
    """수순 뒤에 새로 홀로 남거나 겹친 폰."""
    view, me = board.copy(stack=False), not board.turn
    for move in line[:AHEAD]:
        view.push(move)
    weak = sorted(_weak(view, me) - _weak(board, me))
    if weak and len(view.pieces(chess.PAWN, me)) == len(board.pieces(chess.PAWN, me)):
        yield Does.PAWN, weak


def _weak(board: chess.Board, side: chess.Color) -> set[chess.Square]:
    pawns = board.pieces(chess.PAWN, side)
    files = [chess.square_file(s) for s in pawns]
    return {
        s for s in pawns
        if files.count(chess.square_file(s)) > 1 or not {chess.square_file(s) - 1, chess.square_file(s) + 1} & set(files)
    }


def _march(board: chess.Board, after: chess.Board, move: chess.Move) -> _Found:
    if board.piece_type_at(move.from_square) == chess.PAWN and _is_free(after, move.to_square, board.turn):
        yield Does.PASS, (move.to_square,)


def _is_free(board: chess.Board, pawn: chess.Square, side: chess.Color) -> bool:
    file, rank = chess.square_file(pawn), chess.square_rank(pawn)
    return not any(
        abs(chess.square_file(s) - file) <= 1 and (chess.square_rank(s) - rank) * (1 if side else -1) > 0
        for s in board.pieces(chess.PAWN, not side)
    )


def _post(after: chess.Board, move: chess.Move) -> _Found:
    """내 쪽으로 들어온 나이트나 비숍을 폰으로 쫓을 수 없다."""
    side, spot = not after.turn, move.to_square
    rank = chess.square_rank(spot) if side else 7 - chess.square_rank(spot)
    if after.piece_type_at(spot) not in (chess.KNIGHT, chess.BISHOP) or rank < 4:
        return
    file, step = chess.square_file(spot), 1 if side else -1
    chasers = [
        s for s in after.pieces(chess.PAWN, not side)
        if abs(chess.square_file(s) - file) == 1 and (chess.square_rank(s) - chess.square_rank(spot)) * step > 0
    ]
    if not chasers and after.attackers(side, spot):
        yield Does.POST, (spot,)
