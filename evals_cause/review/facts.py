"""실수 하나의 정답: 상대 수의 아이디어가 정말 있는지, 내 수가 그것을 어떻게 했는지, 좋은 수는 어떻게 대응하는지.

말로 정하지 않고 수를 바꿔 다시 잰다.

- **아이디어**: 상대 수 뒤에 내가 한 수 쉬었다고 치고 상대의 가장 좋은 수를 본다. 그때 내가 크게 잃고, 상대 수가
  없었다면 그럴 수 없었을 때만 아이디어가 있다고 한다.
- **내 수**: 내 수 뒤에도 같은 수나 같은 기물을 노리는 수가 통하면 그대로 둔 것이고, 쉰 것보다 더 잃으면 도운 것이다.
- **대응**: 가장 좋은 수와 0.3폰 안인 수를 모두 추천할 수 있는 수로 보고, 저마다 어떤 방식으로 대응하는지 따로 잰다.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

import chess
import chess.engine
from pydantic import BaseModel, ConfigDict

from evals_cause.edits import VALUE
from evals_cause.engine import MATE_CP, Engine
from evals_cause.review.contract import Mistake

NODES = 400_000
CAP = 1000  # 이보다 큰 점수는 모두 이긴 것으로 본다
REAL = 150  # 쉬었을 때 이만큼 더 잃어야 진짜 노림이다
NONE = 50  # 이보다 적게 잃으면 노림이 없다
CLOSE = 30  # 가장 좋은 수와 이만큼 안이면 같은 값의 수
FAIR = 100  # 이만큼 안이면 권해도 틀렸다고는 하지 않는다
SWING = 150  # 내 수가 이만큼은 잃어야 실수로 본다
DEEP = 9  # 잡고 잡히는 것을 이 수까지만 따라간다
CHOICES = 8


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Way(StrEnum):
    BLOCK = "직접 막기"  # 길을 끊거나, 노리는 기물을 잡거나, 노리는 것을 지킨다
    MOVE = "표적 치우기"
    FORCE = "강제 수 먼저"
    COUNTER = "더 큰 위협으로 맞서기"
    TAKE = "먼저 잡기"
    TRADE = "내주고 대가 얻기"


class Fate(StrEnum):
    LEFT = "그대로 둠"
    HELPED = "도와줌"
    OWN = "내 수가 스스로 만든 문제"  # 상대 수에 아이디어가 없던 판


class Skip(StrEnum):
    """문항으로 쓰지 않은 까닭. 실수 가운데 어떤 것이 얼마나 되는지 세는 데 쓴다."""

    CHECK = "체크를 받아 쉴 수 없음"
    SMALL = "실수가 아니거나 이미 진 판"
    QUIET = "잃는 기물이 없음"  # 내 수 뒤에 기물로 드러나지 않는 손해
    PLACE = "자리를 노리는 아이디어"  # 쉬면 크게 나빠지지만 기물을 잃지는 않음
    OLD = "전부터 있던 노림"
    ELSE = "노림이 있었지만 다른 까닭으로 잃음"
    VAGUE = "노림이 있는지 뚜렷하지 않음"


class Haul(_Frozen):
    """수순 하나에서 한쪽이 얻는 것."""

    line: tuple[str, ...]  # 얻는 데까지의 수순
    prizes: tuple[str, ...]  # 잃는 기물이 처음에 서 있던 칸. 메이트면 킹
    kinds: tuple[str, ...]  # 그 기물들. 폰은 P
    points: int  # 주고받은 뒤의 차이
    mate: bool = False


class Threat(_Frozen):
    haul: Haul
    cp: int  # 쉬면 더 잃는 만큼
    before: int | None  # 상대 수가 없었을 때 같은 수를 두면 더 잃는 만큼. 둘 수 없었으면 None


class Reply(_Frozen):
    move: str
    line: tuple[str, ...]
    ways: tuple[Way, ...]
    haul: Haul | None  # 내가 얻는 것. 지키기만 하면 None
    menace: Haul | None = None  # 이 수가 새로 노리는 것


class Facts(_Frozen):
    mistake: Mistake
    best_cp: int  # 가장 좋은 수를 두면 (내 쪽에서)
    mine_cp: int
    threat: Threat | None
    fate: Fate
    punish: Haul  # 내 수 뒤에 상대가 얻는 것
    replies: tuple[Reply, ...]
    fair: tuple[str, ...] = ()  # 가장 좋지는 않아도 크게 나쁘지 않은 수


def points(board: chess.Board, side: chess.Color) -> int:
    return sum(VALUE[p.piece_type] * (1 if p.color == side else -1) for p in board.piece_map().values())


def passed(board: chess.Board) -> chess.Board:
    """둘 차례를 넘긴 판."""
    after = board.copy(stack=False)
    after.push(chess.Move.null())
    return chess.Board(after.fen())


def harvest(board: chess.Board, line: Sequence[chess.Move]) -> Haul | None:
    """먼저 두는 쪽이 수순에서 무엇을 얻는가. 잡고 되잡히는 중간에 세지 않고, 조용해진 뒤에 센다."""
    side, view = board.turn, board.copy(stack=False)
    home = {square: square for square in board.piece_map()}
    start, lost = points(board, side), []
    for index, move in enumerate(line[: DEEP + 2]):
        taken = _taken(view, move)
        if taken is not None and view.turn == side and taken in home:
            lost.append((home[taken], view.piece_at(taken)))
        _carry(view, home, move)
        view.push(move)
        done = tuple(m.uci() for m in line[: index + 1])
        if view.is_checkmate() and view.turn != side:
            king = board.king(not side)
            assert king is not None
            return Haul(line=done, prizes=(chess.square_name(king),), kinds=("K",), points=0, mate=True)
        follows = index + 1 < len(line) and (_taken(view, line[index + 1]) is not None or view.is_check())
        won = points(view, side) - start
        if won >= 1 and lost and not follows and _holds(view, line[index + 1 :], side, start, won):
            names = tuple(chess.square_name(s) for s, _ in lost)
            kinds = tuple(p.symbol().upper() for _, p in lost if p)
            return Haul(line=done, prizes=names, kinds=kinds, points=won)
    return None


def _holds(view: chess.Board, rest: Sequence[chess.Move], side: chess.Color, start: int, won: int) -> bool:
    ahead = view.copy(stack=False)
    for move in rest[:4]:
        ahead.push(move)
    return points(ahead, side) - start >= won or _taken(view, rest[0]) is None if rest else True


def _taken(board: chess.Board, move: chess.Move) -> chess.Square | None:
    if board.is_en_passant(move):
        return chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
    return move.to_square if board.is_capture(move) else None


def _carry(board: chess.Board, home: dict[chess.Square, chess.Square], move: chess.Move) -> None:
    taken = _taken(board, move)
    if taken is not None:
        home.pop(taken, None)
    if move.from_square in home:
        home[move.to_square] = home.pop(move.from_square)


class Judge:
    def __init__(self, engine: Engine, nodes: int = NODES) -> None:
        self._engine, self._nodes = engine, nodes

    def cp(self, board: chess.Board, side: chess.Color) -> int:
        score = self._engine.white_cp(board, self._nodes)
        return max(-CAP, min(CAP, score if side else -score))

    def line(self, board: chess.Board, first: chess.Move | None = None) -> list[chess.Move]:
        if first is None:
            return self._engine.best_line(board, self._nodes)
        after = board.copy(stack=False)
        after.push(first)
        return [first, *self._engine.best_line(after, self._nodes)]

    def after(self, board: chess.Board, move: chess.Move, side: chess.Color) -> int:
        view = board.copy(stack=False)
        view.push(move)
        return self.cp(view, side)


def study(engine: Engine, mistake: Mistake, nodes: int = NODES) -> Facts | Skip:
    """정답을 낸다. 실수가 아니거나, 아이디어가 있다고도 없다고도 하기 어려운 판이면 그 까닭을 돌려준다."""
    judge = Judge(engine, nodes)
    before = chess.Board(mistake.fen)
    theirs, mine = chess.Move.from_uci(mistake.theirs), chess.Move.from_uci(mistake.mine)
    now = before.copy(stack=False)
    now.push(theirs)
    me = now.turn
    if now.is_check():
        return Skip.CHECK
    later = now.copy(stack=False)
    later.push(mine)
    if later.is_game_over():
        return Skip.SMALL
    choices = engine.choices(now, nodes * 2, CHOICES)
    best_cp, mine_cp = choices[0][1], judge.cp(later, me)
    if best_cp - mine_cp < SWING or best_cp < -250:
        return Skip.SMALL
    punish = harvest(later, judge.line(later))
    if punish is None:
        return Skip.QUIET
    threat = _threat(judge, before, now, best_cp)
    if isinstance(threat, Skip):
        return threat
    if threat is None:
        idle = best_cp - judge.cp(passed(now), me)
        if idle >= NONE or before.is_capture(theirs):  # 잡는 수는 아이디어가 없다고 말하기 어렵다
            return Skip.VAGUE
        fate = Fate.OWN
    else:
        found = _fate(judge, now, later, threat, punish, mine_cp)
        if found is None:
            return Skip.ELSE
        fate = found
    good = [(move, line) for move, cp, line in choices if best_cp - cp <= CLOSE and move != mine]
    replies = [_reply(judge, now, move, line, threat) for move, line in good]
    if threat is not None and not replies[0].ways:
        return Skip.VAGUE
    fair = tuple(move.uci() for move, cp, _ in choices if CLOSE < best_cp - cp <= FAIR and move != mine)
    return Facts(
        mistake=mistake,
        best_cp=best_cp,
        mine_cp=mine_cp,
        threat=threat,
        fate=fate,
        punish=punish,
        replies=tuple(replies),
        fair=fair,
    )


def _threat(judge: Judge, before: chess.Board, now: chess.Board, best_cp: int) -> Threat | Skip | None:
    me, idle = now.turn, passed(now)
    cost = best_cp - judge.cp(idle, me)
    if cost < REAL:
        return None
    line = judge.line(idle)
    haul = harvest(idle, line)
    if haul is None:
        return Skip.PLACE
    first, old = line[0], None
    if first in before.legal_moves:  # 상대가 이 수를 두는 대신 바로 둘 수도 있었나
        old = judge.cp(before, me) - judge.after(before, first, me)
        old = best_cp - judge.after(before, first, me) if old >= 0 else 0
        if old >= cost - REAL / 2:
            return Skip.OLD
    return Threat(haul=haul, cp=cost, before=old)


def _fate(
    judge: Judge, now: chess.Board, later: chess.Board, threat: Threat, punish: Haul, mine_cp: int
) -> Fate | None:
    first = chess.Move.from_uci(threat.haul.line[0])
    moved = now.piece_map().keys() - later.piece_map().keys()
    prizes = {chess.parse_square(s) for s in threat.haul.prizes} - moved
    same = bool(prizes & {chess.parse_square(s) for s in punish.prizes}) and threat.haul.mate == punish.mate
    works = first in later.legal_moves and judge.after(later, first, now.turn) <= mine_cp + CLOSE * 2
    if not works and not (same and punish.line[0][2:4] == threat.haul.line[0][2:4]):
        return None
    idle = judge.cp(passed(now), now.turn)
    return Fate.HELPED if mine_cp <= idle - REAL / 1.5 else Fate.LEFT


def _reply(
    judge: Judge, now: chess.Board, move: chess.Move, line: list[chess.Move], threat: Threat | None
) -> Reply:
    me, after = now.turn, now.copy(stack=False)
    after.push(move)
    haul = harvest(now, line)
    menace = None
    if not after.is_check() and not after.is_game_over():
        idle = passed(after)
        if judge.cp(idle, me) - judge.cp(after, me) >= REAL:
            menace = harvest(idle, judge.line(idle))
    ways: list[Way] = []
    if threat is not None:
        ways = _ways(judge, now, after, move, threat, haul, menace)
    return Reply(move=move.uci(), line=tuple(m.uci() for m in line[:DEEP]), ways=tuple(ways), haul=haul, menace=menace)


def _ways(
    judge: Judge,
    now: chess.Board,
    after: chess.Board,
    move: chess.Move,
    threat: Threat,
    haul: Haul | None,
    menace: Haul | None,
) -> list[Way]:
    first = chess.Move.from_uci(threat.haul.line[0])
    prizes = {chess.parse_square(s) for s in threat.haul.prizes}
    ways = []
    if after.is_check():
        ways.append(Way.FORCE)
    if move.from_square in prizes or (now.is_castling(move) and threat.haul.mate):
        ways.append(Way.MOVE)
    if _taken(now, move) == first.from_square:
        ways.append(Way.BLOCK)
    if haul is not None and now.is_capture(move):
        ways.append(Way.TAKE)
    still = None
    if first in after.legal_moves:
        still = harvest(after, judge.line(after, first))
        if still is not None and set(still.prizes) & set(threat.haul.prizes) and not ways:
            ways.append(Way.TRADE)  # 노리던 것을 내주고도 값이 그대로다
    if still is None and Way.BLOCK not in ways and Way.MOVE not in ways and _guards(now, after, first, prizes):
        ways.append(Way.BLOCK)
    if menace is not None:
        ways.append(Way.COUNTER)
    return ways


def shields(now: chess.Board, move: chess.Move, haul: Haul) -> bool:
    """노림에 쓰일 기물을 잡거나, 남은 표적이나 상대가 올 칸을 새로 지키나. 좋은 수라는 것을 이미 알 때만 쓴다."""
    after = now.copy(stack=False)
    after.push(move)
    hunters = {chess.parse_square(uci[:2]) for uci in haul.line[::2]}
    prizes = {chess.parse_square(s) for s in haul.prizes} - {move.from_square}
    return _taken(now, move) in hunters or _guards(now, after, chess.Move.from_uci(haul.line[0]), prizes)


def _guards(now: chess.Board, after: chess.Board, first: chess.Move, prizes: set[chess.Square]) -> bool:
    """길을 끊었거나, 상대가 올 칸이나 노리는 기물을 새로 지키게 됐거나, 킹이 나갈 칸이 생겼나."""
    if first not in after.legal_moves:
        return True
    me = now.turn
    spots = {first.to_square} | prizes
    return any(len(after.attackers(me, s)) > len(now.attackers(me, s)) for s in spots) or any(
        now.piece_type_at(s) == chess.KING and _room(after, s, me) > _room(now, s, me) for s in prizes
    )


def _room(board: chess.Board, king: chess.Square, side: chess.Color) -> int:
    return sum(
        board.color_at(s) != side and not board.attackers(not side, s) for s in chess.SquareSet(chess.BB_KING_ATTACKS[king])
    )


__all__ = ["CAP", "MATE_CP", "Facts", "Fate", "Haul", "Judge", "Reply", "Skip", "Threat", "Way", "harvest", "passed", "shields", "study"]
