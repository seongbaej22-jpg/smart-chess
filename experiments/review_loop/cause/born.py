"""까닭에서 생기는 일 찾기.

"d5를 못 쓰게 해요"에서 멈추지 않고, 그래서 누가 무엇을 하거나 못 하는지까지 잇는다. 지금 판과 까닭만 바꾼 판에서 같은 수를 둬 보고,
한쪽에서만 통하는 수를 찾는다.

- 막힌 수: 나쁜 쪽이 바꾼 판에서는 잘 둘 수 있지만 지금 두면 손해를 보는 수
- 생긴 기회: 나은 쪽이 지금은 잘 둘 수 있지만 바꾼 판에서는 통하지 않는 수
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

import chess

from app.analyzer.fact_extractor import exchange_gain
from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.korean import josa
from experiments.review_loop.cause.change import POINTS, put_on
from experiments.review_loop.cause.future import FOE, MINE, describe, seen
from experiments.review_loop.cause.weigh import Cause, Weighed
from experiments.review_loop.outlook.frame import _faint, _purpose, _sent, refuted
from experiments.review_loop.outlook.see import side_name
from experiments.review_loop.outlook.weak import rank_of
from experiments.review_loop.outlook.why import because
from experiments.review_loop.words import can, kind_name, piece

DEPTH, LINES, CHECK = 12, 6, 15
FREE = 150  # 차례만 넘겨도 이만큼 달라지면, 차례를 넘긴 판으로는 견주지 않는다
GOOD, BAD, GAP = 60, 60, 50  # 좋은 수로 볼 손해, 나쁜 수로 볼 손해, 두 판에서 달라야 하는 만큼


@dataclass(frozen=True)
class Born:
    """생기는 일. line은 board에서 시작하는 수순으로, 글과 함께 보여 준다."""

    told: tuple[str, ...]
    board: chess.Board
    line: tuple[str, ...]
    gap: int
    chance: bool  # 나은 쪽의 기회인가
    led: bool = False  # 지금 둘 쪽의 좋은 수를 먼저 둔 뒤의 일인가


def turned(board: chess.Board, side: chess.Color) -> chess.Board | None:
    """side가 둘 차례인 판."""
    if board.turn == side:
        return board
    view = board.copy(stack=False)
    view.turn, view.ep_square = side, None
    return view if not board.is_check() and view.is_valid() else None


def _along(board: chess.Board, moves: Sequence[str], side: chess.Color) -> chess.Board | None:
    """바꾼 판에서도 같은 수를 먼저 둔 판. 그럴 수 없으면 side가 둘 차례로만 바꾼다."""
    view = board.copy(stack=False)
    for uci in moves:
        if chess.Move.from_uci(uci) not in view.legal_moves:
            return turned(board, side)
        view.push_uci(uci)
    return turned(view, side)


async def _after(engine: StockfishEngine, board: chess.Board, move: chess.Move, depth: int = 12) -> tuple[int, tuple[str, ...]]:
    """그 수를 둔 쪽이 보는 점수와 이어지는 수순."""
    then = board.copy(stack=False)
    then.push(move)
    if then.is_game_over():
        return (1500 if then.is_checkmate() else 0), (move.uci(),)
    line = (await engine.analyze_position(then.fen(), 1, depth=depth)).lines[0]
    return max(-1500, min(1500, -line.score_cp)), (move.uci(), *line.pv)


async def born(engine: StockfishEngine, w: Weighed, cause: Cause, wanted: Sequence[chess.Square] = (), told: Sequence[str] = ()) -> tuple[Cause, Born | None]:
    """그 까닭에서 생기는 일 하나. wanted는 그 기물이 막는다고 본 칸, told는 앞에서 이미 말한 수다.

    가운데 값을 낸 자리로 안 보이면, 우세가 비슷하게 줄어드는 다른 자리로도 바꿔 본다. 말할 때 쓸 자리가 담긴 까닭을 함께 돌려준다.
    """
    if cause.thing.kind in ("material", "time") or not cause.to:
        return cause, None
    for put, share in [(cause.to, cause.alone), *((q, x) for q, x in cause.near if q != cause.to)][:3]:
        one, other = replace(cause, to=put, alone=share), put_on(w.board, put)
        if other is None:
            continue
        found = [b for b in (await _blocked(engine, w, one, other, wanted, told), await _opened(engine, w, one, other, told)) if b is not None]
        for b in sorted(found, key=lambda b: -(min(b.gap, 300) + 200 if b.chance else b.gap)):
            if await _holds(engine, b, other, w.good if b.chance else not w.good):
                return one, b
    return cause, await _mend(engine, w, cause)


async def _holds(engine: StockfishEngine, b: Born, other: chess.Board, side: chess.Color) -> bool:
    """더 깊게 봐도 한쪽 판에서만 통하나."""
    here, line = b.board.copy(stack=False), list(b.line)
    while here.turn != side or (b.led and len(line) == len(b.line)):
        here.push_uci(line.pop(0))
    move = chess.Move.from_uci(line[0])
    lost = [await _lost(engine, here, move)]
    there = _along(other, b.line[: len(b.line) - len(line)], side)
    lost.append(await _lost(engine, there, move) if there is not None and move in there.legal_moves and there.piece_at(move.from_square) == here.piece_at(move.from_square) else 1500)
    fine, poor = lost if b.chance else lost[::-1]
    return fine <= GOOD and poor - fine >= GAP


async def _lost(engine: StockfishEngine, board: chess.Board, move: chess.Move) -> int:
    top = (await engine.analyze_position(board.fen(), 1, depth=CHECK)).lines[0].score_cp
    return max(-1500, min(1500, top)) - (await _after(engine, board, move, CHECK))[0]


async def _mend(engine: StockfishEngine, w: Weighed, cause: Cause) -> Born | None:
    """나쁜 쪽이 그 기물을 되돌리는 데 수를 쓰나."""
    if cause.thing.kind != "piece" or cause.thing.side == w.good:
        return None
    here, at, side = turned(w.board, not w.good), cause.thing.squares[0], not w.good
    if here is None:
        return None
    line = (await engine.analyze_position(here.fen(), 1, depth=CHECK)).lines[0].pv
    then = here.copy(stack=False)
    for k, uci in enumerate(line[:5]):
        move = chess.Move.from_uci(uci)
        if move.from_square == at and then.turn == side and then.color_at(at) == side:
            if then.is_capture(move) or rank_of(move.to_square, side) >= rank_of(at, side):
                return None
            return Born((f"{side_name(side)}은 이 {josa(kind_name(then.piece_type_at(at) or 0), '을/를')} {josa(chess.square_name(move.to_square), '으로/로')} 물리는 데 한 수를 써야 해요",), here, line[: k + 1], 0, False)
        then.push(move)
    return None


async def _blocked(engine: StockfishEngine, w: Weighed, cause: Cause, other: chess.Board, wanted: Sequence[chess.Square], told: Sequence[str]) -> Born | None:
    bad = not w.good
    here, there = turned(w.board, bad), turned(other, bad)
    if here is None or there is None:
        return None
    lines = (await engine.analyze_position(there.fen(), LINES, depth=DEPTH)).lines
    top_there, top_here = lines[0].score_cp, (await engine.analyze_position(here.fen(), 1, depth=DEPTH)).lines[0].score_cp
    head, before = "", tuple[str, ...]()
    if w.board.turn == w.good and w.line and top_here + w.edge >= FREE:
        # 한 수를 거저 주니 잡을 것이 생긴 판이다. 나은 쪽이 좋은 수를 둔 뒤에 견준다.
        first = chess.Move.from_uci(w.line[0])
        if first not in other.legal_moves or other.piece_at(first.from_square) != w.board.piece_at(first.from_square):
            return None
        head, before = f"{side_name(w.good)}이 {_done(_sent(w.board, w.line[0]))} 뒤, ", (w.line[0],)
        here, there = _along(w.board, before, bad), _along(other, before, bad)
        if here is None or there is None or here.is_game_over() or there.is_game_over():
            return None
        lines = (await engine.analyze_position(there.fen(), LINES, depth=DEPTH)).lines
        top_there, top_here = lines[0].score_cp, (await engine.analyze_position(here.fen(), 1, depth=DEPTH)).lines[0].score_cp
    moves = [chess.Move.from_uci(x.pv[0]) for x in lines if top_there - x.score_cp <= GOOD]
    moves += [m for m in there.legal_moves if m.to_square in wanted and there.piece_type_at(m.from_square) in (chess.KNIGHT, chess.BISHOP) and m not in moves][:3]
    moved = {s for s, _ in cause.to}
    best: Born | None = None
    for move in moves:
        if move not in here.legal_moves or move.from_square in moved or here.piece_at(move.from_square) != there.piece_at(move.from_square):
            continue
        fine, after = await _after(engine, there, move)
        poor, line = await _after(engine, here, move)
        gap = (top_here - poor) - (top_there - fine)
        if top_there - fine > GOOD or top_here - poor < BAD or gap < GAP or move.uci() in told:
            continue
        reply = chess.Move.from_uci(line[1]) if len(line) > 1 else None
        if reply is None or _same_loss(here, there, move, reply):
            continue
        why, link = _punished(here, line), _related(here, there, cause, line)
        if why is not None and link is not None:
            goal = _goal(there, after)
            much = min(gap, 300) + (300 if goal else 0)  # 왜 두고 싶은 수인지 댈 수 있는 것부터
            if best is not None and much <= best.gap:
                continue
            text = f"{head}{side_name(bad)}은 {_wish(there, move, goal)} 싶지만, 지금 그렇게 하면 {why}"
            best = Born((text, *([link] if link else [])), w.board if before else here, (*before, *line[: 1 + _shown(here, line)]), much, False, bool(before))
    return best


def _ready(w: Weighed) -> tuple[chess.Board | None, tuple[str, ...]]:
    """나은 쪽이 둘 차례인 판. 나쁜 쪽 차례면 그쪽의 가장 좋은 수를 먼저 둔다."""
    if w.board.turn == w.good or not w.line:
        return turned(w.board, w.good), ()
    then = w.board.copy(stack=False)
    then.push_uci(w.line[0])
    return (None if then.is_game_over() else then), (w.line[0],)


def _though(w: Weighed, before: tuple[str, ...]) -> str:
    """'흑이 b7 폰을 b6으로 밀어도, '."""
    return f"{side_name(not w.good)}이 {_sent(w.board, before[0]).removesuffix('서')}도, " if before else ""


async def _opened(engine: StockfishEngine, w: Weighed, cause: Cause, other: chess.Board, told: Sequence[str]) -> Born | None:
    here, before = _ready(w)
    there = turned(other, w.good)
    if here is None:
        return None
    if before:
        step = chess.Move.from_uci(before[0])
        if step in other.legal_moves and other.turn != w.good and other.piece_at(step.from_square) == w.board.piece_at(step.from_square):
            there = other.copy(stack=False)
            there.push(step)
    if there is None or there.is_game_over():
        return None
    lines = (await engine.analyze_position(here.fen(), LINES, depth=DEPTH)).lines
    top_here, top_there = lines[0].score_cp, (await engine.analyze_position(there.fen(), 1, depth=DEPTH)).lines[0].score_cp
    for line in lines:
        move, lost = chess.Move.from_uci(line.pv[0]), top_here - line.score_cp
        if lost > GOOD:
            break
        same = all(here.piece_at(q) == there.piece_at(q) for q in (move.from_square, move.to_square))
        gap = top_there - (await _after(engine, there, move))[0] - lost if same and move in there.legal_moves else cause.cp
        link = _related(here, there, cause, line.pv, True)
        if gap < GAP or link is None or line.pv[0] in told:
            continue
        if (found := _chance(here, line.pv, w, _though(w, before))) is not None:
            return Born((*found[0], *([link] if link else [])), w.board if before else here, (*before, *line.pv[: 1 + found[1]]), gap, True)
    return None


def _same_loss(here: chess.Board, there: chess.Board, move: chess.Move, reply: chess.Move) -> bool:
    """벌하는 수가 그냥 잡는 수인데, 바꾼 판에서도 똑같이 잡을 수 있나."""
    a, b = here.copy(stack=False), there.copy(stack=False)
    a.push(move)
    b.push(move)
    return a.is_capture(reply) and reply in b.legal_moves and b.is_capture(reply) and exchange_gain(a, reply) >= 80 and exchange_gain(b, reply) >= 80


def _related(here: chess.Board, there: chess.Board, cause: Cause, line: Sequence[str], chance: bool = False) -> str | None:
    """바꾼 것이 이 수순과 판에서 이어져 있나. 이어져 있지 않으면 None, 옮긴 자리의 일로 이어지면 그 말을 돌려준다.

    엔진이 다르다고 해도 사람이 보기에 상관없는 수를 까닭의 결과로 대지 않기 위한 것이다.
    """
    if cause.thing.kind not in ("piece", "pawn"):
        return ""
    steps = [chess.Move.from_uci(u) for u in line[:2]]
    view = here.copy(stack=False)
    for k, uci in enumerate(line[:4]):  # 글로 말하는 맞교환까지
        if k >= 2 and not view.is_capture(chess.Move.from_uci(uci)):
            break
        if k >= 2:
            steps.append(chess.Move.from_uci(uci))
        view.push_uci(uci)
    lasts = steps[0::2] if chance else steps[1::2]  # 기회면 나은 쪽의 수, 막힌 수면 벌하는 수
    spots = {q for m in steps for q in (m.from_square, m.to_square)}
    between = {q for m in steps for q in chess.SquareSet.between(m.from_square, m.to_square)}
    at, to = cause.thing.squares[0], next(q for q, p in cause.to if p is not None)
    if at in spots | between or any(m.to_square in here.attacks(at) for m in lasts) or to in spots | between:
        return ""
    good = here.turn if chance else not here.turn
    if cause.thing.side != good and lasts and to in there.attackers(cause.thing.side, lasts[0].to_square):
        return f"{chess.square_name(to)}에 있었다면 {josa(chess.square_name(lasts[0].to_square), '을/를')} 지켜 줄 수 있었어요"
    return None


def _goal(board: chess.Board, line: tuple[str, ...]) -> str | None:
    """그 수를 두는 까닭. 새로 거는 핀을 먼저 본다."""
    move, foe = chess.Move.from_uci(line[0]), not board.turn
    then = board.copy(stack=False)
    then.push(move)
    for s in chess.SquareSet(then.occupied_co[foe] & ~then.pawns & ~then.kings):
        if then.is_pinned(foe, s) and not board.is_pinned(foe, s) and then.pin(foe, s) & chess.SquareSet([move.to_square]):
            return f"{side_name(foe)}의 {josa(piece(then, s), '을/를')} 핀에 걸려고"
    goal = _purpose(board, line, None)
    if goal is not None and "승격" in goal:
        return "승격 쪽으로 밀고 가려고"
    return None if _faint(goal) else goal


async def plan(engine: StockfishEngine, w: Weighed) -> Born | None:
    """나은 쪽이 좋은 수순에서 다음에 할 일."""
    here, before = _ready(w)
    if here is None:
        return None
    for line in (await engine.analyze_position(here.fen(), 2, depth=DEPTH + 2)).lines:
        if goal := _goal(here, line.pv):
            head = _though(w, before) or "이제 "
            return Born((f"{head}{side_name(w.good)}은 {_sent(here, line.pv[0])} {goal} 해요",), w.board if before else here, (*before, *line.pv[: 1 + _shown(here, line.pv)]), 0, True)
    return None


def _wish(board: chess.Board, move: chess.Move, goal: str | None) -> str:
    """'d1 퀸을 h5로 보내 h6 폰을 겨누고', 'c3 나이트를 e4로 보내고'."""
    act = _sent(board, move.uci())
    if goal is None:
        return _link(act.removesuffix("서"))
    return f"{act} {goal.removesuffix('으려고') if goal.endswith('으려고') else goal.removesuffix('려고')}고"


def _shown(board: chess.Board, line: Sequence[str]) -> int:
    """첫 수 뒤로 잡는 수가 이어지는 동안만 보여 준다. 적어도 상대의 대답까지."""
    then, n = board.copy(stack=False), 0
    for k, uci in enumerate(line):
        move = chess.Move.from_uci(uci)
        if k > 1 and not then.is_capture(move):
            break
        then.push(move)
        n = k
        if k >= 4:
            break
    return n


def _punished(board: chess.Board, line: tuple[str, ...]) -> str | None:
    """그 수를 두면 무엇이 잘못되나."""
    first = chess.Move.from_uci(line[0])
    then = board.copy(stack=False)
    paid = exchange_gain(board, first) if board.is_capture(first) else 0
    then.push(first)
    reply, who = chess.Move.from_uci(line[1]), side_name(then.turn)
    if then.is_capture(reply) and then.piece_at(reply.to_square) and exchange_gain(then, reply) >= 80 and paid < 80:
        taken = f"{who}의 {josa(piece(then, reply.from_square), '이/가')} {josa(piece(then, reply.to_square), '을/를')}"
        end = then.copy(stack=False)
        end.push(reply)
        worth = POINTS.get(end.piece_type_at(reply.to_square) or 0, 9)
        both = [s for s in end.attacks(reply.to_square) & end.occupied_co[end.turn] if end.piece_type_at(s) == chess.KING or POINTS.get(end.piece_type_at(s) or 0, 0) > worth]
        if len(both) >= 2 and not end.attackers(end.turn, reply.to_square):
            return f"{taken} 잡으면서 {josa(piece(end, both[0]), '와/과')} {josa(piece(end, both[1]), '을/를')} 함께 노려요"
        return f"{taken} 잡아요"
    won = _harvest(then, line[1:])
    if (goal := _goal(then, line[1:])) is not None and ("퇴로" not in goal or won is not None):  # 갈 칸이 적어도 잡히지 않으면 탈이 아니다
        return f"{who}이 {_sent(then, line[1])} {can(goal)}"
    if won is None:
        return None
    return f"{_story(then, line[1:])}. {won[1]}" if won[0] > 2 else _story(then, line[1:])


def _harvest(board: chess.Board, line: Sequence[str], plies: int = 8) -> tuple[int, str] | None:
    """둘 차례인 쪽이 좋은 수순에서 기물 점수를 버는 수와 그 차례. 끝까지 남는 이득만 센다."""
    side, then, leads = board.turn, board.copy(stack=False), list[tuple[int, str]]()
    for k, uci in enumerate(line):
        move = chess.Move.from_uci(uci)
        if k >= plies and not then.is_capture(move):
            break
        text = f"서로 잘 두면 {'몇 수 뒤 ' if k > 2 else ''}{side_name(side)}이 {_sent(then, uci).removesuffix('서')}요"
        then.push(move)
        leads.append((_lead(then, side), text))
    start = _lead(board, side)
    if not leads or leads[-1][0] - start < 1:
        return None
    first = next(k for k in range(0, len(leads), 2) if all(x - start >= 1 for x, _ in leads[k:]) or k >= len(leads) - 2)
    return (first, leads[first][1]) if leads[first][0] > (leads[first - 1][0] if first else start) else None


def _lead(board: chess.Board, side: chess.Color) -> int:
    return sum(v * (len(board.pieces(k, side)) - len(board.pieces(k, not side))) for k, v in POINTS.items())


def _story(board: chess.Board, line: Sequence[str]) -> str:
    """이어지는 수를 셋까지 말로: '흑이 d5 폰으로 e4 나이트를 잡고, 백이 …'."""
    then, parts = board.copy(stack=False), []
    for k, uci in enumerate(line[:3]):
        if k and not then.is_capture(chess.Move.from_uci(uci)):
            break
        parts.append((side_name(then.turn), _sent(then, uci)))
        then.push_uci(uci)
    said = [f"{who}이 {act.removesuffix('서')}" for who, act in parts]
    if len(said) == 1:
        return said[0] + "요"
    return f"{_link(said[0])}, {said[1]}요" if len(said) == 2 else f"{_link(said[0])}, {_link(said[1])}, {said[2]}요"


def _done(act: str) -> str:
    for a, b in (("잡아", "잡은"), ("밀어", "민"), ("보내", "보낸"), ("해서", "한"), ("해", "한")):
        if act.endswith(a):
            return act.removesuffix(a) + b
    return act


def _able(act: str) -> str:
    for a, b in (("잡아", "잡을"), ("밀어", "밀"), ("보내", "보낼"), ("해서", "할"), ("해", "할")):
        if act.endswith(a):
            return f"{act.removesuffix(a)}{b} 수 있어요"
    return act + "요"


def _link(text: str) -> str:
    for a, b in (("잡아", "잡고"), ("밀어", "밀고"), ("보내", "보내고"), ("해", "하고")):
        if text.endswith(a):
            return text.removesuffix(a) + b
    return text + "고"


def _chance(board: chess.Board, line: tuple[str, ...], w: Weighed, head: str) -> tuple[tuple[str, ...], int] | None:
    """나은 쪽의 기회와 이어지는 수순, 그 끝에 남는 것. 둘째 값은 함께 보여 줄 수의 차례."""
    first, who = chess.Move.from_uci(line[0]), side_name(board.turn)
    goal, act, shown, won = _goal(board, line), _sent(board, line[0]), _shown(board, line), _harvest(board, line)
    then = board.copy(stack=False)
    then.push(first)
    told = [f"{head}{who}은 {act} {can(goal)}" if goal else f"{head}{who}은 {_able(act)}"]
    if goal and (why := because(board, line, goal)):
        told.append(why)
    traded = len(line) > 2 and then.is_capture(chess.Move.from_uci(line[1]))
    if trap := refuted(then, first.to_square):
        told.append(f"{side_name(not board.turn)}이 {trap[0]}")
    elif traded:
        told.append("이어서 " + _story(then, line[1:]))
    end = board.copy(stack=False)
    for uci in line[: 1 + shown]:
        end.push_uci(uci)
    left = sorted((s for s in seen(end, w.good) - seen(w.board, w.good) if s[0] != "points"), key=lambda s: ((*MINE, *FOE).index(s[0]), s[2]))
    if won is not None and won[0] > (3 if traded else 0):
        told.append(won[1])
        shown = max(shown, won[0])
    elif left and traded:
        told.append("그러면 " + describe(*left[0]))
    elif won is None and (not goal or _lead(end, w.good) < _lead(board, w.good)):
        return None
    return tuple(told), shown


_NAMED = re.compile(r"(?:(백|흑)의 )?([a-h][1-8]) (퀸|룩|비숍|나이트|폰|킹)")


def plainly(board: chess.Board, text: str) -> str:
    """지금 판에 없는 자리의 기물은 칸으로 부르지 않는다. 방금 말한 곳으로 간 기물이면 '그 나이트'라고 한다."""

    def swap(m: re.Match[str]) -> str:
        now = board.piece_type_at(chess.parse_square(m[2]))
        if now is not None and kind_name(now) == m[3]:
            return m[0]
        went = re.search(rf"{m[3]}[을를] {m[2]}(?:으로|로) (?:보내|밀)", text[: m.start()])
        return f"그 {m[3]}" if went else f"{m[1]}의 {m[3]}" if m[1] else m[3]

    return _NAMED.sub(swap, text)
