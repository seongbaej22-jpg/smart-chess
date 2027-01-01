"""정답을 그대로 옮겨 쓴 복기 한 편. 채점기를 시험할 때의 바른 답이고, 어떤 글이 만점인지 보여 주는 본보기다.

정답(Facts)을 보고 쓰므로 설명을 만드는 방법은 아니다.
"""

from __future__ import annotations

import chess

from evals_cause.edits import VALUE
from evals_cause.probe import josa
from evals_cause.review.contract import Cell, Review
from evals_cause.review.facts import Facts, Fate, Haul, Reply, Way, passed
from evals_cause.reading import KINDS

NAMES = {kind: name for name, kind in KINDS.items()}


def write(facts: Facts) -> Review:
    now = chess.Board(facts.mistake.fen)
    now.push_uci(facts.mistake.theirs)
    later = now.copy(stack=False)
    later.push_uci(facts.mistake.mine)
    reply = facts.replies[0]
    return Review(
        idea=Cell(text=_idea(passed(now), facts.threat.haul), line=facts.threat.haul.line) if facts.threat else None,
        mistake=Cell(text=_mistake(now, later, facts), line=facts.punish.line),
        answer=Cell(text=_answer(now, facts, reply), line=reply.line[:1]),
        gain=Cell(text=_gain(now, facts, reply)),
        best=reply.move,
    )


def call(board: chess.Board, square: str) -> str:
    piece = board.piece_at(chess.parse_square(square))
    assert piece is not None, f"{square} {board.fen()}"
    return f"{square} {NAMES[piece.piece_type]}"


def to(word: str) -> str:
    """"c7로", "d6으로", "룩으로". 받침이 없거나 ㄹ이면 "로"다."""
    if word[-1].isdigit():
        return word + ("으로" if word[-1] in "36" else "로")
    return word + ("로" if (ord(word[-1]) - 0xAC00) % 28 in (0, 8) else "으로")


def best_prize(board: chess.Board, haul: Haul) -> str:
    """잃는 것 가운데 가장 비싼 기물."""

    def worth(square: str) -> int:
        kind = board.piece_type_at(chess.parse_square(square))
        return 99 if kind == chess.KING else VALUE[kind] if kind else 0

    return max(haul.prizes, key=worth)


def _idea(idle: chess.Board, haul: Haul) -> str:
    start, goal = haul.line[0][:2], haul.line[0][2:4]
    actor = call(idle, start)
    if haul.mate:
        steps = "바로" if len(haul.line) == 1 else f"{(len(haul.line) + 1) // 2}수 만에"
        return f"상대는 {josa(actor, '을/를')} {to(goal)} 보내 {steps} 메이트하려고 해요."
    prize = call(idle, best_prize(idle, haul))
    if prize[:2] == goal:
        return f"상대는 {to(actor)} {josa(prize, '을/를')} 잡으려고 해요."
    return f"상대는 {josa(actor, '을/를')} {to(goal)} 보내 {josa(prize, '을/를')} 따려고 해요."


def _mistake(now: chess.Board, later: chess.Board, facts: Facts) -> str:
    mine, prize = call(now, facts.mistake.mine[:2]), best_prize(later, facts.punish)
    what = f"그 {mine[3:]}" if prize == facts.mistake.mine[2:4] else call(later, prize)
    lost = "메이트를 당해요" if facts.punish.mate else f"{josa(what, '을/를')} 잃어요"
    how = {
        Fate.LEFT: f"{josa(mine, '을/를')} 움직인 수는 그걸 막지 못해서",
        Fate.HELPED: f"{josa(mine, '을/를')} 움직인 수는 오히려 그걸 도와서",
        Fate.OWN: f"{josa(mine, '을/를')} {to(facts.mistake.mine[2:4])} 옮겨서",
    }[facts.fate]
    return f"{how} {lost}."


def _answer(now: chess.Board, facts: Facts, reply: Reply) -> str:
    goal = reply.move[2:4]
    move = chess.Move.from_uci(reply.move)
    mover = call(now, reply.move[:2])
    put = "캐슬링하면" if now.is_castling(move) else f"{josa(mover, '을/를')} {to(goal)} 옮기면"
    if facts.threat is None:
        lost = "메이트를 당하지 않아요" if facts.punish.mate else f"{josa(_lost(now, facts), '을/를')} 잃지 않아요"
        return f"{put} {lost}."
    haul = facts.threat.haul
    prize = "메이트" if haul.mate else call(now, best_prize(now, haul))
    way = reply.ways[0]
    if way is Way.FORCE:
        return f"{put} 체크라서 상대가 {josa(prize, '을/를')} {'할' if haul.mate else '잡을'} 시간이 없어요."
    if way is Way.MOVE:
        return f"{put} 그 위협에서 먼저 피해요."
    if way is Way.BLOCK:
        return f"{put} 그 {'메이트를' if haul.mate else '수를'} 막아요."
    if way is Way.TAKE:
        return f"{put} 그 위협보다 먼저 기물을 잡아요."
    if way is Way.COUNTER:
        return f"{put} 그 위협에 더 큰 위협으로 맞서요."
    return f"{put} {josa(prize, '을/를')} 내주지만 대신 값을 되찾아요."


def _lost(now: chess.Board, facts: Facts) -> str:
    """내 수 뒤에 잃는 기물을, 내 수를 두기 전의 자리로 부른다."""
    square = best_prize(_after(now, facts.mistake.mine), facts.punish)
    return call(now, facts.mistake.mine[:2] if square == facts.mistake.mine[2:4] else square)


def _after(now: chess.Board, uci: str) -> chess.Board:
    later = now.copy(stack=False)
    later.push_uci(uci)
    return later


def _gain(now: chess.Board, facts: Facts, reply: Reply) -> str:
    if reply.haul is not None and not reply.haul.mate and (facts.threat is None or reply.haul.points >= 3):
        return f"그러면 {josa(call(now, best_prize(now, reply.haul)), '을/를')} 얻어요."
    if reply.haul is not None and reply.haul.mate:
        return "그러면 내가 먼저 메이트해요."
    if reply.ways == (Way.TRADE,):
        return "그러면 손해 없이 균형이 맞아요."
    if facts.threat is not None and not facts.threat.haul.mate:
        return f"그러면 {josa(call(now, best_prize(now, facts.threat.haul)), '을/를')} 지켜요."
    if facts.threat is not None or facts.punish.mate:
        return "그러면 메이트를 피해요."
    return f"그러면 {josa(_lost(now, facts), '을/를')} 지켜요."
